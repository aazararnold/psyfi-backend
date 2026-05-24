import os
import uuid
import wave
import subprocess
import asyncio
from fastapi import WebSocket, WebSocketDisconnect
import numpy as np
import whisper
from datetime import datetime
from audio_emotion import compute_audio_emotion, fuse_audio_emotion


from main import (
    app,
    run_inference,
    apply_cbt_rules,
    generate_response,
    get_history,
    save_message,
    save_crisis_alert,
    CRISIS_RESPONSE,
    OFF_TOPIC_RESPONSE,
)
import main as _main

# =============================
# CONFIG
# =============================

PIPER_PATH = r"D:\piper\piper.exe"
MODEL_PATH = r"D:\piper\models\en_US-lessac-medium.onnx"
OUTPUT_DIR = "temp_audio"
SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2
CHANNELS = 1

os.makedirs(OUTPUT_DIR, exist_ok=True)

whisper_model = whisper.load_model("tiny")

# =============================
# AUDIO UTILS
# =============================

def convert_to_wav(audio_bytes: bytes) -> str:
    """Convert any audio format (PCM, AAC, webm) to 16kHz mono WAV."""
    input_path  = os.path.join(OUTPUT_DIR, f"{uuid.uuid4()}.audio")
    output_path = input_path.replace(".audio", ".wav")

    with open(input_path, "wb") as f:
        f.write(audio_bytes)

    # Let FFmpeg auto-detect the input format
    command = [
        "ffmpeg", "-y",
        "-i", input_path,           # auto-detect format
        "-ar", "16000",
        "-ac", "1",
        "-f", "wav",
        output_path
    ]
    result = subprocess.run(command, capture_output=True)
    os.remove(input_path)

    if result.returncode != 0:
        print("❌ FFmpeg failed:", result.stderr.decode())
        return None

    return output_path

# =============================
# STT
# =============================

def speech_to_text(audio_path: str) -> str:
    result = whisper_model.transcribe(
        audio_path,
        language="en",
        fp16=False
    )
    return result["text"].strip()

# =============================
# TTS
# =============================

def text_to_speech(text: str, tts_state: dict) -> bytes:
    prev = tts_state.get("process")
    if prev and prev.poll() is None:
        prev.terminate()

    output_path = os.path.join(OUTPUT_DIR, f"{uuid.uuid4()}.wav")

    proc = subprocess.Popen(
        [PIPER_PATH, "-m", MODEL_PATH, "-f", output_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    tts_state["process"] = proc
    proc.communicate(input=text)

    with open(output_path, "rb") as f:
        audio_bytes = f.read()

    os.remove(output_path)
    return audio_bytes

# =============================
# CHATBOT
# =============================

def chatbot_response(text: str, session_id: str, user_id: str, audio_path: str = "") -> tuple:
    history     = get_history(session_id)        # ← move to top
    predictions = run_inference(text)

    if audio_path:
        audio_result = compute_audio_emotion(audio_path, predictions)
        predictions  = fuse_audio_emotion(predictions, audio_result)
    
    rules       = apply_cbt_rules(text, predictions, history)

    if rules["escalate"]:
        save_message(session_id, user_id, "user", text, {"predictions": predictions})
        save_message(session_id, user_id, "bot", CRISIS_RESPONSE, {"escalated": True})
        # import save_crisis_alert at top
        save_crisis_alert(session_id, user_id, text)
        return CRISIS_RESPONSE, predictions

    if rules.get("off_topic"):
        save_message(session_id, user_id, "user", text, {"predictions": predictions})
        save_message(session_id, user_id, "bot", OFF_TOPIC_RESPONSE, {"off_topic": True})
        return OFF_TOPIC_RESPONSE, predictions

    response = generate_response(text, predictions, rules, history)
    save_message(session_id, user_id, "user", text, {"predictions": predictions})
    save_message(session_id, user_id, "bot", response, {"rules": rules})

    _main.db.collection("mood_entries").add({
        "user_id":          user_id,
        "mood":             predictions["sentiment"],
        "emotions":         predictions["emotions"],
        "audio_emotion":    predictions.get("audio_emotion"),
        "acoustic_emotion": predictions.get("acoustic_emotion"),
        "note":             text,
        "source":           "voice_call",
        "timestamp":        datetime.utcnow().isoformat()
    })

    return response, predictions

# =============================
# WEBSOCKET HANDLER (UPDATED)
# =============================

# =============================
# WEBSOCKET HANDLER
# =============================

CHUNK_SIZE = 512 * 1024  # 512 KB — safely under the 1 MB WS limit

@app.websocket("/ws/voice")
async def voice_ws(ws: WebSocket):
    await ws.accept()
    print("🎤 Client connected")

    user_id = ws.query_params.get("user_id", "anonymous")
    session_id = ws.query_params.get("session_id", str(uuid.uuid4()))
    tts_state = {}

    try:
        while True:
            try:
                message = await ws.receive()
            except RuntimeError:
                print("⚠️ Receive after disconnect — exiting")
                break

            if "text" in message:
                print("📩 Control:", message["text"])
                continue

            if "bytes" not in message:
                continue

            audio_bytes = message["bytes"]
            if len(audio_bytes) < 1000:
                print("⚠️ Too short, ignored")
                continue

            audio_path = convert_to_wav(audio_bytes)
            if not audio_path:
                continue

            try:
                user_text = await asyncio.to_thread(speech_to_text, audio_path)
                if not user_text.strip() or len(user_text.split()) < 2:
                    print(f"⚠️ Hallucination skipped: '{user_text}'")
                    if os.path.exists(audio_path):
                        os.remove(audio_path)
                    continue
            except Exception as e:
                print(f"❌ STT error: {e}")
                if os.path.exists(audio_path):
                    os.remove(audio_path)
                continue
            # audio_path intentionally kept alive for audio emotion analysis

            if not user_text.strip():
                continue

            print(f"🧑 User: {user_text}")

            # Send transcription immediately so Flutter shows it while processing
            await ws.send_json({
                "type":      "transcription",
                "user_text": user_text
            })

            try:
                bot_text, predictions = await asyncio.to_thread(
                    chatbot_response, user_text, session_id, user_id, audio_path
                )
            except Exception as e:
                print(f"❌ Chatbot: {e}")
                continue
            finally:
                if os.path.exists(audio_path):
                    os.remove(audio_path)

            print(f"🤖 Bot: {bot_text}")

            try:
                audio_response = await asyncio.wait_for(
                    asyncio.to_thread(text_to_speech, bot_text, tts_state),
                    timeout=15.0
                )
            except asyncio.TimeoutError:
                print("⚠️ TTS timeout — sending text only")
                audio_response = b""
            except Exception as e:
                print(f"❌ TTS error: {e}")
                audio_response = b""

            total_chunks = (len(audio_response) + CHUNK_SIZE - 1) // CHUNK_SIZE if audio_response else 0

            await ws.send_json({
                "type":         "response",
                "user_text":    user_text,
                "bot_text":     bot_text,
                "audio_chunks": total_chunks
            })

            if audio_response:
                for i in range(0, len(audio_response), CHUNK_SIZE):
                    await ws.send_bytes(audio_response[i:i + CHUNK_SIZE])
                    print(f"📤 Chunk {i // CHUNK_SIZE + 1}/{total_chunks}")

    except WebSocketDisconnect:
        print("❌ Client disconnected")
    except Exception as e:
        import traceback
        print(f"⚠️ Unhandled: {e}")
        traceback.print_exc()