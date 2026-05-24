# ============================================================================
# VIDEO CALL SERVER — Real-time audio (STT→CBT→TTS) + facial emotion detection
# ============================================================================
# pip install fastapi websockets opencv-python deepface tf-keras numpy
# ============================================================================

import os
import uuid
import asyncio
import base64
import subprocess
from datetime import datetime

import cv2
import numpy as np
from deepface import DeepFace
from fastapi import WebSocket, WebSocketDisconnect
from audio_emotion import compute_audio_emotion, fuse_audio_emotion
from starlette.websockets import WebSocketState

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

import whisper

# ============================================================================
# CONFIG
# ============================================================================
PIPER_PATH  = r"D:\piper\piper.exe"
MODEL_PATH  = r"D:\piper\models\en_US-lessac-medium.onnx"
OUTPUT_DIR  = "temp_video_audio"
CHUNK_SIZE  = 512 * 1024   # 512 KB

os.makedirs(OUTPUT_DIR, exist_ok=True)

whisper_model = whisper.load_model("tiny")

# ============================================================================
# DEEPFACE EMOTION → YOUR EMOTION LABEL MAPPING
# DeepFace returns: angry, disgust, fear, happy, sad, surprise, neutral
# We map to your model's labels
# ============================================================================
DEEPFACE_TO_LABEL = {
    "angry":    "anger",
    "disgust":  "anger",
    "fear":     "anxiety_fear",
    "sad":      "sadness",
    "happy":    "joy_contentment",
    "surprise": "anxiety_fear",
    "neutral":  "neutral",
}


# ============================================================================
# FACIAL EMOTION DETECTION
# Called with a base64-encoded JPEG frame sent from Flutter
# ============================================================================
def detect_face_emotion(frame_b64: str) -> dict:
    """
    Decode a base64 JPEG frame, run DeepFace, return dominant emotion
    mapped to your label system.
    Returns: {"face_emotion": str, "face_confidence": float} or {} on failure
    """
    try:
        img_bytes = base64.b64decode(frame_b64)
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        frame     = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if frame is None:
            return {}

        result = DeepFace.analyze(
            frame,
            actions=["emotion"],
            enforce_detection=False,   # don't crash if no face detected
            silent=True
        )

        # DeepFace returns a list; take first face
        if isinstance(result, list):
            result = result[0]

        dominant    = result.get("dominant_emotion", "neutral")
        emotion_map = result.get("emotion", {})
        confidence  = round(float(emotion_map.get(dominant, 0.0)) / 100.0, 3)
        mapped      = DEEPFACE_TO_LABEL.get(dominant, "neutral")

        return {"face_emotion": mapped, "face_confidence": confidence}

    except Exception as e:
        print(f"⚠️ DeepFace error: {e}")
        return {}


# ============================================================================
# FUSE FACE EMOTION INTO PREDICTIONS
# Boosts the face-detected emotion score in predictions["emotion_scores"]
# so CBT rule engine weights it alongside text-detected emotions
# ============================================================================
def fuse_emotions(predictions: dict, face_result: dict) -> dict:
    """
    Merge facial emotion into text-based predictions.
    If face emotion matches a text emotion → boost its score.
    If face emotion is new → add it with face_confidence as score.
    Empathy level bumped if face shows distress and text missed it.
    """
    if not face_result:
        return predictions   # no face detected — use text predictions as-is

    face_emotion    = face_result["face_emotion"]
    face_confidence = face_result["face_confidence"]
    emotion_scores  = dict(predictions.get("emotion_scores", {}))

    DISTRESS_EMOTIONS = {"sadness", "anxiety_fear", "anger", "shame_guilt"}

    if face_emotion in emotion_scores:
        # Boost existing score — weighted average (text 60%, face 40%)
        old_score = emotion_scores[face_emotion]
        emotion_scores[face_emotion] = round(old_score * 0.6 + face_confidence * 0.4, 3)
    else:
        # Add face emotion if confidence is meaningful
        if face_confidence > 0.25:
            emotion_scores[face_emotion] = round(face_confidence * 0.4, 3)

    # Bump empathy if face shows distress but text was neutral/positive
    current_empathy = predictions.get("empathy_level", 2)
    text_emotions   = set(predictions.get("emotions", []))
    face_is_distress = face_emotion in DISTRESS_EMOTIONS and face_confidence > 0.40
    text_missed_it   = not (text_emotions & DISTRESS_EMOTIONS)

    if face_is_distress and text_missed_it:
        current_empathy = min(4, current_empathy + 1)

    # Rebuild emotions list from updated scores
    updated_emotions = list(emotion_scores.keys())

    return {
        **predictions,
        "emotion_scores":  emotion_scores,
        "emotions":        updated_emotions,
        "empathy_level":   current_empathy,
        "face_emotion":    face_emotion,
        "face_confidence": face_confidence,
    }


# ============================================================================
# AUDIO UTILS  (same as voice_call_server.py)
# ============================================================================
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


def speech_to_text(audio_path: str) -> str:
    result = whisper_model.transcribe(audio_path, language="en", fp16=False)
    return result["text"].strip()


def text_to_speech(text: str, tts_state: dict) -> bytes:
    prev = tts_state.get("process")
    if prev and prev.poll() is None:
        prev.terminate()

    output_path = os.path.join(OUTPUT_DIR, f"{uuid.uuid4()}.wav")

    proc = subprocess.Popen(
        [PIPER_PATH, "-m", MODEL_PATH, "-f", output_path,
         "--sentence-silence", "0.1"],   # ← reduce silence between sentences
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


# ============================================================================
# CBT PIPELINE  (video-aware version of chatbot_response)
# ============================================================================
import asyncio

async def video_chatbot_response_async(
    text: str, session_id: str, user_id: str, face_result: dict
) -> tuple:
    history = get_history(session_id)

    # Run inference and face fusion (fast, local)
    predictions = run_inference(text)
    predictions = fuse_emotions(predictions, face_result)
    rules = apply_cbt_rules(text, predictions, history)

    if rules["escalate"]:
        save_message(session_id, user_id, "user", text,
                     {"predictions": predictions, "source": "video_call"})
        save_message(session_id, user_id, "bot", CRISIS_RESPONSE,
                     {"escalated": True})
        save_crisis_alert(session_id, user_id, text)
        return CRISIS_RESPONSE, predictions

    if rules.get("off_topic"):
        save_message(session_id, user_id, "user", text,
                     {"predictions": predictions, "source": "video_call"})
        save_message(session_id, user_id, "bot", OFF_TOPIC_RESPONSE,
                     {"off_topic": True})
        return OFF_TOPIC_RESPONSE, predictions

    # Run Groq LLM + Firebase history save concurrently
    loop = asyncio.get_event_loop()
    response = await loop.run_in_executor(
        None, generate_response, text, predictions, rules, history
    )

    # Save messages concurrently with TTS (don't await here)
    asyncio.create_task(_save_messages(
        session_id, user_id, text, response, predictions, rules
    ))

    return response, predictions


async def _save_messages(session_id, user_id, text, response, predictions, rules):
    """Fire-and-forget message saving — doesn't block TTS"""
    save_message(session_id, user_id, "user", text,
                 {"predictions": predictions, "source": "video_call"})
    save_message(session_id, user_id, "bot", response, {"rules": rules})
    _main.db.collection("mood_entries").add({
        "user_id":   user_id,
        "mood":      predictions["sentiment"],
        "emotions":  predictions["emotions"],
        "face_emotion": predictions.get("face_emotion"),
        "note":      text,
        "source":    "video_call",
        "timestamp": datetime.utcnow().isoformat()
    })


# ============================================================================
# WEBSOCKET — /ws/video
#
# Flutter sends TWO message types:
#
#   1. Binary  → raw PCM audio chunk (same as voice call)
#                Sent when user stops speaking (is_final)
#
#   2. JSON text → camera frame for emotion detection
#      {
#        "type":     "frame",
#        "frame_b64": "<base64 JPEG>"
#      }
#
# Backend sends:
#
#   {"type": "transcription", "user_text": "..."}          ← after STT
#   {"type": "face", "face_emotion": "...", "confidence": 0.87}  ← after frame
#   {"type": "response", "user_text": "...",
#    "bot_text": "...", "audio_chunks": N,
#    "face_emotion": "...", "face_confidence": 0.87}        ← before audio
#   <binary chunks × N>                                     ← WAV audio
# ============================================================================

@app.websocket("/ws/video")
async def video_ws(ws: WebSocket, user_id: str = "anonymous", session_id: str = None):
    await ws.accept()
    print("📹 Video client connected")

    user_id    = ws.query_params.get("user_id", "anonymous")
    session_id = ws.query_params.get("session_id", str(uuid.uuid4()))
    tts_state  = {}

    # Holds the latest face result — updated whenever Flutter sends a frame
    # Audio processing uses whatever face result is most recent
    latest_face_result: dict = {}

    try:
        while True:
            try:
                message = await ws.receive()
            except RuntimeError:
                print("⚠️ Receive after disconnect")
                break

            # ── JSON message (camera frame) ───────────────────────────────
            if "text" in message:
                try:
                    import json
                    data     = json.loads(message["text"])
                    msg_type = data.get("type", "")

                    if msg_type == "frame":
                        frame_b64 = data.get("frame_b64", "")
                        if frame_b64:
                            # Run face detection in thread — don't block WS loop
                            face_result = await asyncio.to_thread(
                                detect_face_emotion, frame_b64
                            )
                            if face_result:
                                latest_face_result = face_result
                                # Send face result back so Flutter can show emotion label
                                await ws.send_json({
                                    "type":         "face",
                                    "face_emotion":  face_result.get("face_emotion"),
                                    "confidence":    face_result.get("face_confidence"),
                                })
                                print(f"😐 Face: {face_result}")

                except Exception as e:
                    print(f"⚠️ JSON parse error: {e}")
                continue

            # ── Binary message (audio PCM) ────────────────────────────────
            if "bytes" not in message:
                continue

            audio_bytes = message["bytes"]
            if len(audio_bytes) < 1000:
                print("⚠️ Audio too short, ignored")
                continue

            audio_path = convert_to_wav(audio_bytes)
            if not audio_path:
                continue

            # STT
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

            # Send transcription immediately
            await ws.send_json({
                "type":      "transcription",
                "user_text": user_text
            })

            # CBT pipeline with fused face emotion
            try:
                bot_text, predictions = await video_chatbot_response_async(
                    user_text, session_id, user_id,
                    latest_face_result
                )
            except Exception as e:
                print(f"❌ Chatbot error: {e}")
                continue
            finally:
                if os.path.exists(audio_path):
                    os.remove(audio_path)

            print(f"🤖 Bot: {bot_text}")
            
            # Start TTS immediately in background
            tts_task = asyncio.create_task(
                asyncio.to_thread(text_to_speech, bot_text, tts_state)
            )

            # Send text to Flutter immediately — don't wait for TTS
            await ws.send_json({
                "type":      "response",
                "user_text": user_text,
                "bot_text":  bot_text,
                "audio_chunks": -1,  # Flutter knows audio is coming
                "face_emotion":    predictions.get("face_emotion"),
                "face_confidence": predictions.get("face_confidence"),
            })

            try:
                audio_response = await asyncio.wait_for(tts_task, timeout=15.0)
            except asyncio.TimeoutError:
                print("⚠️ TTS timeout")
                audio_response = b""
            except Exception as e:
                print(f"❌ TTS error: {e}")
                audio_response = b""

            total_chunks = (len(audio_response) + CHUNK_SIZE - 1) // CHUNK_SIZE if audio_response else 0

            # Send chunk count so Flutter knows how many to expect
            await ws.send_json({
                "type": "audio_ready",
                "audio_chunks": total_chunks
            })

            if audio_response:
                for i in range(0, len(audio_response), CHUNK_SIZE):
                    await ws.send_bytes(audio_response[i:i + CHUNK_SIZE])
                    print(f"📤 Chunk {i // CHUNK_SIZE + 1}/{total_chunks}")

    except WebSocketDisconnect:
        print("📹 Video client disconnected")
    except Exception as e:
        import traceback
        print(f"⚠️ Unhandled error: {e}")
        traceback.print_exc()