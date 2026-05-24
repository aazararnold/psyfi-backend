# 🧠 PsyFi Backend — CBT Therapy AI Engine

> Multimodal AI-powered Cognitive Behavioral Therapy backend delivering real-time mental health support via text, voice, and video sessions.

**Final Year Project — FAST-NU Karachi, 2024–25**
**Team:** Aazar Arnold Khokhar (Group Lead) · Rao Abdul Hadi · Rohit Kumar
**Supervisor:** Dr. Nouman Durrani

---

## 🏗️ Architecture Overview

```
Flutter App
    │
    ├── POST /chat              → Text CBT pipeline
    ├── POST /voice-chat        → Voice HTTP pipeline
    ├── WS   /ws/voice          → Real-time voice WebSocket
    └── WS   /ws/video          → Real-time video + facial emotion WebSocket
              │
              ├── Whisper ASR       (speech → text)
              ├── MentalBERT        (6-head emotion/risk/empathy classifier)
              ├── DeepFace          (facial emotion from camera frames)
              ├── Emotion Fusion    (60% text + 40% face weighted merge)
              ├── CBT Rule Engine   (14 techniques, session-aware)
              ├── LLaMA 3.3 70B     (response generation via Groq)
              ├── Piper TTS         (text → WAV audio)
              └── Firebase          (auth, storage, crisis alerts)
```

---

## ✨ Key Features

- **Multimodal emotion detection** — fuses NLP, voice, and facial expressions
- **6-head MentalBERT classifier** — emotion, distortion, intent, sentiment, risk, empathy
- **14-technique CBT rule engine** — session-aware, distortion-boosted, adaptive empathy
- **Real-time voice/video pipeline** — WebSocket binary streaming with async TTS
- **Crisis safety system** — bypasses LLM on risk detection, fires admin alert < 100ms
- **Mood tracking & progress reports** — auto-logged per session, weekly AI summaries

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| API Framework | FastAPI + Uvicorn |
| NLP Model | MentalBERT (fine-tuned, 6 heads) |
| Speech-to-Text | OpenAI Whisper (tiny/small) |
| Facial Emotion | DeepFace + OpenCV |
| LLM | LLaMA 3.3 70B via Groq API |
| Text-to-Speech | Piper TTS |
| Database | Firebase Firestore |
| Auth & Push | Firebase Auth + FCM |
| ML Framework | PyTorch + HuggingFace Transformers |

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.10+
- FFmpeg installed (`winget install ffmpeg` on Windows)
- Piper TTS binary + ONNX model
- Firebase project with credentials
- Groq API key

### 1. Clone & install dependencies
```bash
git clone https://github.com/YOUR_USERNAME/psyfi-backend.git
cd psyfi-backend

python -m venv myenv
myenv\Scripts\activate       # Windows
# source myenv/bin/activate  # Linux/Mac

pip install -r requirements.txt
```

### 2. Set up environment variables
Create a `.env` file:
```env
GROQ_API_KEY=your_groq_api_key
FIREBASE_CREDENTIALS_PATH=firebase_credentials.json
MODEL_PATH=./model/best_model.pt
TOKENIZER_PATH=./model/tokenizer
HF_TOKEN=your_huggingface_token
```

### 3. Download model weights
Download `best_model.pt` from [Google Drive link] and place it in `./model/`.

### 4. Add Firebase credentials
Download your `firebase_credentials.json` from Firebase Console and place it in the root directory.

### 5. Run the server
```bash
python main.py
```

API will be available at `http://localhost:8000`
Swagger docs at `http://localhost:8000/docs`

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/chat` | Text-based CBT chat |
| POST | `/voice-chat` | Voice upload → CBT response |
| WS | `/ws/voice` | Real-time voice session |
| WS | `/ws/video` | Real-time video + face emotion |
| GET | `/mood/{user_id}` | Mood history |
| POST | `/mood` | Log mood entry |
| POST | `/progress/{user_id}/generate` | Generate weekly report |
| GET | `/history/{session_id}` | Chat history |
| GET | `/admin/crisis-alerts` | Crisis alert dashboard |

---

## 🧠 Model Architecture

```python
MultiHeadMentalBERT
├── Encoder: mental/mental-bert-base-uncased
├── emotion_head    → 7 classes (sadness, anxiety, anger, shame, joy, love, neutral)
├── distortion_head → 8 classes (catastrophizing, mind reading, ...)
├── intent_head     → 4 classes (inform, question, directive, commissive)
├── sentiment_head  → 2 classes (negative, positive)
├── risk_head       → 2 classes (safe, at-risk)
└── empathy_meta    → 3 classes → mapped to 0–4 scale
```

---

## 🔒 Crisis Safety

- Triggers on **16 keyword phrases** OR **risk_score > 0.85**
- Bypasses LLM entirely — returns hardcoded crisis response
- Fires Firebase alert to admin dashboard
- Provides helplines: Pakistan (Umang), UK (Samaritans), US (988), International (Befrienders)

---

## 📁 Project Structure

```
psyfi-backend/
├── main.py                 # FastAPI app, MentalBERT inference, CBT engine
├── voice_call_server.py    # Real-time voice WebSocket pipeline
├── video_call_server.py    # Real-time video + DeepFace pipeline
├── audio_emotion.py        # Audio emotion analysis (librosa)
├── model/
│   ├── best_model.pt       # Trained MentalBERT weights (download separately)
│   └── tokenizer/          # HuggingFace tokenizer files
├── requirements.txt
├── .env.example
└── firebase_credentials.json  # NOT included — add your own
```

---

## ⚠️ Disclaimer

PsyFi is a research project and self-help tool. It is **not a substitute for professional mental health care**. If you are in crisis, please contact emergency services or a mental health professional immediately.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.