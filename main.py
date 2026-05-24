# ============================================================================
# FASTAPI BACKEND — CBT THERAPY BOT
# ============================================================================
# pip install fastapi uvicorn torch transformers groq
#             firebase-admin python-dotenv pydantic
# ============================================================================

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from groq import Groq
import firebase_admin
from firebase_admin import credentials, firestore, messaging
from datetime import datetime
import uuid
import os
from dotenv import load_dotenv

from fastapi import UploadFile, File, Form
import tempfile
import whisper
import threading
from starlette.middleware.base import BaseHTTPMiddleware

load_dotenv()

# ============================================================================
# CONFIG
# ============================================================================
GROQ_API_KEY   = os.getenv("GROQ_API_KEY")
FIREBASE_CREDS = os.getenv("FIREBASE_CREDENTIALS_PATH", "firebase_credentials.json")
MODEL_PATH     = os.getenv("MODEL_PATH", "./model/best_model.pt")
TOKENIZER_PATH = os.getenv("TOKENIZER_PATH", "./model/tokenizer")
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================================
# LABELS
# ============================================================================
EMOTION_LABELS    = ["sadness", "anxiety_fear", "anger", "shame_guilt",
                     "joy_contentment", "love_care", "neutral"]       # 7
SENTIMENT_LABELS  = ["negative", "positive"]                          # 2
INTENT_LABELS     = ["inform", "question", "directive", "commissive"] # 4
EMPATHY_LABELS    = ["none", "weak", "strong"]                        # 3
DISTORTION_LABELS = ["catastrophizing", "mind_reading", "fortune_telling", "overgeneralizing",
                     "personalizing", "emotional_reasoning", "should_statements", "blaming"]  # 8
RISK_LABELS       = ["safe", "risk"]                                  # 2

# ============================================================================
# MODEL DEFINITION
# ============================================================================
import torch.nn as nn
from transformers import AutoModel

class MultiHeadMentalBERT(nn.Module):
    def __init__(self, model_name="mental/mental-bert-base-uncased"):
        super().__init__()
        self.encoder         = AutoModel.from_pretrained(model_name)
        self.dropout         = nn.Dropout(0.1)
        self.emotion_head    = nn.Linear(768, len(EMOTION_LABELS))      # 7
        self.distortion_head = nn.Linear(768, len(DISTORTION_LABELS))   # 8
        self.intent_head     = nn.Linear(768, len(INTENT_LABELS))       # 4
        self.sentiment_head  = nn.Linear(768, len(SENTIMENT_LABELS))    # 2
        self.risk_head       = nn.Linear(768, 2)                        # binary
        # Input: emotion(7) + sentiment(2) + risk(2) = 11
        self.empathy_meta    = nn.Sequential(
            nn.Linear(11, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 16), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(16, len(EMPATHY_LABELS))
        )

    def forward(self, input_ids, attention_mask=None, **kwargs):
        outputs          = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        x                = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs.last_hidden_state[:, 0, :]
        x                = self.dropout(x)
        emotion_logits   = self.emotion_head(x)
        sentiment_logits = self.sentiment_head(x)
        risk_logits      = self.risk_head(x)
        meta_features    = torch.cat([emotion_logits, sentiment_logits, risk_logits], dim=-1)
        return {
            "emotion_logits":    emotion_logits,
            "distortion_logits": self.distortion_head(x),
            "intent_logits":     self.intent_head(x),
            "sentiment_logits":  sentiment_logits,
            "risk_logits":       risk_logits,
            "empathy_logits":    self.empathy_meta(meta_features),
        }


# ============================================================================
# APP STARTUP
# ============================================================================
app = FastAPI(title="CBT Therapy Bot API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

mental_model = None
tokenizer    = None
db           = None
groq_client  = None

whisper_model = None

@app.on_event("startup")
async def startup():
    global mental_model, tokenizer, db, groq_client

    # Login to HuggingFace
    from huggingface_hub import login
    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
        print("✅ HuggingFace logged in")

    print("🚀 Starting CBT Therapy Bot API...")

    print("📦 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

    print("🧠 Loading MentalBERT model...")
    mental_model = MultiHeadMentalBERT("mental/mental-bert-base-uncased")
    mental_model = torch.nn.DataParallel(mental_model)
    mental_model.to(DEVICE)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    mental_model.load_state_dict(checkpoint)
    mental_model.eval()
    print(f"✅ Model loaded on {DEVICE}")

    print("🔥 Connecting to Firebase...")
    cred = credentials.Certificate(FIREBASE_CREDS)
    firebase_admin.initialize_app(cred)
    db = firestore.client()
    print("✅ Firebase connected")

    print("🤖 Initializing Groq...")
    groq_client = Groq(api_key=GROQ_API_KEY)
    print("✅ Groq ready")

    print("✅ API ready!")

    global whisper_model

    print("🎤 Loading Whisper model...")
    def load_whisper():
        global whisper_model
        whisper_model = whisper.load_model("tiny")
        print("✅ Whisper ready")
    
    threading.Thread(target=load_whisper, daemon=True).start()
    print("✅ Whisper ready")


# ============================================================================
# INFERENCE
# ============================================================================
def run_inference(text: str, threshold: float = 0.15) -> dict:
    # Don't run distortion detection on very short inputs
    is_short = len(text.split()) < 4
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding="max_length")
    with torch.no_grad():
        out = mental_model(
            input_ids=enc["input_ids"].to(DEVICE),
            attention_mask=enc["attention_mask"].to(DEVICE)
        )
        emotion_probs    = torch.sigmoid(out["emotion_logits"]).cpu().numpy()[0]
        distortion_probs = torch.sigmoid(out["distortion_logits"]).cpu().numpy()[0]
        sentiment_probs  = F.softmax(out["sentiment_logits"], dim=-1).cpu().numpy()[0]
        risk_probs       = F.softmax(out["risk_logits"], dim=-1).cpu().numpy()[0]
        empathy_probs    = F.softmax(out["empathy_logits"], dim=-1).cpu().numpy()[0]

    import numpy as np
    
    # Dynamic threshold: anchor to top score, accept within 0.20 of it, never below 0.20
    sorted_idx  = np.argsort(emotion_probs)[::-1]
    top_score   = emotion_probs[sorted_idx[0]]
    dynamic_thr = max(0.20, top_score - 0.20)

    emotion_scores = {}
    for i, p in enumerate(emotion_probs):
        label = EMOTION_LABELS[i]
        if p >= dynamic_thr:
            # Suppress neutral if any real emotion exceeds 0.30
            if label == "neutral" and any(
                emotion_probs[j] > 0.30
                for j in range(len(EMOTION_LABELS))
                if EMOTION_LABELS[j] != "neutral"
            ):
                continue
            emotion_scores[label] = round(float(p), 3)

    # Top-2 distortions above 0.25
    dist_sorted  = np.argsort(distortion_probs)[::-1]
    distortions = [] if is_short else [
        DISTORTION_LABELS[i] for i in dist_sorted[:2] 
        if distortion_probs[i] > 0.25
    ]
    # Map 3-class empathy → 0-4 level, boosted by risk
    risk_score    = round(float(risk_probs[1]), 3)
    empathy_raw   = int(empathy_probs.argmax())
    if empathy_raw == 0:
        empathy_level = 0
    elif empathy_raw == 1:
        empathy_level = 3 if risk_score > 0.4 else 2
    else:
        empathy_level = 4 if risk_score > 0.5 else 3

    if len(text.split()) < 4 and set(emotion_scores.keys()) <= {"neutral"}:
        empathy_level = 0
        distortions   = []

    return {
        # backward-compatible
        "emotions":   list(emotion_scores.keys()),
        "sentiment":  SENTIMENT_LABELS[int(sentiment_probs.argmax())],
        "risk":       RISK_LABELS[int(risk_probs.argmax())],
        "risk_score": risk_score,
        "empathy":    EMPATHY_LABELS[empathy_raw],
        # new
        "emotion_scores": emotion_scores,
        "distortions":    distortions,
        "empathy_level":  empathy_level,
    }


def check_response_empathy(response_text: str) -> str:
    """Check empathy level of a generated response"""
    enc = tokenizer(
        response_text, return_tensors="pt",
        truncation=True, max_length=128, padding="max_length"
    )
    with torch.no_grad():
        out           = mental_model(
            input_ids=enc["input_ids"].to(DEVICE),
            attention_mask=enc["attention_mask"].to(DEVICE)
        )
        empathy_probs = F.softmax(out["empathy_logits"], dim=-1).cpu().numpy()[0]
    return EMPATHY_LABELS[empathy_probs.argmax()]


# ============================================================================
# CBT RULE ENGINE
# ============================================================================
CRISIS_RESPONSE = """I can hear that you're going through something incredibly difficult right now. \
You don't have to face this alone. Please reach out to a crisis helpline immediately — \
they are available 24/7 and are here to help.\n\n\
🆘 International: https://www.befrienders.org\n\
🆘 US: 988 Suicide & Crisis Lifeline (call or text 988)\n\
🆘 UK: Samaritans — 116 123\n\
🆘 Pakistan: Umang — 0311-7786264\n\n\
If you are in immediate danger, please call emergency services (911/999/115)."""

# Words that always trigger crisis response regardless of risk score
CRISIS_WORDS = [
    "don't see the point", "end it", "hurt myself", "kill myself",
    "suicide", "suicidal", "want to die", "no reason to live",
    "want to disappear", "can't go on", "end my life", "take my life",
    "self harm", "cut myself", "overdose", "jump off"
]

# Off-topic requests that should be redirected
OFF_TOPIC_KEYWORDS = [
    "hack", "hacking", "malware", "virus", "exploit",
    "drug", "drugs", "illegal", "weapon", "bomb",
    "porn", "sex", "naked", "recipe", "code for",
    "write a program", "stock", "crypto", "invest"
]


def is_crisis(text: str, risk_score: float) -> bool:
    """Detect crisis — either high risk score OR explicit crisis language"""
    text_lower = text.lower()
    has_crisis_words = any(w in text_lower for w in CRISIS_WORDS)
    return has_crisis_words or risk_score > 0.85


def is_off_topic(text: str) -> bool:
    """Detect off-topic requests that should be redirected"""
    text_lower = text.lower()
    return any(w in text_lower for w in OFF_TOPIC_KEYWORDS)


OFF_TOPIC_RESPONSE = """I'm here specifically to support your mental health and emotional wellbeing. \
I'm not able to help with that request, but I'm happy to talk about how you're feeling, \
provide coping strategies, or just listen. Is there something on your mind today?"""


def detect_intent(text: str, sentiment: str, risk: str) -> str:
    text_lower = text.lower()
    if "?" in text or any(w in text_lower for w in ["how", "why", "what", "should i", "can i", "is it"]):
        return "question"
    if any(w in text_lower for w in ["thank", "thanks", "grateful", "appreciate"]):
        return "commissive"
    if sentiment == "negative":
        return "inform"
    return "none"


# 14 CBT techniques with LLM-readable descriptions
CBT_TECHNIQUES = {
    "cognitive_restructuring": "gently challenge distorted thinking by exploring evidence for/against the thought",
    "thought_record":          "walk through: situation → automatic thought → emotion",
    "decatastrophizing":       "help them assess how likely/bad the feared outcome really is",
    "reattribution":           "explore alternative explanations so they don't take all the blame",
    "behavioral_activation":   "suggest one small achievable activity matching their current energy",
    "opposite_action":         "encourage doing the opposite of what the emotion urges",
    "problem_solving":         "break problem into steps; focus on what IS in their control",
    "grounding_54321":         "guide a 5-4-3-2-1 sensory grounding exercise",
    "emotion_regulation":      "validate the feeling, then introduce one brief calming strategy",
    "urge_surfing":            "help them observe the anger/urge as a wave that passes",
    "self_compassion":         "ask: what would you say to a friend in this exact situation?",
    "mood_monitoring":         "invite them to rate the feeling 1-10 and notice what triggered it",
    "values_clarification":    "explore what matters most to reconnect with motivation",
    "active_listening":        "reflect back what you heard; validate; invite them to say more",
}

EMOTION_TECHNIQUE_MAP = {
    "sadness":         ["behavioral_activation", "opposite_action", "self_compassion",
                        "cognitive_restructuring", "values_clarification"],
    "anxiety_fear":    ["grounding_54321", "decatastrophizing", "cognitive_restructuring",
                        "emotion_regulation", "problem_solving"],
    "anger":           ["urge_surfing", "emotion_regulation", "cognitive_restructuring",
                        "reattribution", "problem_solving"],
    "shame_guilt":     ["self_compassion", "reattribution", "cognitive_restructuring",
                        "thought_record", "active_listening"],
    "joy_contentment": ["values_clarification", "behavioral_activation", "active_listening"],
    "love_care":       ["values_clarification", "active_listening"],
    "neutral":         ["mood_monitoring", "active_listening", "values_clarification"],
}

DISTORTION_BOOST = {
    "catastrophizing":     "decatastrophizing",
    "mind_reading":        "thought_record",
    "fortune_telling":     "decatastrophizing",
    "overgeneralizing":    "cognitive_restructuring",
    "personalizing":       "reattribution",
    "emotional_reasoning": "thought_record",
    "should_statements":   "self_compassion",
    "blaming":             "reattribution",
}

PUSHBACK_PHRASES = [
    "im good", "i'm good", "i am good", "im fine", "i'm fine",
    "not like that", "stop", "never mind", "forget it",
    "why are you", "youre pushy", "you're pushy", "too much"
]

def is_pushback(text: str) -> bool:
    tl = text.lower()
    return any(p in tl for p in PUSHBACK_PHRASES)


def _select_techniques(predictions: dict) -> list:
    emotion_scores = predictions.get("emotion_scores", {})
    distortions    = predictions.get("distortions", [])
    if not emotion_scores:
        return ["active_listening"]

    ranked          = sorted(emotion_scores.items(), key=lambda x: x[1], reverse=True)
    primary_emotion = ranked[0][0]
    primary_conf    = ranked[0][1]
    candidates      = list(EMOTION_TECHNIQUE_MAP.get(primary_emotion, ["active_listening"]))

    # Blend in technique from second emotion if close in confidence
    if len(ranked) > 1 and (primary_conf - ranked[1][1]) < 0.15:
        for t in EMOTION_TECHNIQUE_MAP.get(ranked[1][0], []):
            if t not in candidates:
                candidates.insert(1, t)
                break

    # Distortion boost prepended
    boosted = [DISTORTION_BOOST[d] for d in distortions if d in DISTORTION_BOOST]
    merged  = []
    for t in boosted + candidates:
        if t not in merged:
            merged.append(t)

    return merged[:2]  # max 2 keeps response focused


def _session_context(history: list) -> dict:
    if not history:
        return {"turns": 0, "plateau": False, "improving": False, "engaged": False}
    user_msgs  = [m for m in history if m.get("role") == "user"]
    sentiments = [
        m.get("metadata", {}).get("predictions", {}).get("sentiment")
        for m in history[-6:]
        if m.get("metadata", {}).get("predictions", {}).get("sentiment")
    ]
    pos, neg = sentiments.count("positive"), sentiments.count("negative")
    turns    = len(user_msgs)
    return {
        "turns":     turns,
        "plateau":   neg >= 3 and turns > 4,
        "improving": pos > neg and turns > 2,
        "engaged":   turns > 1,
    }

def apply_cbt_rules(text: str, predictions: dict, history: list = None) -> dict:
    if history is None:
        history = []

    sentiment  = predictions["sentiment"]
    risk_score = predictions["risk_score"]

    if is_off_topic(text):
        return {"action": "redirect", "tone": "neutral_informative",
                "techniques": [], "escalate": False, "intent": "none",
                "risk_score": risk_score, "off_topic": True,
                "empathy_level": 0, "session_ctx": {}}
    
    if is_pushback(text):
        return {
            "action": "back_off", "tone": "conversational",
            "techniques": [], "escalate": False, "intent": "check_in",
            "risk_score": risk_score, "off_topic": False,
            "empathy_level": 0, "session_ctx": {}
        }

    if is_crisis(text, risk_score):
        return {"action": "crisis_response", "tone": "urgent_caring",
                "techniques": [], "escalate": True, "intent": "crisis",
                "risk_score": risk_score, "off_topic": False,
                "empathy_level": 4, "session_ctx": {}}

    intent      = detect_intent(text, sentiment, predictions["risk"])
    techniques  = _select_techniques(predictions)
    session_ctx = _session_context(history)
    empathy_lvl = predictions.get("empathy_level", 2)

    if session_ctx["plateau"]:
        if "values_clarification" not in techniques:
            techniques = ["values_clarification"] + techniques[:1]
        empathy_lvl = min(4, empathy_lvl + 1)

    if session_ctx["improving"] and "behavioral_activation" not in techniques:
        techniques = techniques[:1] + ["behavioral_activation"]

    if risk_score > 0.80:
        tone = "urgent_caring"
    elif risk_score > 0.50 or empathy_lvl >= 3:
        tone = "warm_supportive"
    elif sentiment == "negative":
        tone = "gentle_curious"
    else:
        tone = "conversational"

    if intent == "question":
        action = "psychoeducation"
    elif intent == "commissive":
        action = "affirm_and_build"
    elif session_ctx["improving"]:
        action = "celebrate_and_consolidate"
    elif session_ctx["engaged"]:
        action = "deepen_exploration"
    else:
        action = "empathize_and_suggest"

    return {"action": action, "tone": tone, "techniques": techniques,
            "escalate": False, "intent": intent, "risk_score": risk_score,
            "off_topic": False, "empathy_level": empathy_lvl,
            "session_ctx": session_ctx}

_SYSTEM_PROMPT = (
    "You are a supportive peer trained in CBT. Talk like a caring friend — never a therapist. "
    "STRICT RULES: reply in 1-3 SHORT sentences only. No lists. No long paragraphs. "
    "If the user says they're fine or pushes back, BELIEVE THEM and back off immediately. "
    "Never repeat what the user said back to them at length. Never over-explain."
    "Never assume the user is already feeling bad, talk with them normally until they share an issue"
    "Never start by implying that the user needs help, until they share an issue"
)

_EMPATHY_LEVELS = {
    0: "match their energy — brief, light, conversational",
    1: "warm but relaxed; 1-2 sentences of acknowledgement before anything practical",
    2: "acknowledge the feeling genuinely before moving; stay human and natural",
    3: "lead with real warmth; make them feel heard before suggesting anything",
    4: "deep validation first — they need to know you truly get it",
}

_ACTION_GUIDANCE = {
    "psychoeducation":           "Answer their question clearly and simply. One idea, max.",
    "affirm_and_build":          "Acknowledge their progress genuinely, then invite reflection on what helped.",
    "celebrate_and_consolidate": "Notice the positive shift warmly, then explore what they'd like to work on next.",
    "deepen_exploration":        "Go a bit deeper — ask about the root, not just the surface.",
    "empathize_and_suggest":     "Acknowledge what they're feeling, then gently introduce one practical idea.",
    "active_listening":          "Reflect back what you heard and ask one curious follow-up.",
    "redirect":                  "Kindly explain you're focused on emotional support, then invite them to share.",
    "crisis_response":           "Express genuine concern and provide crisis resources clearly.",
    "back_off": "They've signaled they're okay or that you're being too much. Respect that immediately. Say something light and leave the door open — nothing more.",
}


def build_prompt(text: str, predictions: dict, rules: dict, history: list) -> tuple:
    """Returns (system_prompt, user_prompt)."""
    empathy_lvl = rules.get("empathy_level", 2)
    techniques  = rules.get("techniques", [])
    action      = rules.get("action", "active_listening")
    tone        = rules.get("tone", "conversational")
    session_ctx = rules.get("session_ctx", {})
    emotions    = predictions.get("emotions", [])
    distortions = predictions.get("distortions", [])

    length_target = (
        "1-2 sentences" if empathy_lvl <= 1 and tone == "conversational" else
        "3-4 sentences" if empathy_lvl >= 4 or tone == "urgent_caring" else
        "2-3 sentences"
    )

    tech_lines = ""
    if techniques and action not in ("redirect", "crisis_response"):
        descs = [f"  • {t}: {CBT_TECHNIQUES[t]}" for t in techniques if t in CBT_TECHNIQUES]
        if descs:
            tech_lines = "\nNaturally weave in (don't name them):\n" + "\n".join(descs)

    ctx_note = (
        "\nNote: User seems stuck — try a fresh angle." if session_ctx.get("plateau") else
        "\nNote: Signs of progress — acknowledge briefly and build on it." if session_ctx.get("improving") else
        "\nNote: First message — keep it open and welcoming." if session_ctx.get("turns", 0) == 0 else ""
    )

    dist_note = (
        f"\nThinking pattern detected: {', '.join(distortions)}. Address gently without naming it."
        if distortions else ""
    )

    history_str = ""
    if history:
        lines = []
        for m in history[-4:]:
            role = "Them" if m["role"] == "user" else "You"
            lines.append(f"{role}: {m['content']}")
        history_str = "\n\nRecent:\n" + "\n".join(lines)

    user_prompt = f"""{history_str}

Them: "{text}"

Detected: {', '.join(emotions) if emotions else 'unclear'} | Sentiment: {predictions['sentiment']} | Risk: {predictions['risk_score']:.2f}

Your job: {_ACTION_GUIDANCE.get(action, 'Listen and respond naturally.')}
Empathy: {_EMPATHY_LEVELS.get(empathy_lvl, _EMPATHY_LEVELS[2])}
Length: {length_target}
{tech_lines}{dist_note}{ctx_note}

End with one open question (unless crisis). Write only your reply."""

    return _SYSTEM_PROMPT, user_prompt


def generate_response(text: str, predictions: dict, rules: dict, history: list) -> str:
    system_prompt, user_prompt = build_prompt(text, predictions, rules, history)

    risk_score  = predictions.get("risk_score", 0.0)
    empathy_lvl = rules.get("empathy_level", 2)
    temperature = (
        0.55 if risk_score > 0.60 or empathy_lvl >= 3 else
        0.80 if rules.get("tone") == "conversational" else
        0.68
    )

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        max_tokens=80,        # hard ceiling
        temperature=temperature,
    ).choices[0].message.content.strip()

    if response.lower().startswith("you:"):
        response = response[4:].strip()

    return response


# ============================================================================
# FIREBASE HELPERS
# ============================================================================
def get_history(session_id: str) -> list:
    doc = db.collection("sessions").document(session_id).get()
    return doc.to_dict().get("messages", []) if doc.exists else []


def save_message(session_id: str, user_id: str, role: str,
                 content: str, metadata: dict = None):
    msg = {
        "role":      role,
        "content":   content,
        "timestamp": datetime.utcnow().isoformat(),
    }
    if metadata:
        msg["metadata"] = metadata
    db.collection("sessions").document(session_id).set({
        "user_id":    user_id,
        "messages":   firestore.ArrayUnion([msg]),
        "updated_at": datetime.utcnow().isoformat()
    }, merge=True)


def save_crisis_alert(session_id: str, user_id: str, message: str):
    db.collection("crisis_alerts").add({
        "user_id":    user_id,
        "session_id": session_id,
        "message":    message,
        "timestamp":  datetime.utcnow().isoformat(),
        "resolved":   False
    })
    print(f"🚨 Crisis alert saved for session {session_id}")


# ============================================================================
# REQUEST / RESPONSE MODELS
# ============================================================================
class ChatRequest(BaseModel):
    message:    str
    session_id: Optional[str] = None
    user_id:    str


class ChatResponse(BaseModel):
    response:    str
    session_id:  str
    escalated:   bool
    predictions: dict
    rules:       dict
    response_id: str


class FeedbackRequest(BaseModel):
    response_id: str
    session_id:  str
    user_id:     str
    message:     str
    response:    str
    feedback:    int  # 1 = thumbs up, -1 = thumbs down


class MoodRequest(BaseModel):
    user_id:   str
    mood:      str
    emotions:  Optional[List[str]] = []
    note:      Optional[str]       = ""
    source:    Optional[str]       = "manual"


class NotificationRequest(BaseModel):
    user_id:   str
    fcm_token: str
    title:     str
    body:      str
    schedule:  Optional[str] = None


# ============================================================================
# ENDPOINTS
# ============================================================================
@app.get("/")
def root():
    return {"status": "ok", "message": "CBT Therapy Bot API is running"}


@app.get("/health")
def health():
    return {
        "status":   "ok",
        "model":    "loaded" if mental_model else "not loaded",
        "device":   DEVICE,
        "firebase": "connected" if db else "not connected",
        "groq":     "ready" if groq_client else "not ready",
    }


# ── Chat ──────────────────────────────────────────────────────────────────────
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    session_id  = request.session_id or str(uuid.uuid4())
    response_id = str(uuid.uuid4())
    history     = get_history(session_id)
    predictions = run_inference(request.message)
    rules       = apply_cbt_rules(request.message, predictions)

    # Save user message
    save_message(session_id, request.user_id, "user", request.message,
                 {"predictions": predictions})

    # Auto log mood from chat
    db.collection("mood_entries").add({
        "user_id":   request.user_id,
        "mood":      predictions["sentiment"],
        "emotions":  predictions["emotions"],
        "note":      request.message,
        "source":    "chat",
        "timestamp": datetime.utcnow().isoformat()
    })

    # Handle crisis
    if rules["escalate"]:
        save_crisis_alert(session_id, request.user_id, request.message)
        save_message(session_id, request.user_id, "bot", CRISIS_RESPONSE,
                     {"escalated": True, "response_id": response_id})
        return ChatResponse(
            response=CRISIS_RESPONSE, session_id=session_id,
            escalated=True, predictions=predictions,
            rules=rules, response_id=response_id
        )

    # Handle off-topic
    if rules.get("off_topic"):
        save_message(session_id, request.user_id, "bot", OFF_TOPIC_RESPONSE,
                     {"off_topic": True, "response_id": response_id})
        return ChatResponse(
            response=OFF_TOPIC_RESPONSE, session_id=session_id,
            escalated=False, predictions=predictions,
            rules=rules, response_id=response_id
        )

    # Generate response
    response = generate_response(request.message, predictions, rules, history)

    # Save bot response
    save_message(session_id, request.user_id, "bot", response, {
        "rules": rules, "response_id": response_id
    })

    return ChatResponse(
        response=response, session_id=session_id, escalated=False,
        predictions=predictions, rules=rules, response_id=response_id
    )

#voice chat
@app.post("/voice-chat")
async def voice_chat(
    file: UploadFile = File(...),
    user_id: str = Form(""),
    session_id: Optional[str] = Form(None)
):
    if not user_id:
        raise HTTPException(status_code=400, detail="user_id required")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        # 🎤 Transcribe
        result = whisper_model.transcribe(tmp_path)
        text = result["text"].strip()

        if not text:
            raise HTTPException(status_code=400, detail="Could not transcribe audio")

        # 🔁 SAME PIPELINE AS /chat
        session_id  = session_id or str(uuid.uuid4())
        response_id = str(uuid.uuid4())
        history     = get_history(session_id)

        predictions = run_inference(text)
        rules       = apply_cbt_rules(text, predictions)

        save_message(session_id, user_id, "user", text,
                     {"predictions": predictions, "source": "voice"})

        db.collection("mood_entries").add({
            "user_id": user_id,
            "mood": predictions["sentiment"],
            "emotions": predictions["emotions"],
            "note": text,
            "source": "voice",
            "timestamp": datetime.utcnow().isoformat()
        })

        if rules["escalate"]:
            save_crisis_alert(session_id, user_id, text)
            save_message(session_id, user_id, "bot", CRISIS_RESPONSE,
                         {"escalated": True, "response_id": response_id})

            return {
                "transcription": text,
                "response": CRISIS_RESPONSE,
                "session_id": session_id,
                "escalated": True
            }

        if rules.get("off_topic"):
            save_message(session_id, user_id, "bot", OFF_TOPIC_RESPONSE,
                         {"off_topic": True, "response_id": response_id})

            return {
                "transcription": text,
                "response": OFF_TOPIC_RESPONSE,
                "session_id": session_id,
                "escalated": False
            }

        response = generate_response(text, predictions, rules, history)

        save_message(session_id, user_id, "bot", response, {
            "rules": rules,
            "response_id": response_id
        })

        return {
            "transcription": text,
            "response": response,
            "session_id": session_id,
            "escalated": False
        }

    finally:
        os.remove(tmp_path)


# ── Feedback ──────────────────────────────────────────────────────────────────
@app.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    """User submits thumbs up/down on a bot response"""
    if request.feedback not in [1, -1]:
        raise HTTPException(status_code=400, detail="Feedback must be 1 or -1")

    db.collection("feedback").add({
        "response_id": request.response_id,
        "session_id":  request.session_id,
        "user_id":     request.user_id,
        "message":     request.message,
        "response":    request.response,
        "feedback":    request.feedback,
        "timestamp":   datetime.utcnow().isoformat()
    })
    return {"status": "ok", "message": "Feedback saved"}


@app.get("/feedback/summary")
async def get_feedback_summary():
    """Get feedback summary — admin use"""
    feedback = db.collection("feedback").stream()
    total, positive, negative = 0, 0, 0
    for f in feedback:
        data = f.to_dict()
        total += 1
        if data["feedback"] == 1:
            positive += 1
        else:
            negative += 1
    return {
        "total":    total,
        "positive": positive,
        "negative": negative,
        "rate":     f"{(positive/total*100):.1f}%" if total > 0 else "N/A"
    }


# ── Mood Tracking ─────────────────────────────────────────────────────────────
@app.post("/mood")
async def log_mood(request: MoodRequest):
    """Manually log a mood entry"""
    db.collection("mood_entries").add({
        "user_id":   request.user_id,
        "mood":      request.mood,
        "emotions":  request.emotions,
        "note":      request.note,
        "source":    request.source,
        "timestamp": datetime.utcnow().isoformat()
    })
    return {"status": "ok", "message": "Mood logged"}


@app.get("/mood/{user_id}")
async def get_mood_history(user_id: str, limit: int = 30):
    """Get mood history for a user"""
    entries = db.collection("mood_entries")\
                .where("user_id", "==", user_id)\
                .order_by("timestamp", direction=firestore.Query.DESCENDING)\
                .limit(limit)\
                .stream()
    return {"user_id": user_id,
            "entries": [e.to_dict() | {"id": e.id} for e in entries]}


@app.get("/mood/{user_id}/summary")
async def get_mood_summary(user_id: str):
    """Get mood summary stats for a user"""
    entries = db.collection("mood_entries")\
                .where("user_id", "==", user_id)\
                .stream()

    from collections import Counter
    mood_counts    = Counter()
    emotion_counts = Counter()
    total          = 0

    for e in entries:
        data = e.to_dict()
        mood_counts[data.get("mood", "unknown")] += 1
        for em in data.get("emotions", []):
            emotion_counts[em] += 1
        total += 1

    return {
        "user_id":       user_id,
        "total_entries": total,
        "mood_counts":   dict(mood_counts),
        "top_emotions":  dict(emotion_counts.most_common(5)),
    }


# ── Progress Report ───────────────────────────────────────────────────────────
@app.post("/progress/{user_id}/generate")
async def generate_progress_report(user_id: str):
    """Generate a weekly progress report using Groq"""
    entries = db.collection("mood_entries")\
                .where("user_id", "==", user_id)\
                .order_by("timestamp", direction=firestore.Query.DESCENDING)\
                .limit(30)\
                .stream()

    entries_list = [e.to_dict() for e in entries]
    if not entries_list:
        raise HTTPException(status_code=404, detail="No mood data found for this user")

    from collections import Counter
    mood_counts    = Counter(e.get("mood") for e in entries_list)
    emotion_counts = Counter(em for e in entries_list for em in e.get("emotions", []))

    prompt = f"""Based on the following mood tracking data for a therapy app user,
generate a warm, encouraging weekly progress report in 4-5 sentences.

Mood distribution: {dict(mood_counts)}
Most common emotions: {dict(emotion_counts.most_common(5))}
Total check-ins: {len(entries_list)}

Guidelines:
- Be encouraging and positive
- Highlight any improvements
- Suggest one simple CBT technique based on patterns
- Never diagnose or use clinical terms
- End with a motivational note

Generate the report:"""

    report = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.7
    ).choices[0].message.content.strip()

    db.collection("progress_reports").add({
        "user_id":      user_id,
        "report":       report,
        "mood_stats":   dict(mood_counts),
        "generated_at": datetime.utcnow().isoformat()
    })

    return {"user_id": user_id, "report": report, "mood_stats": dict(mood_counts)}


@app.get("/progress/{user_id}")
async def get_progress_reports(user_id: str):
    """Get all progress reports for a user"""
    reports = db.collection("progress_reports")\
                .where("user_id", "==", user_id)\
                .order_by("generated_at", direction=firestore.Query.DESCENDING)\
                .stream()
    return {"user_id": user_id,
            "reports": [r.to_dict() | {"id": r.id} for r in reports]}


# ── Notifications ─────────────────────────────────────────────────────────────
@app.post("/notifications/send")
async def send_notification(request: NotificationRequest):
    """Send a push notification via FCM"""
    message = messaging.Message(
        notification=messaging.Notification(
            title=request.title,
            body=request.body,
        ),
        token=request.fcm_token,
    )
    response = messaging.send(message)
    db.collection("notifications").add({
        "user_id":   request.user_id,
        "title":     request.title,
        "body":      request.body,
        "sent_at":   datetime.utcnow().isoformat(),
        "status":    "sent",
        "fcm_token": request.fcm_token
    })
    return {"status": "ok", "message_id": response}


@app.get("/notifications/{user_id}")
async def get_notifications(user_id: str):
    """Get notification history for a user"""
    notifs = db.collection("notifications")\
               .where("user_id", "==", user_id)\
               .order_by("sent_at", direction=firestore.Query.DESCENDING)\
               .stream()
    return {"user_id": user_id,
            "notifications": [n.to_dict() | {"id": n.id} for n in notifs]}


# ── Chat History ──────────────────────────────────────────────────────────────
@app.get("/history/{session_id}")
def get_chat_history(session_id: str):
    history = get_history(session_id)
    if not history:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "messages": history}


@app.delete("/history/{session_id}")
def delete_chat_history(session_id: str):
    db.collection("sessions").document(session_id).delete()
    return {"status": "ok", "message": f"Session {session_id} deleted"}


# ── Admin ─────────────────────────────────────────────────────────────────────
@app.get("/admin/crisis-alerts")
async def get_crisis_alerts(resolved: bool = False):
    alerts = db.collection("crisis_alerts")\
               .where("resolved", "==", resolved)\
               .stream()
    return {"alerts": [a.to_dict() | {"id": a.id} for a in alerts]}


@app.patch("/admin/crisis-alerts/{alert_id}/resolve")
async def resolve_crisis_alert(alert_id: str):
    db.collection("crisis_alerts").document(alert_id).update({"resolved": True})
    return {"status": "ok", "message": f"Alert {alert_id} resolved"}


@app.get("/admin/sessions")
async def get_all_sessions():
    sessions = db.collection("sessions").stream()
    return {"sessions": [s.to_dict() | {"id": s.id} for s in sessions]}


@app.get("/admin/feedback")
async def get_all_feedback():
    feedback = db.collection("feedback").stream()
    return {"feedback": [f.to_dict() | {"id": f.id} for f in feedback]}


# ============================================================================
# RUN
# ============================================================================
if __name__ == "__main__":
    import voice_call_server
    import video_call_server
    
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        ws_ping_interval=None,   # ← disables uvicorn's ping entirely
        ws_ping_timeout=None,
    )
