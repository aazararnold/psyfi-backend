# ============================================================================
# AUDIO EMOTION ANALYSIS
# Analyzes BOTH acoustic features (pitch, energy, tempo) AND
# transcription-based NLP — then fuses them into one result
# ============================================================================
# pip install librosa
# ============================================================================

import numpy as np
import librosa

# ── Label mapping ─────────────────────────────────────────────────────────────
ACOUSTIC_TO_LABEL = {
    "sad":     "sadness",
    "anxious": "anxiety_fear",
    "angry":   "anger",
    "calm":    "neutral",
    "happy":   "joy_contentment",
}


# ============================================================================
# ACOUSTIC FEATURE EXTRACTION
# ============================================================================
def extract_acoustic_features(audio_path: str) -> dict:
    """
    Load WAV and extract features relevant to emotional state.
    Purely signal-based — nothing to do with the words.
    """
    try:
        y, sr = librosa.load(audio_path, sr=16000, mono=True)

        if len(y) < sr * 0.5:   # under 0.5s — too short to analyze
            return {}

        features = {}

        # ── Pitch ────────────────────────────────────────────────────────
        # High pitch → anxiety/excitement; low → sadness/calm
        f0, voiced_flag, _ = librosa.pyin(
            y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sr
        )
        voiced_f0 = f0[voiced_flag] if voiced_flag is not None else np.array([])
        features["pitch_mean"]  = float(np.nanmean(voiced_f0)) if len(voiced_f0) > 0 else 0.0
        features["pitch_std"]   = float(np.nanstd(voiced_f0))  if len(voiced_f0) > 0 else 0.0
        features["pitch_range"] = float(np.nanmax(voiced_f0) - np.nanmin(voiced_f0)) if len(voiced_f0) > 0 else 0.0

        # ── Energy / RMS ──────────────────────────────────────────────────
        # Low energy → sadness; high → anger/anxiety
        rms = librosa.feature.rms(y=y)[0]
        features["energy_mean"] = float(np.mean(rms))
        features["energy_std"]  = float(np.std(rms))

        # ── Tempo (speech rate proxy) ─────────────────────────────────────
        # Fast → anxiety/anger; slow → sadness
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        features["tempo"] = float(tempo) if np.isscalar(tempo) else float(tempo[0])

        # ── Zero-Crossing Rate ────────────────────────────────────────────
        # High ZCR + high energy → anger/harsh voice
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features["zcr_mean"] = float(np.mean(zcr))

        # ── MFCCs (voice quality / timbre) ────────────────────────────────
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        for i in range(13):
            features[f"mfcc_{i}_mean"] = float(np.mean(mfccs[i]))
            features[f"mfcc_{i}_std"]  = float(np.std(mfccs[i]))

        # ── Spectral Centroid (brightness) ────────────────────────────────
        # Bright → arousal (anger/anxiety); dark → sadness
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features["spectral_centroid_mean"] = float(np.mean(centroid))

        # ── Voiced Fraction (pauses / hesitation) ─────────────────────────
        features["voiced_fraction"] = (
            float(np.sum(voiced_flag) / len(voiced_flag))
            if voiced_flag is not None and len(voiced_flag) > 0
            else 0.5
        )

        return features

    except Exception as e:
        print(f"⚠️ Acoustic feature extraction error: {e}")
        return {}


# ============================================================================
# ACOUSTIC EMOTION CLASSIFICATION
# Rule-based thresholds derived from speech emotion research
# ============================================================================
def classify_acoustic_emotion(features: dict) -> dict:
    """
    Classifies emotion from acoustic features alone (no words).
    Returns {"acoustic_emotion": str, "acoustic_confidence": float,
             "acoustic_scores": dict} or {} if ambiguous/failed.
    """
    if not features:
        return {}

    energy    = features.get("energy_mean",             0)
    pitch_m   = features.get("pitch_mean",              0)
    pitch_std = features.get("pitch_std",               0)
    tempo     = features.get("tempo",                   0)
    zcr       = features.get("zcr_mean",                0)
    centroid  = features.get("spectral_centroid_mean",  0)
    voiced_f  = features.get("voiced_fraction",       0.5)

    scores = {"sad": 0.0, "anxious": 0.0, "angry": 0.0, "calm": 0.0, "happy": 0.0}

    # ── Sadness ───────────────────────────────────────────────────────────
    if energy < 0.015:        scores["sad"]     += 0.35
    if pitch_m < 140:         scores["sad"]     += 0.20
    if tempo < 70:            scores["sad"]     += 0.20
    if voiced_f < 0.40:       scores["sad"]     += 0.15   # many pauses
    if pitch_std < 20:        scores["sad"]     += 0.10   # monotone

    # ── Anxiety / Fear ────────────────────────────────────────────────────
    if pitch_std > 60:        scores["anxious"] += 0.30   # unstable pitch
    if tempo > 130:           scores["anxious"] += 0.25   # fast speech
    if energy > 0.04:         scores["anxious"] += 0.20
    if voiced_f > 0.80:       scores["anxious"] += 0.15   # few pauses
    if pitch_m > 220:         scores["anxious"] += 0.10   # high pitch

    # ── Anger ─────────────────────────────────────────────────────────────
    if energy > 0.06:         scores["angry"]   += 0.35   # loud
    if zcr > 0.08:            scores["angry"]   += 0.25   # harsh voice
    if centroid > 2500:       scores["angry"]   += 0.20   # bright/sharp
    if tempo > 110:           scores["angry"]   += 0.10
    if pitch_std > 40:        scores["angry"]   += 0.10

    # ── Happy ─────────────────────────────────────────────────────────────
    if 0.025 < energy < 0.06: scores["happy"]   += 0.25
    if 160 < pitch_m < 240:   scores["happy"]   += 0.25
    if pitch_std > 30:        scores["happy"]   += 0.15   # expressive
    if tempo > 100:           scores["happy"]   += 0.20
    if voiced_f > 0.65:       scores["happy"]   += 0.15

    # ── Calm / Neutral ────────────────────────────────────────────────────
    if 0.015 <= energy <= 0.04:  scores["calm"] += 0.30
    if 120 <= pitch_m <= 180:    scores["calm"] += 0.25
    if 70 <= tempo <= 110:       scores["calm"] += 0.20
    if pitch_std < 40:           scores["calm"] += 0.15
    if 0.40 <= voiced_f <= 0.75: scores["calm"] += 0.10

    total = sum(scores.values())
    if total == 0:
        return {}

    for k in scores:
        scores[k] = round(scores[k] / total, 3)

    dominant   = max(scores, key=scores.get)
    confidence = scores[dominant]

    if confidence < 0.30:    # too ambiguous
        return {}

    mapped_scores = {ACOUSTIC_TO_LABEL.get(k, k): v for k, v in scores.items()}
    return {
        "acoustic_emotion":    ACOUSTIC_TO_LABEL.get(dominant, "neutral"),
        "acoustic_confidence": confidence,
        "acoustic_scores":     mapped_scores,
    }


# ============================================================================
# TRANSCRIPTION-BASED FUSION HELPER
# MentalBERT already handles NLP — this just extracts its emotion
# as a weighted signal to combine with acoustics
# ============================================================================
def get_text_emotion_signal(predictions: dict) -> dict:
    """
    Pulls the top emotion and its score from MentalBERT predictions
    to use as the NLP signal in audio fusion.
    """
    emotion_scores = predictions.get("emotion_scores", {})
    if not emotion_scores:
        return {}

    ranked = sorted(emotion_scores.items(), key=lambda x: x[1], reverse=True)
    top_emotion, top_score = ranked[0]

    return {"nlp_emotion": top_emotion, "nlp_confidence": top_score}


# ============================================================================
# FINAL AUDIO EMOTION — FUSE ACOUSTIC + NLP
# ============================================================================
def compute_audio_emotion(audio_path: str, predictions: dict) -> dict:
    """
    Main entry point.
    Combines:
      - Acoustic features from the WAV file (how they sound)
      - NLP emotion from MentalBERT predictions (what they said)

    Returns {
        "audio_emotion":     str,   ← final fused label to display
        "audio_confidence":  float,
        "acoustic_emotion":  str,   ← raw acoustic result
        "nlp_emotion":       str,   ← raw NLP result
    } or {} on failure.
    """
    import os
    try:
        if not audio_path or not os.path.exists(audio_path):
            return {}
        if os.path.getsize(audio_path) < 20000:   # under ~1s — not worth processing
            return {}
    except Exception:
        return {}
    
    acoustic_result = classify_acoustic_emotion(extract_acoustic_features(audio_path))
    nlp_signal      = get_text_emotion_signal(predictions)

    # ── Case 1: Both signals available — fuse them ─────────────────────
    if acoustic_result and nlp_signal:
        a_emotion = acoustic_result["acoustic_emotion"]
        a_conf    = acoustic_result["acoustic_confidence"]
        n_emotion = nlp_signal["nlp_emotion"]
        n_conf    = nlp_signal["nlp_confidence"]

        if a_emotion == n_emotion:
            # Both agree → high confidence, use that emotion
            fused_confidence = round(min(1.0, (a_conf * 0.45 + n_conf * 0.55)), 3)
            final_emotion    = a_emotion
        else:
            # Disagreement → NLP wins (60%) but acoustic still pulls weight (40%)
            # Pick the one with higher weighted score
            a_weighted = a_conf * 0.40
            n_weighted = n_conf * 0.60
            if n_weighted >= a_weighted:
                final_emotion    = n_emotion
                fused_confidence = round(n_weighted, 3)
            else:
                final_emotion    = a_emotion
                fused_confidence = round(a_weighted, 3)

        return {
            "audio_emotion":    final_emotion,
            "audio_confidence": fused_confidence,
            "acoustic_emotion": a_emotion,
            "nlp_emotion":      n_emotion,
        }

    # ── Case 2: Only acoustic available ────────────────────────────────
    if acoustic_result:
        return {
            "audio_emotion":    acoustic_result["acoustic_emotion"],
            "audio_confidence": acoustic_result["acoustic_confidence"],
            "acoustic_emotion": acoustic_result["acoustic_emotion"],
            "nlp_emotion":      None,
        }

    # ── Case 3: Only NLP available (acoustic failed) ───────────────────
    if nlp_signal and nlp_signal["nlp_confidence"] > 0.30:
        return {
            "audio_emotion":    nlp_signal["nlp_emotion"],
            "audio_confidence": round(nlp_signal["nlp_confidence"] * 0.55, 3),
            "acoustic_emotion": None,
            "nlp_emotion":      nlp_signal["nlp_emotion"],
        }

    return {}


# ============================================================================
# FUSE AUDIO EMOTION INTO PREDICTIONS DICT
# Same pattern as fuse_emotions() in video_call_server.py
# ============================================================================
def fuse_audio_emotion(predictions: dict, audio_result: dict) -> dict:
    """
    Merges the final audio emotion back into the predictions dict
    so the CBT rule engine sees it alongside text predictions.
    Weights: text baseline 65%, audio signal 35%.
    """
    if not audio_result:
        return predictions

    audio_emotion    = audio_result["audio_emotion"]
    audio_confidence = audio_result["audio_confidence"]
    emotion_scores   = dict(predictions.get("emotion_scores", {}))

    DISTRESS_EMOTIONS = {"sadness", "anxiety_fear", "anger", "shame_guilt"}

    if audio_emotion in emotion_scores:
        old = emotion_scores[audio_emotion]
        emotion_scores[audio_emotion] = round(old * 0.65 + audio_confidence * 0.35, 3)
    else:
        if audio_confidence > 0.30:
            emotion_scores[audio_emotion] = round(audio_confidence * 0.35, 3)

    # Bump empathy if audio catches distress that text missed
    current_empathy   = predictions.get("empathy_level", 2)
    text_emotions     = set(predictions.get("emotions", []))
    audio_is_distress = audio_emotion in DISTRESS_EMOTIONS and audio_confidence > 0.40
    text_missed_it    = not (text_emotions & DISTRESS_EMOTIONS)

    if audio_is_distress and text_missed_it:
        current_empathy = min(4, current_empathy + 1)

    return {
        **predictions,
        "emotion_scores":    emotion_scores,
        "emotions":          list(emotion_scores.keys()),
        "empathy_level":     current_empathy,
        "audio_emotion":     audio_emotion,
        "audio_confidence":  audio_confidence,
        "acoustic_emotion":  audio_result.get("acoustic_emotion"),
        "nlp_emotion":       audio_result.get("nlp_emotion"),
    }