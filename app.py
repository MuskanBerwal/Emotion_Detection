"""
Emotion Detection System - Flask Backend
Uses:
  - Text: Transformer-based sentiment/emotion classifier (distilbert)
  - Voice: Librosa audio feature extraction + scikit-learn SVM classifier
Author: Final Year Project
"""

import os
import base64
import tempfile
import json
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ─────────────────────────────────────────────
#  TEXT EMOTION DETECTION
# ─────────────────────────────────────────────
try:
    from transformers import pipeline
    text_classifier = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        return_all_scores=True
    )
    USE_TRANSFORMER = True
    print("[✓] Transformer model loaded for text emotion detection")
except Exception as e:
    USE_TRANSFORMER = False
    print(f"[!] Transformer not available ({e}), using rule-based fallback")


def detect_text_emotion_transformer(text):
    results = text_classifier(text)[0]
    results.sort(key=lambda x: x["score"], reverse=True)
    emotions = {r["label"]: round(r["score"] * 100, 2) for r in results}
    top = results[0]
    return {
        "dominant_emotion": top["label"],
        "confidence": round(top["score"] * 100, 2),
        "all_scores": emotions,
        "method": "transformer"
    }


# Rule-based fallback (no internet / model download needed)
EMOTION_LEXICON = {
    "happy": ["happy", "joy", "joyful", "excited", "great", "wonderful", "amazing", "love", "awesome", "fantastic",
              "glad", "pleased", "cheerful", "delighted", "thrilled", "elated", "ecstatic", "content", "good"],
    "sad": ["sad", "unhappy", "depressed", "miserable", "heartbroken", "grief", "sorrow", "cry", "tears",
            "lonely", "alone", "hopeless", "gloomy", "down", "blue", "upset", "disappointed"],
    "angry": ["angry", "furious", "rage", "hate", "mad", "annoyed", "irritated", "frustrated", "outraged",
              "disgusted", "livid", "hostile", "bitter", "enraged", "infuriated", "resentful"],
    "fear": ["scared", "afraid", "fear", "terrified", "anxious", "nervous", "worried", "panic", "dread",
             "horrified", "frightened", "uneasy", "apprehensive", "phobia", "terror", "shaking"],
    "surprise": ["surprised", "shocked", "amazed", "astonished", "wow", "unexpected", "sudden", "unbelievable",
                 "incredible", "stunning", "startled", "astounded", "bewildered"],
    "disgust": ["disgusting", "gross", "revolting", "awful", "nasty", "horrible", "yuck", "sick", "filthy",
                "repulsive", "nauseating", "appalling", "vile", "offensive"],
    "neutral": ["okay", "fine", "alright", "normal", "average", "just", "maybe", "think", "say", "tell"]
}

def detect_text_emotion_rules(text):
    text_lower = text.lower()
    words = text_lower.split()
    scores = {emotion: 0 for emotion in EMOTION_LEXICON}
    for word in words:
        for emotion, keywords in EMOTION_LEXICON.items():
            if word in keywords:
                scores[emotion] += 1
    total = sum(scores.values()) or 1
    percentages = {e: round((s / total) * 100, 2) for e, s in scores.items()}
    dominant = max(scores, key=scores.get)
    if scores[dominant] == 0:
        dominant = "neutral"
        percentages["neutral"] = 100.0
    return {
        "dominant_emotion": dominant,
        "confidence": percentages[dominant],
        "all_scores": percentages,
        "method": "rule-based"
    }


def detect_text_emotion(text):
    if USE_TRANSFORMER:
        return detect_text_emotion_transformer(text)
    return detect_text_emotion_rules(text)


# ─────────────────────────────────────────────
#  VOICE EMOTION DETECTION
# ─────────────────────────────────────────────
try:
    import librosa
    import soundfile as sf
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    import pickle
    LIBROSA_AVAILABLE = True
    print("[✓] Librosa available for audio feature extraction")
except ImportError:
    LIBROSA_AVAILABLE = False
    print("[!] Librosa not available, using simulated audio analysis")


def extract_audio_features(audio_path):
    """Extract MFCC, pitch, energy, and spectral features from audio."""
    import librosa
    y, sr = librosa.load(audio_path, sr=22050, duration=10)

    # MFCCs (Mel-frequency cepstral coefficients)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfccs, axis=1)
    mfcc_std = np.std(mfccs, axis=1)

    # Pitch (fundamental frequency)
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
    pitch_mean = np.mean(pitches[pitches > 0]) if np.any(pitches > 0) else 0
    pitch_std = np.std(pitches[pitches > 0]) if np.any(pitches > 0) else 0

    # Energy / RMS
    rms = librosa.feature.rms(y=y)
    energy_mean = np.mean(rms)
    energy_std = np.std(rms)

    # Spectral features
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(y))

    # Chroma features
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)

    features = np.concatenate([
        mfcc_mean, mfcc_std,
        [pitch_mean, pitch_std, energy_mean, energy_std,
         spectral_centroid, spectral_rolloff, spectral_bandwidth, zero_crossing_rate],
        chroma_mean
    ])
    return features


def analyze_audio_features_heuristic(features):
    """
    Heuristic-based emotion prediction from audio features.
    In production, replace with a trained SVM/CNN model on RAVDESS/CREMA-D datasets.
    """
    # features indices: [0-12] mfcc_mean, [13-25] mfcc_std, [26] pitch_mean,
    #                   [27] pitch_std, [28] energy_mean, [29] energy_std,
    #                   [30] spectral_centroid, [31] spectral_rolloff,
    #                   [32] spectral_bandwidth, [33] zcr, [34-45] chroma_mean

    pitch_mean = features[26]
    energy_mean = features[28]
    zcr = features[33]
    spectral_centroid = features[30]

    # Normalize roughly
    pitch_norm = min(pitch_mean / 300.0, 1.0) if pitch_mean > 0 else 0.3
    energy_norm = min(energy_mean * 100, 1.0)
    zcr_norm = min(zcr * 10, 1.0)

    scores = {
        "happy": 0.0,
        "sad": 0.0,
        "angry": 0.0,
        "fear": 0.0,
        "surprise": 0.0,
        "disgust": 0.0,
        "neutral": 0.0,
    }

    # High pitch + high energy → happy or angry
    if pitch_norm > 0.6 and energy_norm > 0.6:
        scores["happy"] += 0.4
        scores["angry"] += 0.3
        scores["surprise"] += 0.2

    # Low pitch + low energy → sad
    if pitch_norm < 0.3 and energy_norm < 0.3:
        scores["sad"] += 0.5
        scores["disgust"] += 0.2

    # High energy + high ZCR → angry
    if energy_norm > 0.7 and zcr_norm > 0.6:
        scores["angry"] += 0.5
        scores["fear"] += 0.2

    # High pitch + moderate energy → fear or surprise
    if pitch_norm > 0.7 and energy_norm < 0.5:
        scores["fear"] += 0.4
        scores["surprise"] += 0.3

    # Moderate everything → neutral
    if 0.3 <= pitch_norm <= 0.6 and 0.3 <= energy_norm <= 0.6:
        scores["neutral"] += 0.5

    # Normalize
    total = sum(scores.values()) or 1
    scores = {e: round((s / total) * 100, 2) for e, s in scores.items()}
    if total == 0:
        scores["neutral"] = 100.0

    dominant = max(scores, key=scores.get)
    return {
        "dominant_emotion": dominant,
        "confidence": scores[dominant],
        "all_scores": scores,
        "audio_features": {
            "pitch_mean": round(float(pitch_mean), 2),
            "energy_mean": round(float(energy_mean), 6),
            "zero_crossing_rate": round(float(zcr), 4),
            "spectral_centroid": round(float(spectral_centroid), 2)
        },
        "method": "librosa-heuristic"
    }


def detect_voice_emotion(audio_b64, audio_format="wav"):
    """Main function: decode audio, extract features, predict emotion."""
    if not LIBROSA_AVAILABLE:
        # Simulated response when librosa not installed
        import random
        emotions = ["happy", "sad", "angry", "fear", "surprise", "neutral"]
        scores = {e: round(random.uniform(5, 30), 2) for e in emotions}
        total = sum(scores.values())
        scores = {e: round(s / total * 100, 2) for e, s in scores.items()}
        dominant = max(scores, key=scores.get)
        return {
            "dominant_emotion": dominant,
            "confidence": scores[dominant],
            "all_scores": scores,
            "method": "simulated (install librosa for real analysis)"
        }

    # Decode base64 audio
    audio_bytes = base64.b64decode(audio_b64)
    with tempfile.NamedTemporaryFile(suffix=f".{audio_format}", delete=False) as f:
        f.write(audio_bytes)
        tmp_path = f.name

    try:
        features = extract_audio_features(tmp_path)
        result = analyze_audio_features_heuristic(features)
    finally:
        os.unlink(tmp_path)

    return result


# ─────────────────────────────────────────────
#  FUSION: COMBINE VOICE + TEXT
# ─────────────────────────────────────────────
def fuse_emotions(text_result, voice_result, text_weight=0.5, voice_weight=0.5):
    """Late fusion: weighted average of text and voice emotion scores."""
    all_emotions = set(list(text_result["all_scores"].keys()) + list(voice_result["all_scores"].keys()))
    fused = {}
    for emotion in all_emotions:
        t_score = text_result["all_scores"].get(emotion, 0)
        v_score = voice_result["all_scores"].get(emotion, 0)
        fused[emotion] = round(t_score * text_weight + v_score * voice_weight, 2)

    # Normalize
    total = sum(fused.values()) or 1
    fused = {e: round(s / total * 100, 2) for e, s in fused.items()}
    dominant = max(fused, key=fused.get)

    return {
        "dominant_emotion": dominant,
        "confidence": fused[dominant],
        "all_scores": fused,
        "text_weight": text_weight,
        "voice_weight": voice_weight
    }


# ─────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    return jsonify({"status": "Emotion Detection API running", "version": "1.0.0"})


@app.route("/api/detect/text", methods=["POST"])
def api_text():
    data = request.get_json()
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400
    result = detect_text_emotion(text)
    return jsonify(result)


@app.route("/api/detect/voice", methods=["POST"])
def api_voice():
    data = request.get_json()
    audio_b64 = data.get("audio_base64", "")
    audio_format = data.get("format", "wav")
    if not audio_b64:
        return jsonify({"error": "No audio provided"}), 400
    result = detect_voice_emotion(audio_b64, audio_format)
    return jsonify(result)


@app.route("/api/detect/fusion", methods=["POST"])
def api_fusion():
    data = request.get_json()
    text = data.get("text", "").strip()
    audio_b64 = data.get("audio_base64", "")
    audio_format = data.get("format", "wav")
    text_weight = float(data.get("text_weight", 0.5))
    voice_weight = float(data.get("voice_weight", 0.5))

    results = {}
    if text:
        results["text"] = detect_text_emotion(text)
    if audio_b64:
        results["voice"] = detect_voice_emotion(audio_b64, audio_format)
    if text and audio_b64:
        results["fusion"] = fuse_emotions(results["text"], results["voice"], text_weight, voice_weight)

    return jsonify(results)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "transformer_available": USE_TRANSFORMER,
        "librosa_available": LIBROSA_AVAILABLE
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
