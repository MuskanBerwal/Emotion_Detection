"""
Voice Emotion Model Trainer
============================
Trains an SVM classifier on the RAVDESS dataset for speech emotion recognition.

Emotions: neutral, calm, happy, sad, angry, fearful, disgust, surprised
Dataset:  https://zenodo.org/record/1188976 (RAVDESS)

Usage:
    1. Download RAVDESS dataset and extract to ./data/ravdess/
    2. Run: python train_voice_model.py
    3. Model saved to ./models/voice_emotion_model.pkl
"""

import os
import numpy as np
import librosa
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
import pickle
import json

# RAVDESS emotion codes in filename
RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}


def extract_features(file_path, n_mfcc=40):
    """Extract comprehensive audio features for emotion recognition."""
    try:
        y, sr = librosa.load(file_path, sr=22050, duration=3, offset=0.5)

        # MFCCs
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        mfcc_mean = np.mean(mfccs.T, axis=0)
        mfcc_std = np.std(mfccs.T, axis=0)
        mfcc_delta = np.mean(librosa.feature.delta(mfccs).T, axis=0)

        # Chroma
        stft = np.abs(librosa.stft(y))
        chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sr).T, axis=0)

        # Mel Spectrogram
        mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr).T, axis=0)

        # Spectral features
        spectral_contrast = np.mean(librosa.feature.spectral_contrast(S=stft, sr=sr).T, axis=0)
        spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
        spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))

        # Rhythmic features
        zcr = np.mean(librosa.feature.zero_crossing_rate(y))
        rms = np.mean(librosa.feature.rms(y=y))

        # Tonnetz
        y_harmonic = librosa.effects.harmonic(y)
        tonnetz = np.mean(librosa.feature.tonnetz(y=y_harmonic, sr=sr).T, axis=0)

        features = np.hstack([
            mfcc_mean, mfcc_std, mfcc_delta,
            chroma, mel[:20],  # only first 20 mel bands to reduce dimensionality
            spectral_contrast,
            [spectral_centroid, spectral_rolloff, spectral_bandwidth, zcr, rms],
            tonnetz
        ])
        return features
    except Exception as e:
        print(f"Error extracting features from {file_path}: {e}")
        return None


def load_ravdess_data(data_path="./data/ravdess"):
    """Load RAVDESS dataset and extract features."""
    X, y = [], []
    total = 0

    for actor_dir in sorted(os.listdir(data_path)):
        actor_path = os.path.join(data_path, actor_dir)
        if not os.path.isdir(actor_path):
            continue
        for fname in os.listdir(actor_path):
            if not fname.endswith(".wav"):
                continue
            # RAVDESS filename format: 03-01-06-01-02-01-12.wav
            parts = fname.replace(".wav", "").split("-")
            if len(parts) < 3:
                continue
            emotion_code = parts[2]
            if emotion_code not in RAVDESS_EMOTIONS:
                continue

            fpath = os.path.join(actor_path, fname)
            features = extract_features(fpath)
            if features is not None:
                X.append(features)
                y.append(RAVDESS_EMOTIONS[emotion_code])
                total += 1
                if total % 50 == 0:
                    print(f"  Processed {total} files...")

    print(f"\nTotal samples loaded: {total}")
    print(f"Emotion distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
    return np.array(X), np.array(y)


def train_and_evaluate(X, y):
    """Train multiple classifiers and select the best one."""
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    models = {
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=10, gamma="scale", probability=True))
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(n_estimators=200, random_state=42))
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("gb", GradientBoostingClassifier(n_estimators=100, random_state=42))
        ]),
    }

    best_model = None
    best_acc = 0
    best_name = ""

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"  Accuracy: {acc:.4f} ({acc*100:.2f}%)")
        print(classification_report(y_test, y_pred, target_names=le.classes_))

        if acc > best_acc:
            best_acc = acc
            best_model = model
            best_name = name

    print(f"\n{'='*50}")
    print(f"Best Model: {best_name} (Accuracy: {best_acc*100:.2f}%)")
    return best_model, le


def save_model(model, label_encoder, output_dir="./models"):
    """Save trained model and label encoder."""
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "voice_emotion_model.pkl")
    le_path = os.path.join(output_dir, "label_encoder.pkl")

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(le_path, "wb") as f:
        pickle.dump(label_encoder, f)

    # Save emotion labels as JSON for the API
    labels = label_encoder.classes_.tolist()
    with open(os.path.join(output_dir, "emotion_labels.json"), "w") as f:
        json.dump(labels, f)

    print(f"\n[✓] Model saved to {model_path}")
    print(f"[✓] Label encoder saved to {le_path}")
    print(f"[✓] Labels: {labels}")


def predict_single(audio_path, model_path="./models/voice_emotion_model.pkl",
                   le_path="./models/label_encoder.pkl"):
    """Predict emotion for a single audio file."""
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(le_path, "rb") as f:
        le = pickle.load(f)

    features = extract_features(audio_path)
    if features is None:
        return None

    proba = model.predict_proba([features])[0]
    classes = le.classes_

    results = sorted(zip(classes, proba), key=lambda x: x[1], reverse=True)
    print("\n=== Prediction ===")
    for emotion, prob in results:
        bar = "█" * int(prob * 30)
        print(f"  {emotion:<12} {bar:<30} {prob*100:.2f}%")

    return results[0][0]


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "predict":
        # Usage: python train_voice_model.py predict path/to/audio.wav
        predict_single(sys.argv[2])
    else:
        print("=" * 60)
        print("  VOICE EMOTION RECOGNITION - TRAINING SCRIPT")
        print("=" * 60)
        print("\nLoading RAVDESS dataset...")

        data_path = "./data/ravdess"
        if not os.path.exists(data_path):
            print(f"\n[!] Dataset not found at {data_path}")
            print("Please download RAVDESS from: https://zenodo.org/record/1188976")
            print("Extract to ./data/ravdess/ with structure:")
            print("  data/ravdess/Actor_01/03-01-01-01-01-01-01.wav")
            print("  data/ravdess/Actor_02/...")
            exit(1)

        X, y = load_ravdess_data(data_path)
        model, le = train_and_evaluate(X, y)
        save_model(model, le)
        print("\n[✓] Training complete! Model ready for use in app.py")
