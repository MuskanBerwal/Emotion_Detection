# 🧠 EmotionAI — Multimodal Emotion Detection System
**Final Year Project | Machine Learning | Voice + Text Analysis**

---

## 📋 Project Overview

EmotionAI is a complete multimodal emotion detection system that analyzes human emotions from:
- **Text** — using a fine-tuned DistilRoBERTa Transformer model
- **Voice** — using MFCC + Spectral feature extraction with SVM classifier
- **Fusion** — combining both modalities with weighted late fusion

### Detected Emotions
`happy` · `sad` · `angry` · `fear` · `surprise` · `disgust` · `neutral` · `calm`

---

## 🗂️ Project Structure

```
emotion-detection/
├── backend/
│   ├── app.py                 # Flask REST API server
│   ├── train_voice_model.py   # Voice model training script
│   └── requirements.txt       # Python dependencies
├── frontend/
│   └── index.html             # Complete web application
└── README.md
```

---

## 🚀 Quick Start

### Step 1 — Install Dependencies

```bash
cd backend
pip install -r requirements.txt
```

**For GPU support (optional):**
```bash
pip install torch==2.2.0+cu118 --index-url https://download.pytorch.org/whl/cu118
```

### Step 2 — Run the Backend

```bash
cd backend
python app.py
```

The API will start at `http://localhost:5000`

### Step 3 — Open the Frontend

Simply open `frontend/index.html` in your browser.

> **Demo Mode**: The frontend works standalone in demo mode (no backend required).  
> Set `const DEMO_MODE = false` in the HTML to connect to the real API.

---

## 🧪 Training the Voice Model (Optional)

The backend includes a heuristic audio analyzer out of the box. For better accuracy, train on the RAVDESS dataset:

### Download Dataset
1. Go to: https://zenodo.org/record/1188976
2. Download `Audio_Speech_Actors_01-24.zip`
3. Extract to `backend/data/ravdess/`

### Train
```bash
cd backend
python train_voice_model.py
```

Expected accuracy: **~75-82%** on RAVDESS test set.

---

## 🔌 REST API Reference

### Text Emotion Detection
```http
POST /api/detect/text
Content-Type: application/json

{ "text": "I am so excited about this!" }
```

**Response:**
```json
{
  "dominant_emotion": "happy",
  "confidence": 89.2,
  "all_scores": {
    "happy": 89.2,
    "surprise": 5.1,
    "neutral": 3.2,
    ...
  },
  "method": "transformer"
}
```

---

### Voice Emotion Detection
```http
POST /api/detect/voice
Content-Type: application/json

{
  "audio_base64": "<base64 encoded WAV/WebM>",
  "format": "wav"
}
```

---

### Fusion (Text + Voice)
```http
POST /api/detect/fusion
Content-Type: application/json

{
  "text": "I am happy!",
  "audio_base64": "<base64>",
  "format": "wav",
  "text_weight": 0.5,
  "voice_weight": 0.5
}
```

---

## 🤖 ML Models Used

### Text: `j-hartmann/emotion-english-distilroberta-base`
- Based on DistilRoBERTa (lighter, faster BERT variant)
- Fine-tuned on 6 emotion datasets including GoEmotions
- ~82M parameters
- Detects: anger, disgust, fear, joy, neutral, sadness, surprise

### Voice: MFCC + SVM Pipeline
| Feature | Description |
|---------|-------------|
| MFCC (40 coefficients) | Mel-frequency cepstral representation of the audio spectrum |
| Delta MFCC | Rate of change of MFCC features |
| Chroma | 12 pitch class features |
| Mel Spectrogram | Frequency content over time |
| Spectral Contrast | Difference in spectral peaks vs valleys |
| Zero Crossing Rate | Signal sign change rate |
| RMS Energy | Signal loudness |
| Tonnetz | Tonal centroid features |

### Fusion Strategy: Weighted Late Fusion
```
fused_score[e] = text_score[e] × w_text + voice_score[e] × w_voice
```
Adjustable weights via the UI slider (default: 50/50 split).

---

## 📊 Datasets

| Dataset | Modality | Emotions | Samples |
|---------|----------|----------|---------|
| [RAVDESS](https://zenodo.org/record/1188976) | Speech + Song | 8 emotions | 7,356 |
| [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) | Speech | 6 emotions | 7,442 |
| [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) | Text | 27 emotions | 58,000 |

---

## 📈 System Architecture

```
                    ┌─────────────────────────────────┐
                    │        EmotionAI System          │
                    └─────────────────────────────────┘
                              │              │
               ┌──────────────┘              └──────────────┐
               ▼                                            ▼
    ┌─────────────────────┐                    ┌─────────────────────┐
    │   TEXT PIPELINE     │                    │   VOICE PIPELINE    │
    │                     │                    │                     │
    │  Raw Text Input     │                    │  Audio Recording    │
    │       ↓             │                    │       ↓             │
    │  Tokenization       │                    │  Feature Extract    │
    │       ↓             │                    │   (Librosa)         │
    │  DistilRoBERTa      │                    │       ↓             │
    │  Fine-tuned         │                    │  MFCC + Spectral    │
    │       ↓             │                    │       ↓             │
    │  Emotion Scores     │                    │  SVM Classifier     │
    │       ↓             │                    │       ↓             │
    │  [h:0.89, s:0.05…]  │                    │  [h:0.72, s:0.12…] │
    └──────────┬──────────┘                    └──────────┬──────────┘
               │                                          │
               └─────────────────┬────────────────────────┘
                                 ▼
                    ┌─────────────────────┐
                    │   LATE FUSION       │
                    │                     │
                    │  Weighted Average   │
                    │  w_text + w_voice   │
                    │       ↓             │
                    │  Final Emotion      │
                    │  Prediction         │
                    └─────────────────────┘
```

---

## 🛠️ Technologies

| Layer | Technology |
|-------|-----------|
| Backend | Python, Flask, Flask-CORS |
| NLP Model | HuggingFace Transformers, DistilRoBERTa |
| Audio ML | Librosa, SciPy, scikit-learn |
| Deep Learning | PyTorch |
| Frontend | HTML5, CSS3, Vanilla JavaScript |
| Audio API | Web Audio API, MediaRecorder API |

---

## 📖 Research References

1. Hartmann, J. (2022). *Emotion English DistilRoBERTa-base*. HuggingFace.
2. Livingstone & Russo (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)*. PLOS ONE.
3. Ekman, P. (1992). *An argument for basic emotions*. Cognition & Emotion.
4. Davis & Mermelstein (1980). *Comparison of Parametric Representations for Monosyllabic Word Recognition*. IEEE TASLP.
5. Yadav & Vishwakarma (2020). *Sentiment Analysis using Deep Learning Architectures*. Artificial Intelligence Review.

---

## 👨‍💻 Author
**Final Year B.Tech/M.Tech Student**  
Department of Computer Science & Engineering  
Subject: Machine Learning / Deep Learning

---

## 📄 License
MIT License — Free to use for academic purposes.
