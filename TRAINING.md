# 🧠 MindMend Model Training Guide

This guide explains how to train custom emotion classification models for the MindMend mental health assistant.

## 📋 Overview

MindMend uses three types of emotion analysis:
1. **Text Emotion Analysis** - Analyzes emotions from written text
2. **Voice Emotion Analysis** - Detects emotions from voice recordings
3. **Facial Emotion Analysis** - Recognizes emotions from facial expressions

Each analysis type has its own training script to customize the models.

## 🛠️ Installation

Before training models, install the required dependencies:

```bash
pip install -r requirements-train.txt
```

## 🎯 Training Scripts

### 1. Text Emotion Model (`train_emotion_model.py`)

Trains a transformer-based model for text emotion classification using DistilBERT.

**Features:**
- Fine-tunes a pre-trained DistilBERT model
- Supports 7 emotion classes: anger, disgust, fear, joy, neutral, sadness, surprise
- Includes evaluation metrics and sample predictions

**Usage:**
```bash
python train_emotion_model.py
```

**Output:**
- Trained model saved in `./emotion_model/` directory
- Tokenizer saved in `./emotion_model/` directory

### 2. Voice Emotion Model (`train_voice_model.py`)

Trains a Random Forest classifier for voice emotion classification using audio features.

**Features:**
- Extracts MFCC, spectral, and energy features from audio
- Trains a Random Forest classifier
- Includes feature scaling for better performance

**Usage:**
```bash
python train_voice_model.py
```

**Output:**
- Trained model saved as `voice_emotion_model.pkl`
- Feature scaler saved as `voice_feature_scaler.pkl`

### 3. Facial Emotion Model (`train_face_model.py`)

Trains a Random Forest classifier for facial emotion classification using image features.

**Features:**
- Extracts facial features using OpenCV
- Trains a Random Forest classifier
- Supports face detection and feature extraction

**Usage:**
```bash
python train_face_model.py
```

**Output:**
- Trained model saved as `face_emotion_model.pkl`
- Feature scaler saved as `face_feature_scaler.pkl`

### 4. Complete Training (`train_all_models.py`)

Trains all three models sequentially.

**Usage:**
```bash
python train_all_models.py
```

## 📊 Dataset Format

### Text Dataset
Create a JSON file with the following format:
```json
[
  {
    "text": "I am feeling happy today",
    "emotion": "joy"
  },
  {
    "text": "This makes me sad",
    "emotion": "sadness"
  }
]
```

### Voice Dataset
For voice training, prepare audio files organized by emotion:
```
audio_samples/
├── anger/
│   ├── sample1.wav
│   └── sample2.wav
├── happy/
│   ├── sample1.wav
│   └── sample2.wav
└── neutral/
    ├── sample1.wav
    └── sample2.wav
```

### Facial Dataset
For facial training, prepare images organized by emotion:
```
face_images/
├── angry/
│   ├── face1.jpg
│   └── face2.jpg
├── happy/
│   ├── face1.jpg
│   └── face2.jpg
└── neutral/
    ├── face1.jpg
    └── face2.jpg
```

## 🚀 Integration with MindMend

After training, you can integrate the custom models into MindMend by:

1. **Text Model**: Replace the existing transformer model in `text_emotion.py`
2. **Voice Model**: Update the classification logic in `voice_emotion.py`
3. **Facial Model**: Enhance the emotion classification in `face_emotion.py`

## 🧪 Testing Custom Models

To test your trained models:

```python
# Example for text model
from transformers import pipeline
model_path = "./emotion_model"
emotion_pipeline = pipeline("text-classification", model=model_path, tokenizer=model_path)
result = emotion_pipeline("I am feeling great today!")
print(result)
```

## 📈 Model Evaluation

Each training script includes:
- Accuracy metrics
- Precision, recall, and F1-score
- Classification reports
- Sample predictions for validation

## ⚠️ Important Notes

1. **Data Quality**: Model performance heavily depends on the quality and diversity of training data
2. **Computational Resources**: Training transformer models requires significant computational resources
3. **Time Requirements**: Training can take from minutes to hours depending on dataset size
4. **Hardware Requirements**: GPU recommended for transformer model training

## 🤝 Contributing

To improve the models:
1. Collect more diverse training data
2. Experiment with different architectures
3. Fine-tune hyperparameters
4. Add data augmentation techniques

## 📚 References

- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [Librosa Documentation](https://librosa.org/doc/latest/index.html)
- [OpenCV Documentation](https://docs.opencv.org/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)