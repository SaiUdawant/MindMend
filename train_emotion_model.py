"""
Emotion Classification Model Training Script for MindMend
This script demonstrates how to fine-tune a transformer model for better emotion classification
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    TrainingArguments, 
    Trainer,
    pipeline
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import logging
import json
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Emotion labels
EMOTION_LABELS = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']
LABEL_TO_ID = {label: i for i, label in enumerate(EMOTION_LABELS)}
ID_TO_LABEL = {i: label for i, label in enumerate(EMOTION_LABELS)}

class EmotionDataset(Dataset):
    """Custom dataset for emotion classification"""
    
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def compute_metrics(pred):
    """Compute metrics for evaluation"""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def load_dataset(file_path):
    """Load dataset from JSON file or create sample data"""
    if os.path.exists(file_path):
        # Load from file
        with open(file_path, 'r') as f:
            data = json.load(f)
        texts = [item['text'] for item in data]
        labels = [LABEL_TO_ID[item['emotion']] for item in data]
        return texts, labels
    else:
        # Create sample dataset for demonstration
        logger.info("Creating sample dataset for demonstration...")
        sample_data = [
            ("I am so happy today!", LABEL_TO_ID['joy']),
            ("This is terrible, I hate it", LABEL_TO_ID['anger']),
            ("I feel so sad and lonely", LABEL_TO_ID['sadness']),
            ("That movie was amazing!", LABEL_TO_ID['joy']),
            ("I'm really angry right now", LABEL_TO_ID['anger']),
            ("I'm scared of the dark", LABEL_TO_ID['fear']),
            ("This food tastes awful", LABEL_TO_ID['disgust']),
            ("I'm surprised by the news", LABEL_TO_ID['surprise']),
            ("It's just an ordinary day", LABEL_TO_ID['neutral']),
            ("I feel sick to my stomach", LABEL_TO_ID['disgust']),
            ("I'm so excited about the trip", LABEL_TO_ID['joy']),
            ("This is making me anxious", LABEL_TO_ID['fear']),
            ("I'm disappointed with the results", LABEL_TO_ID['sadness']),
            ("That was a shocking revelation", LABEL_TO_ID['surprise']),
            ("I don't care either way", LABEL_TO_ID['neutral']),
            ("I'm furious about this situation", LABEL_TO_ID['anger']),
            ("I'm feeling great today", LABEL_TO_ID['joy']),
            ("This makes me feel uneasy", LABEL_TO_ID['fear']),
            ("I'm really upset about this", LABEL_TO_ID['sadness']),
            ("That's absolutely disgusting", LABEL_TO_ID['disgust']),
        ]
        
        # Expand the dataset for better training
        expanded_data = []
        for _ in range(50):  # Repeat to create a larger dataset
            expanded_data.extend(sample_data)
        
        texts = [item[0] for item in expanded_data]
        labels = [item[1] for item in expanded_data]
        return texts, labels

def train_model():
    """Train the emotion classification model"""
    logger.info("Starting emotion classification model training...")
    
    # Load dataset
    texts, labels = load_dataset('emotion_dataset.json')
    logger.info(f"Loaded {len(texts)} samples")
    
    # Split dataset
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Initialize tokenizer and model
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(EMOTION_LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID
    )
    
    # Create datasets
    train_dataset = EmotionDataset(train_texts, train_labels, tokenizer)
    val_dataset = EmotionDataset(val_texts, val_labels, tokenizer)
    
    # Training arguments - fixed for newer transformers version
    training_args = TrainingArguments(
        output_dir='./emotion_model',
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        eval_strategy="epoch",  # Changed from evaluation_strategy
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )
    
    # Train the model
    logger.info("Starting training...")
    trainer.train()
    
    # Save the model
    trainer.save_model('./emotion_model')
    tokenizer.save_pretrained('./emotion_model')
    
    # Evaluate the model
    logger.info("Evaluating model...")
    eval_results = trainer.evaluate()
    logger.info(f"Evaluation results: {eval_results}")
    
    # Test the model with sample predictions
    logger.info("Testing model with sample predictions...")
    test_texts = [
        "I am so happy and excited!",
        "This makes me really angry",
        "I feel sad and depressed today"
    ]
    
    # Load the trained model for inference
    trained_model = AutoModelForSequenceClassification.from_pretrained('./emotion_model')
    trained_tokenizer = AutoTokenizer.from_pretrained('./emotion_model')
    
    # Create pipeline for easy inference
    emotion_pipeline = pipeline(
        "text-classification",
        model=trained_model,
        tokenizer=trained_tokenizer,
        return_all_scores=True
    )
    
    for text in test_texts:
        results = emotion_pipeline(text)
        print(f"\nText: {text}")
        for result in results:
            print(f"  {result['label']}: {result['score']:.4f}")
    
    logger.info("Training completed successfully!")
    return trainer

def create_sample_dataset():
    """Create a sample emotion dataset for training"""
    # Extended sample dataset with more examples
    sample_data = [
        # Joy examples
        ("I am so happy today!", "joy"),
        ("This is amazing!", "joy"),
        ("I love this feeling", "joy"),
        ("What a wonderful day!", "joy"),
        ("I'm thrilled about this", "joy"),
        ("This makes me so cheerful", "joy"),
        ("I'm over the moon!", "joy"),
        ("I feel elated", "joy"),
        ("This is fantastic news", "joy"),
        ("I'm on cloud nine", "joy"),
        
        # Anger examples
        ("I am so angry right now", "anger"),
        ("This is absolutely infuriating", "anger"),
        ("I hate this situation", "anger"),
        ("This makes me furious", "anger"),
        ("I'm livid about this", "anger"),
        ("This is so frustrating", "anger"),
        ("I'm really pissed off", "anger"),
        ("This is making me irate", "anger"),
        ("I can't stand this anymore", "anger"),
        ("This is outrageous", "anger"),
        
        # Sadness examples
        ("I feel so sad and lonely", "sadness"),
        ("I'm really depressed today", "sadness"),
        ("This is heartbreaking", "sadness"),
        ("I feel down in the dumps", "sadness"),
        ("I'm feeling blue", "sadness"),
        ("This is so disappointing", "sadness"),
        ("I'm heartbroken", "sadness"),
        ("I feel melancholy", "sadness"),
        ("I'm grieving", "sadness"),
        ("This makes me feel hopeless", "sadness"),
        
        # Fear examples
        ("I'm so scared right now", "fear"),
        ("This is terrifying", "fear"),
        ("I'm afraid of what might happen", "fear"),
        ("This makes me anxious", "fear"),
        ("I'm worried sick", "fear"),
        ("This is frightening", "fear"),
        ("I feel panicked", "fear"),
        ("I'm nervous about the outcome", "fear"),
        ("This is unnerving", "fear"),
        ("I'm apprehensive", "fear"),
        
        # Disgust examples
        ("This is absolutely disgusting", "disgust"),
        ("I feel nauseated by this", "disgust"),
        ("This is revolting", "disgust"),
        ("I'm repulsed", "disgust"),
        ("This is sickening", "disgust"),
        ("I feel grossed out", "disgust"),
        ("This is repellent", "disgust"),
        ("I'm turned off by this", "disgust"),
        ("This is abhorrent", "disgust"),
        ("I feel queasy", "disgust"),
        
        # Surprise examples
        ("I'm shocked by this news", "surprise"),
        ("This is unexpected", "surprise"),
        ("I'm amazed by this", "surprise"),
        ("This is astonishing", "surprise"),
        ("I'm stunned", "surprise"),
        ("This took me by surprise", "surprise"),
        ("I'm flabbergasted", "surprise"),
        ("This is mind-blowing", "surprise"),
        ("I'm caught off guard", "surprise"),
        ("This is incredible", "surprise"),
        
        # Neutral examples
        ("It's just an ordinary day", "neutral"),
        ("I don't have strong feelings about this", "neutral"),
        ("This is neither good nor bad", "neutral"),
        ("I'm indifferent", "neutral"),
        ("This is routine", "neutral"),
        ("I feel balanced", "neutral"),
        ("This is standard", "neutral"),
        ("I'm calm", "neutral"),
        ("This is normal", "neutral"),
        ("I'm composed", "neutral"),
    ]
    
    # Convert to JSON format
    json_data = []
    for text, emotion in sample_data:
        json_data.append({
            "text": text,
            "emotion": emotion
        })
    
    # Save to file
    with open('emotion_dataset.json', 'w') as f:
        json.dump(json_data, f, indent=2)
    
    logger.info(f"Created sample dataset with {len(json_data)} samples")

if __name__ == "__main__":
    print("MindMend Emotion Model Training")
    print("=" * 40)
    print("1. Create sample dataset")
    print("2. Train emotion classification model")
    print("3. Both")
    print()
    
    choice = input("Enter your choice (1/2/3): ").strip()
    
    if choice == "1":
        create_sample_dataset()
        print("Sample dataset created as 'emotion_dataset.json'")
    elif choice == "2":
        train_model()
    elif choice == "3":
        create_sample_dataset()
        train_model()
    else:
        print("Invalid choice. Exiting.")