"""
Text Emotion Analysis Module for MindMend
Analyzes emotional tone from user text input using VADER sentiment and transformers
"""

import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TextEmotionAnalyzer:
    """Comprehensive text emotion analysis using multiple approaches"""
    
    def __init__(self):
        """Initialize the text emotion analyzer with multiple models"""
        self.vader_analyzer = SentimentIntensityAnalyzer()
        self.emotion_labels = ['happy', 'sad', 'angry', 'fearful', 'surprised', 'disgusted', 'neutral']
        
        # Initialize emotion classification pipeline
        self.setup_emotion_pipeline()
        
    def setup_emotion_pipeline(self):
        """Setup the emotion classification pipeline"""
        try:
            # Use RoBERTa model fine-tuned for emotion detection
            model_name = "j-hartmann/emotion-english-distilroberta-base"
            logger.info("Loading emotion classification model... This may take a moment on first run.")
            self.emotion_pipeline = pipeline(
                "text-classification",
                model=model_name,
                tokenizer=model_name,
                device=-1  # Use CPU
            )
            logger.info("Emotion pipeline initialized successfully")
        except Exception as e:
            logger.warning(f"Failed to load emotion pipeline: {e}")
            logger.info("Continuing with basic sentiment analysis only.")
            self.emotion_pipeline = None
    
    def analyze_vader_sentiment(self, text):
        """Analyze sentiment using VADER"""
        try:
            scores = self.vader_analyzer.polarity_scores(text)
            return {
                'compound': scores['compound'],
                'positive': scores['pos'],
                'negative': scores['neg'],
                'neutral': scores['neu']
            }
        except Exception as e:
            logger.error(f"VADER analysis failed: {e}")
            return {'compound': 0, 'positive': 0, 'negative': 0, 'neutral': 1}
    
    def analyze_textblob_sentiment(self, text):
        """Analyze sentiment using TextBlob"""
        try:
            blob = TextBlob(text)
            return {
                'polarity': blob.sentiment.polarity,  # -1 to 1
                'subjectivity': blob.sentiment.subjectivity  # 0 to 1
            }
        except Exception as e:
            logger.error(f"TextBlob analysis failed: {e}")
            return {'polarity': 0, 'subjectivity': 0}
    
    def analyze_emotion_classification(self, text):
        """Analyze emotions using transformer model"""
        if not self.emotion_pipeline:
            return None
            
        try:
            # Get predictions from the model
            results = self.emotion_pipeline(text)
            
            # Convert to standardized format
            emotions = {}
            for result in results:
                label = result['label'].lower()
                score = result['score']
                emotions[label] = score
            
            return emotions
        except Exception as e:
            logger.error(f"Emotion classification failed: {e}")
            return None
    
    def classify_mental_state(self, vader_scores, textblob_scores, emotion_scores=None):
        """Classify overall mental state based on multiple indicators"""
        
        # Primary classification based on VADER compound score
        compound = vader_scores['compound']
        polarity = textblob_scores['polarity']
        
        # Base classification
        if compound >= 0.5 or polarity >= 0.3:
            primary_state = 'positive'
        elif compound <= -0.5 or polarity <= -0.3:
            primary_state = 'negative'
        elif -0.1 <= compound <= 0.1 and -0.1 <= polarity <= 0.1:
            primary_state = 'neutral'
        else:
            primary_state = 'mixed'
        
        # Detailed emotion analysis if available
        detailed_emotion = 'neutral'
        confidence = 0.5
        
        if emotion_scores:
            # Find the dominant emotion
            max_emotion = max(emotion_scores.items(), key=lambda x: x[1])
            detailed_emotion = max_emotion[0]
            confidence = max_emotion[1]
        
        # Map emotions to mental health categories
        mental_health_mapping = {
            'joy': 'happy',
            'happiness': 'happy',
            'sadness': 'sad',
            'anger': 'angry',
            'fear': 'anxious',
            'anxiety': 'anxious',
            'surprise': 'surprised',
            'disgust': 'disgusted',
            'neutral': 'neutral'
        }
        
        mapped_emotion = mental_health_mapping.get(detailed_emotion, detailed_emotion)
        
        return {
            'primary_state': primary_state,
            'detailed_emotion': mapped_emotion,
            'confidence': confidence,
            'intensity': abs(compound)
        }
    
    def get_severity_level(self, compound_score, intensity):
        """Determine severity level of emotional state"""
        if intensity >= 0.8:
            return 'very_high'
        elif intensity >= 0.6:
            return 'high'
        elif intensity >= 0.4:
            return 'moderate'
        elif intensity >= 0.2:
            return 'mild'
        else:
            return 'minimal'
    
    def analyze_text(self, text):
        """Complete text emotion analysis"""
        if not text or len(text.strip()) < 3:
            return {
                'error': 'Text too short for analysis',
                'emotion': 'neutral',
                'confidence': 0.0
            }
        
        try:
            # Run all analyses
            vader_scores = self.analyze_vader_sentiment(text)
            textblob_scores = self.analyze_textblob_sentiment(text)
            emotion_scores = self.analyze_emotion_classification(text)
            
            # Classify mental state
            classification = self.classify_mental_state(vader_scores, textblob_scores, emotion_scores)
            
            # Determine severity
            severity = self.get_severity_level(vader_scores['compound'], classification['intensity'])
            
            # Compile results
            result = {
                'timestamp': datetime.now().isoformat(),
                'text': text,
                'emotion': classification['detailed_emotion'],
                'primary_state': classification['primary_state'],
                'confidence': classification['confidence'],
                'intensity': classification['intensity'],
                'severity': severity,
                'scores': {
                    'vader': vader_scores,
                    'textblob': textblob_scores,
                    'emotions': emotion_scores or {}
                },
                'analysis_success': True
            }
            
            logger.info(f"Text analysis completed: {classification['detailed_emotion']} ({severity})")
            return result
            
        except Exception as e:
            logger.error(f"Text analysis failed: {e}")
            return {
                'error': str(e),
                'emotion': 'neutral',
                'confidence': 0.0,
                'analysis_success': False
            }

# Predefined check-in questions for daily mental health assessment
DAILY_CHECKIN_QUESTIONS = [
    "How are you feeling today overall?",
    "What's been on your mind lately?",
    "How would you describe your energy level?",
    "What's bringing you joy or stress today?",
    "How connected do you feel to others right now?",
    "What's one thing you're grateful for today?",
    "How well did you sleep last night?",
    "What's your biggest concern at the moment?",
]

def get_daily_question():
    """Get a random daily check-in question"""
    import random
    return random.choice(DAILY_CHECKIN_QUESTIONS)

# Example usage and testing
if __name__ == "__main__":
    analyzer = TextEmotionAnalyzer()
    
    # Test cases
    test_texts = [
        "I feel amazing today! Everything is going so well and I'm excited about the future.",
        "I'm really struggling with anxiety and can't seem to focus on anything.",
        "Today was just an ordinary day, nothing special happened.",
        "I'm so angry and frustrated with everything right now!",
        "I feel lonely and sad, like nobody understands me.",
        "I'm worried about my future and don't know what to do."
    ]
    
    print("Testing Text Emotion Analysis:")
    print("=" * 50)
    
    for text in test_texts:
        result = analyzer.analyze_text(text)
        print(f"\nText: {text}")
        print(f"Emotion: {result.get('emotion', 'N/A')}")
        print(f"Confidence: {result.get('confidence', 0):.2f}")
        print(f"Severity: {result.get('severity', 'N/A')}")
        print("-" * 30)