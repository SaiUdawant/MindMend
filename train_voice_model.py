"""
Voice Emotion Classification Model Training Script for MindMend
This script demonstrates how to train a model for voice emotion classification using audio features
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import librosa
import json
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Emotion labels
EMOTION_LABELS = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'disgusted', 'surprised']

def extract_features(audio_file, emotion_label):
    """Extract audio features from a file"""
    try:
        # Load audio file
        y, sr = librosa.load(audio_file, duration=3.0)  # Load first 3 seconds
        
        # Extract features
        features = {}
        
        # MFCCs
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        features['mfcc_mean'] = np.mean(mfccs.T, axis=0)
        features['mfcc_std'] = np.std(mfccs.T, axis=0)
        
        # Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features['spectral_centroid_mean'] = np.mean(spectral_centroids)
        features['spectral_centroid_std'] = np.std(spectral_centroids)
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features['zcr_mean'] = np.mean(zcr)
        features['zcr_std'] = np.std(zcr)
        
        # RMS energy
        rms = librosa.feature.rms(y=y)[0]
        features['rms_mean'] = np.mean(rms)
        features['rms_std'] = np.std(rms)
        
        # Spectral rolloff
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        features['rolloff_mean'] = np.mean(rolloff)
        features['rolloff_std'] = np.std(rolloff)
        
        # Pitch (fundamental frequency)
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch_values = pitches[magnitudes > np.median(magnitudes)]
        if len(pitch_values) > 0:
            features['pitch_mean'] = np.mean(pitch_values)
            features['pitch_std'] = np.std(pitch_values)
        else:
            features['pitch_mean'] = 0
            features['pitch_std'] = 0
        
        # Flatten MFCC features
        mfcc_features = []
        for i in range(13):
            mfcc_features.append(features['mfcc_mean'][i])
            mfcc_features.append(features['mfcc_std'][i])
        
        # Combine all features into a single array
        feature_vector = np.concatenate([
            mfcc_features,
            [features['spectral_centroid_mean'], features['spectral_centroid_std']],
            [features['zcr_mean'], features['zcr_std']],
            [features['rms_mean'], features['rms_std']],
            [features['rolloff_mean'], features['rolloff_std']],
            [features['pitch_mean'], features['pitch_std']]
        ])
        
        return {
            'features': feature_vector,
            'emotion': emotion_label,
            'filename': audio_file
        }
        
    except Exception as e:
        logger.error(f"Error processing {audio_file}: {e}")
        return None

def create_sample_dataset():
    """Create a sample dataset for demonstration"""
    # In a real scenario, you would have actual audio files
    # For demonstration, we'll create synthetic feature data
    
    logger.info("Creating synthetic sample dataset for demonstration...")
    
    # Generate synthetic features for each emotion
    sample_data = []
    np.random.seed(42)  # For reproducible results
    
    for emotion in EMOTION_LABELS:
        # Different feature distributions for different emotions
        emotion_params = {
            'neutral': {'mfcc_base': 0, 'energy': 0.01, 'pitch_var': 20},
            'happy': {'mfcc_base': 0.2, 'energy': 0.03, 'pitch_var': 50},
            'sad': {'mfcc_base': -0.1, 'energy': 0.005, 'pitch_var': 15},
            'angry': {'mfcc_base': 0.1, 'energy': 0.05, 'pitch_var': 80},
            'fearful': {'mfcc_base': -0.05, 'energy': 0.02, 'pitch_var': 60},
            'disgusted': {'mfcc_base': -0.15, 'energy': 0.01, 'pitch_var': 25},
            'surprised': {'mfcc_base': 0.05, 'energy': 0.025, 'pitch_var': 40}
        }
        
        params = emotion_params[emotion]
        
        # Generate 30 samples per emotion
        for i in range(30):
            # Generate synthetic features
            features = []
            
            # MFCC features (13 mean + 13 std = 26 features)
            for j in range(26):
                features.append(np.random.normal(params['mfcc_base'], 0.1))
            
            # Other features
            features.append(np.random.normal(2000, 500))  # spectral_centroid_mean
            features.append(np.random.normal(1000, 200))  # spectral_centroid_std
            features.append(np.random.normal(0.1, 0.05))  # zcr_mean
            features.append(np.random.normal(0.05, 0.02))  # zcr_std
            features.append(np.random.normal(params['energy'], params['energy']*0.3))  # rms_mean
            features.append(np.random.normal(params['energy']*0.5, params['energy']*0.15))  # rms_std
            features.append(np.random.normal(3000, 1000))  # rolloff_mean
            features.append(np.random.normal(1500, 500))  # rolloff_std
            features.append(np.random.normal(200, params['pitch_var']))  # pitch_mean
            features.append(np.random.normal(params['pitch_var']/2, params['pitch_var']/4))  # pitch_std
            
            sample_data.append({
                'features': np.array(features),
                'emotion': emotion
            })
    
    return sample_data

def train_voice_model():
    """Train the voice emotion classification model"""
    logger.info("Starting voice emotion classification model training...")
    
    # Load or create dataset
    if os.path.exists('voice_dataset.json'):
        # Load existing dataset
        with open('voice_dataset.json', 'r') as f:
            raw_data = json.load(f)
        dataset = []
        for item in raw_data:
            dataset.append({
                'features': np.array(item['features']),
                'emotion': item['emotion']
            })
    else:
        # Create sample dataset
        logger.info("Creating sample dataset...")
        dataset = create_sample_dataset()
    
    if not dataset:
        logger.error("No data available for training")
        return None
    
    logger.info(f"Dataset size: {len(dataset)} samples")
    
    # Prepare features and labels
    X = np.array([item['features'] for item in dataset])
    y = np.array([item['emotion'] for item in dataset])
    
    logger.info(f"Feature matrix shape: {X.shape}")
    logger.info(f"Labels shape: {y.shape}")
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest classifier
    logger.info("Training Random Forest classifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_scaled, y_train)
    
    # Evaluate model
    y_pred = clf.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    logger.info(f"Model accuracy: {accuracy:.4f}")
    logger.info("\nClassification Report:")
    logger.info(classification_report(y_test, y_pred))
    
    # Save model and scaler
    import joblib
    joblib.dump(clf, 'voice_emotion_model.pkl')
    joblib.dump(scaler, 'voice_feature_scaler.pkl')
    
    logger.info("Model and scaler saved as 'voice_emotion_model.pkl' and 'voice_feature_scaler.pkl'")
    
    # Test with sample predictions
    logger.info("Testing with sample predictions...")
    sample_features = X_test_scaled[:3]
    predictions = clf.predict_proba(sample_features)
    predicted_labels = clf.predict(sample_features)
    
    for i, (label, probs) in enumerate(zip(predicted_labels, predictions)):
        print(f"\nSample {i+1} - Predicted: {label}")
        print("Probabilities:")
        for j, emotion in enumerate(clf.classes_):
            print(f"  {emotion}: {probs[j]:.4f}")
    
    return clf, scaler

def create_voice_dataset_from_files(audio_directory):
    """Create dataset from audio files in a directory"""
    # This function would process actual audio files
    # For now, we'll just create a placeholder
    logger.info(f"Processing audio files from directory: {audio_directory}")
    
    # In a real implementation, you would:
    # 1. Iterate through audio files in the directory
    # 2. Extract emotion labels from filenames or metadata
    # 3. Extract features from each audio file
    # 4. Save the dataset to a JSON file
    
    logger.info("In a real implementation, this would process actual audio files.")
    logger.info("For now, creating a sample dataset instead.")
    
    dataset = create_sample_dataset()
    
    # Convert to JSON-serializable format
    json_data = []
    for item in dataset:
        json_data.append({
            'features': item['features'].tolist(),  # Convert numpy array to list
            'emotion': item['emotion']
        })
    
    # Save to file
    with open('voice_dataset.json', 'w') as f:
        json.dump(json_data, f, indent=2)
    
    logger.info(f"Created voice dataset with {len(json_data)} samples")

if __name__ == "__main__":
    print("MindMend Voice Emotion Model Training")
    print("=" * 40)
    print("1. Create sample voice dataset")
    print("2. Train voice emotion classification model")
    print("3. Both")
    print()
    
    choice = input("Enter your choice (1/2/3): ").strip()
    
    if choice == "1":
        create_voice_dataset_from_files("audio_samples/")
        print("Sample voice dataset created as 'voice_dataset.json'")
    elif choice == "2":
        model, scaler = train_voice_model()
        if model:
            print("Voice emotion model trained successfully!")
    elif choice == "3":
        create_voice_dataset_from_files("audio_samples/")
        model, scaler = train_voice_model()
        if model:
            print("Voice emotion model trained successfully!")
    else:
        print("Invalid choice. Exiting.")