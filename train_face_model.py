"""
Facial Emotion Classification Model Training Script for MindMend
This script demonstrates how to train a model for facial emotion classification
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import cv2
import os
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Emotion labels
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

def extract_facial_features(image_path, emotion_label):
    """Extract facial features from an image"""
    try:
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            logger.warning(f"Could not load image: {image_path}")
            return None
            
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Load face cascade
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            logger.warning(f"No face detected in image: {image_path}")
            return None
            
        # Use the first detected face
        x, y, w, h = faces[0]
        face_region = gray[y:y+h, x:x+w]
        
        # Resize to standard size
        face_region = cv2.resize(face_region, (48, 48))
        
        # Extract features
        features = {}
        
        # Basic statistical features
        features['mean_intensity'] = np.mean(face_region)
        features['std_intensity'] = np.std(face_region)
        features['min_intensity'] = np.min(face_region)
        features['max_intensity'] = np.max(face_region)
        
        # Histogram features
        hist = cv2.calcHist([face_region], [0], None, [256], [0, 256])
        hist = hist.flatten()
        features['hist_mean'] = np.mean(hist)
        features['hist_std'] = np.std(hist)
        
        # Edge features
        edges = cv2.Canny(face_region, 50, 150)
        features['edge_density'] = np.sum(edges > 0) / (48 * 48)
        features['edge_mean'] = np.mean(edges)
        
        # Geometric features
        features['face_width'] = w
        features['face_height'] = h
        features['face_ratio'] = w / h if h > 0 else 0
        
        # Flatten features to array
        feature_vector = np.array([
            features['mean_intensity'],
            features['std_intensity'],
            features['min_intensity'],
            features['max_intensity'],
            features['hist_mean'],
            features['hist_std'],
            features['edge_density'],
            features['edge_mean'],
            features['face_width'],
            features['face_height'],
            features['face_ratio']
        ])
        
        return {
            'features': feature_vector,
            'emotion': emotion_label,
            'image_path': image_path
        }
        
    except Exception as e:
        logger.error(f"Error processing {image_path}: {e}")
        return None

def create_sample_dataset():
    """Create a sample dataset for demonstration"""
    # In a real scenario, you would have actual image files
    # For demonstration, we'll create synthetic feature data
    
    logger.info("Creating synthetic sample dataset for demonstration...")
    
    # Generate synthetic features for each emotion
    sample_data = []
    np.random.seed(42)  # For reproducible results
    
    for emotion in EMOTION_LABELS:
        # Different feature distributions for different emotions
        emotion_params = {
            'angry': {'intensity_mean': 120, 'edge_density': 0.15},
            'disgust': {'intensity_mean': 110, 'edge_density': 0.12},
            'fear': {'intensity_mean': 100, 'edge_density': 0.18},
            'happy': {'intensity_mean': 140, 'edge_density': 0.10},
            'neutral': {'intensity_mean': 130, 'edge_density': 0.08},
            'sad': {'intensity_mean': 90, 'edge_density': 0.14},
            'surprise': {'intensity_mean': 125, 'edge_density': 0.16}
        }
        
        params = emotion_params[emotion]
        
        # Generate 30 samples per emotion
        for i in range(30):
            # Generate synthetic features
            features = np.array([
                np.random.normal(params['intensity_mean'], 20),  # mean_intensity
                np.random.normal(40, 10),  # std_intensity
                np.random.normal(20, 15),  # min_intensity
                np.random.normal(220, 30),  # max_intensity
                np.random.normal(1000, 300),  # hist_mean
                np.random.normal(500, 150),  # hist_std
                np.random.normal(params['edge_density'], 0.05),  # edge_density
                np.random.normal(30, 15),  # edge_mean
                np.random.normal(100, 30),  # face_width
                np.random.normal(120, 25),  # face_height
                np.random.normal(0.8, 0.2)  # face_ratio
            ])
            
            sample_data.append({
                'features': features,
                'emotion': emotion
            })
    
    return sample_data

def train_face_model():
    """Train the facial emotion classification model"""
    logger.info("Starting facial emotion classification model training...")
    
    # Load or create dataset
    if os.path.exists('face_dataset.json'):
        # Load existing dataset
        with open('face_dataset.json', 'r') as f:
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
    joblib.dump(clf, 'face_emotion_model.pkl')
    joblib.dump(scaler, 'face_feature_scaler.pkl')
    
    logger.info("Model and scaler saved as 'face_emotion_model.pkl' and 'face_feature_scaler.pkl'")
    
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

def create_face_dataset_from_images(image_directory):
    """Create dataset from images in a directory"""
    # This function would process actual image files
    # For now, we'll just create a placeholder
    logger.info(f"Processing images from directory: {image_directory}")
    
    # In a real implementation, you would:
    # 1. Iterate through image files in the directory
    # 2. Extract emotion labels from filenames or metadata
    # 3. Extract features from each image
    # 4. Save the dataset to a JSON file
    
    logger.info("In a real implementation, this would process actual image files.")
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
    with open('face_dataset.json', 'w') as f:
        json.dump(json_data, f, indent=2)
    
    logger.info(f"Created face dataset with {len(json_data)} samples")

if __name__ == "__main__":
    print("MindMend Facial Emotion Model Training")
    print("=" * 40)
    print("1. Create sample face dataset")
    print("2. Train facial emotion classification model")
    print("3. Both")
    print()
    
    choice = input("Enter your choice (1/2/3): ").strip()
    
    if choice == "1":
        create_face_dataset_from_images("face_images/")
        print("Sample face dataset created as 'face_dataset.json'")
    elif choice == "2":
        model, scaler = train_face_model()
        if model:
            print("Facial emotion model trained successfully!")
    elif choice == "3":
        create_face_dataset_from_images("face_images/")
        model, scaler = train_face_model()
        if model:
            print("Facial emotion model trained successfully!")
    else:
        print("Invalid choice. Exiting.")