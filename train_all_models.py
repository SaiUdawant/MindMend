"""
Complete Model Training Script for MindMend
This script trains all emotion classification models for text, voice, and facial analysis
"""

import subprocess
import sys
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def install_requirements():
    """Install training requirements"""
    logger.info("Installing training requirements...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "torch==2.5.1", "transformers==4.33.2", "scikit-learn==1.3.0", "pandas==2.1.1", "numpy==1.24.3", "librosa==0.10.1", "opencv-python==4.8.0.76", "joblib==1.3.2"])
        logger.info("Training requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to install requirements: {e}")
        return False

def train_text_model():
    """Train text emotion classification model"""
    logger.info("Training text emotion classification model...")
    try:
        # Import and run the text model training
        from train_emotion_model import train_model, create_sample_dataset
        create_sample_dataset()
        train_model()
        logger.info("Text emotion model trained successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to train text emotion model: {e}")
        return False

def train_voice_model():
    """Train voice emotion classification model"""
    logger.info("Training voice emotion classification model...")
    try:
        # Import and run the voice model training
        from train_voice_model import train_voice_model, create_voice_dataset_from_files
        create_voice_dataset_from_files("audio_samples/")
        train_voice_model()
        logger.info("Voice emotion model trained successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to train voice emotion model: {e}")
        return False

def train_face_model():
    """Train facial emotion classification model"""
    logger.info("Training facial emotion classification model...")
    try:
        # Import and run the face model training
        from train_face_model import train_face_model, create_face_dataset_from_images
        create_face_dataset_from_images("face_images/")
        train_face_model()
        logger.info("Facial emotion model trained successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to train facial emotion model: {e}")
        return False

def main():
    """Main training function"""
    print("MindMend Complete Model Training")
    print("=" * 40)
    print("This script will train all emotion classification models")
    print()
    
    # Check if requirements need to be installed
    install_req = input("Do you want to install training requirements? (y/n): ").strip().lower()
    if install_req == 'y':
        if not install_requirements():
            logger.error("Failed to install requirements. Exiting.")
            return
    
    print("\nSelect models to train:")
    print("1. Text emotion model")
    print("2. Voice emotion model") 
    print("3. Facial emotion model")
    print("4. All models")
    print()
    
    choice = input("Enter your choice (1/2/3/4): ").strip()
    
    success = True
    
    if choice == "1":
        success = train_text_model()
    elif choice == "2":
        success = train_voice_model()
    elif choice == "3":
        success = train_face_model()
    elif choice == "4":
        success = train_text_model()
        if success:
            success = train_voice_model()
        if success:
            success = train_face_model()
    else:
        print("Invalid choice. Exiting.")
        return
    
    if success:
        print("\n🎉 All selected models trained successfully!")
        print("\nTrained models:")
        print("- Text emotion model: emotion_model/")
        print("- Voice emotion model: voice_emotion_model.pkl")
        print("- Facial emotion model: face_emotion_model.pkl")
    else:
        print("\n❌ Training failed. Check the logs for details.")

if __name__ == "__main__":
    # Add current directory to Python path
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    main()