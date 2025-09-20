"""
Facial Emotion Recognition Module for MindMend
Analyzes emotional state from facial expressions using OpenCV and DeepFace
"""

import cv2
import numpy as np
from deepface import DeepFace
import logging
from datetime import datetime
import os
import tempfile
from PIL import Image
import base64
import io

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FaceEmotionAnalyzer:
    """Facial emotion analysis using computer vision"""
    
    def __init__(self):
        """Initialize the facial emotion analyzer"""
        self.emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        self.cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(self.cascade_path)
        
        # DeepFace models available: VGG-Face, Facenet, OpenFace, DeepFace, DeepID, ArcFace, Dlib
        self.detection_backend = 'opencv'  # opencv, ssd, dlib, mtcnn, retinaface
        self.emotion_model = 'fer'  # Default emotion recognition model in DeepFace
        
        # Camera settings
        self.camera_index = 0
        self.frame_width = 640
        self.frame_height = 480
        
    def capture_from_camera(self, duration=3):
        """Capture frames from camera for specified duration"""
        try:
            cap = cv2.VideoCapture(self.camera_index)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
            
            if not cap.isOpened():
                logger.error("Cannot open camera")
                return None
            
            logger.info(f"Capturing from camera for {duration} seconds...")
            
            frames = []
            start_time = datetime.now()
            
            while (datetime.now() - start_time).seconds < duration:
                ret, frame = cap.read()
                if ret:
                    frames.append(frame)
                else:
                    logger.warning("Failed to capture frame")
                    break
            
            cap.release()
            
            if frames:
                # Return the last captured frame as the best representation
                logger.info(f"Captured {len(frames)} frames")
                return frames[-1]
            else:
                logger.error("No frames captured")
                return None
                
        except Exception as e:
            logger.error(f"Camera capture failed: {e}")
            return None
    
    def detect_faces(self, frame):
        """Detect faces in the frame"""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            return faces
            
        except Exception as e:
            logger.error(f"Face detection failed: {e}")
            return []
    
    def extract_face_region(self, frame, face_coordinates):
        """Extract face region from frame"""
        try:
            x, y, w, h = face_coordinates
            # Add some padding around the face
            padding = 10
            x_start = max(0, x - padding)
            y_start = max(0, y - padding)
            x_end = min(frame.shape[1], x + w + padding)
            y_end = min(frame.shape[0], y + h + padding)
            
            face_region = frame[y_start:y_end, x_start:x_end]
            return face_region
            
        except Exception as e:
            logger.error(f"Face extraction failed: {e}")
            return None
    
    def analyze_emotion_deepface(self, face_image):
        """Analyze emotion using DeepFace"""
        try:
            # Save face image temporarily
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_file:
                cv2.imwrite(tmp_file.name, face_image)
                temp_path = tmp_file.name
            
            try:
                # Analyze emotion using DeepFace
                result = DeepFace.analyze(
                    img_path=temp_path,
                    actions=['emotion'],
                    detector_backend=self.detection_backend,
                    enforce_detection=False
                )
                
                # DeepFace returns a list if multiple faces, or dict if single face
                if isinstance(result, list):
                    result = result[0]
                
                emotions = result['emotion']
                dominant_emotion = result['dominant_emotion']
                
                # Calculate confidence as the score of dominant emotion
                confidence = emotions[dominant_emotion] / 100.0
                
                return {
                    'emotion': dominant_emotion.lower(),
                    'confidence': confidence,
                    'all_emotions': {k.lower(): v/100.0 for k, v in emotions.items()}
                }
                
            finally:
                # Clean up temporary file
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
                    
        except Exception as e:
            logger.error(f"DeepFace emotion analysis failed: {e}")
            return None
    
    def analyze_facial_features(self, face_image):
        """Analyze additional facial features"""
        try:
            # Convert to grayscale for analysis
            if len(face_image.shape) == 3:
                gray_face = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            else:
                gray_face = face_image
            
            # Calculate basic statistics
            brightness = np.mean(gray_face)
            contrast = np.std(gray_face)
            
            # Edge detection to analyze facial structure
            edges = cv2.Canny(gray_face, 50, 150)
            edge_density = np.sum(edges > 0) / edges.size
            
            features = {
                'brightness': brightness,
                'contrast': contrast,
                'edge_density': edge_density,
                'face_size': face_image.shape[:2]
            }
            
            return features
            
        except Exception as e:
            logger.error(f"Facial feature analysis failed: {e}")
            return {}
    
    def process_frame(self, frame):
        """Process a single frame for emotion analysis"""
        try:
            # Detect faces
            faces = self.detect_faces(frame)
            
            if len(faces) == 0:
                return {
                    'error': 'No face detected in the image',
                    'faces_detected': 0
                }
            
            results = []
            
            # Process each detected face
            for i, face_coords in enumerate(faces):
                # Extract face region
                face_region = self.extract_face_region(frame, face_coords)
                
                if face_region is None or face_region.size == 0:
                    continue
                
                # Analyze emotion
                emotion_result = self.analyze_emotion_deepface(face_region)
                
                if emotion_result:
                    # Analyze additional features
                    features = self.analyze_facial_features(face_region)
                    
                    result = {
                        'face_id': i,
                        'coordinates': face_coords.tolist(),
                        'emotion': emotion_result['emotion'],
                        'confidence': emotion_result['confidence'],
                        'all_emotions': emotion_result['all_emotions'],
                        'features': features
                    }
                    
                    results.append(result)
            
            return {
                'faces_detected': len(faces),
                'results': results,
                'analysis_success': len(results) > 0
            }
            
        except Exception as e:
            logger.error(f"Frame processing failed: {e}")
            return {
                'error': str(e),
                'faces_detected': 0,
                'analysis_success': False
            }
    
    def determine_overall_emotion(self, face_results):
        """Determine overall emotion from multiple face detections"""
        if not face_results or len(face_results) == 0:
            return {
                'emotion': 'neutral',
                'confidence': 0.0,
                'intensity': 'low'
            }
        
        # If multiple faces, use the one with highest confidence
        best_result = max(face_results, key=lambda x: x.get('confidence', 0))
        
        emotion = best_result['emotion']
        confidence = best_result['confidence']
        
        # Determine intensity based on confidence and emotion type
        if confidence > 0.8:
            intensity = 'high'
        elif confidence > 0.6:
            intensity = 'moderate'
        else:
            intensity = 'low'
        
        # Adjust for certain emotions
        if emotion in ['angry', 'fear', 'sad'] and confidence > 0.5:
            intensity = 'high'  # These emotions are more significant
        
        return {
            'emotion': emotion,
            'confidence': confidence,
            'intensity': intensity,
            'all_emotions': best_result.get('all_emotions', {})
        }
    
    def analyze_face(self, image_path=None, camera_duration=3, frame=None):
        """Complete facial emotion analysis"""
        try:
            # Get image frame
            if frame is not None:
                image_frame = frame
            elif image_path:
                image_frame = cv2.imread(image_path)
                if image_frame is None:
                    return {
                        'error': 'Could not load image file',
                        'emotion': 'neutral',
                        'confidence': 0.0
                    }
            else:
                image_frame = self.capture_from_camera(duration=camera_duration)
                if image_frame is None:
                    return {
                        'error': 'Could not capture from camera',
                        'emotion': 'neutral',
                        'confidence': 0.0
                    }
            
            # Process the frame
            processing_result = self.process_frame(image_frame)
            
            if not processing_result.get('analysis_success', False):
                return {
                    'error': processing_result.get('error', 'Analysis failed'),
                    'emotion': 'neutral',
                    'confidence': 0.0,
                    'faces_detected': processing_result.get('faces_detected', 0)
                }
            
            # Determine overall emotion
            overall_emotion = self.determine_overall_emotion(processing_result['results'])
            
            # Compile final results
            result = {
                'timestamp': datetime.now().isoformat(),
                'emotion': overall_emotion['emotion'],
                'confidence': overall_emotion['confidence'],
                'intensity': overall_emotion['intensity'],
                'faces_detected': processing_result['faces_detected'],
                'all_emotions': overall_emotion.get('all_emotions', {}),
                'face_details': processing_result['results'],
                'analysis_success': True
            }
            
            logger.info(f"Face analysis completed: {overall_emotion['emotion']} (confidence: {overall_emotion['confidence']:.2f})")
            return result
            
        except Exception as e:
            logger.error(f"Face analysis failed: {e}")
            return {
                'error': str(e),
                'emotion': 'neutral',
                'confidence': 0.0,
                'analysis_success': False
            }
    
    def save_analysis_image(self, frame, faces, emotions, output_path):
        """Save analyzed image with face boxes and emotion labels"""
        try:
            result_frame = frame.copy()
            
            for i, (face_coords, emotion_data) in enumerate(zip(faces, emotions)):
                x, y, w, h = face_coords
                emotion = emotion_data.get('emotion', 'unknown')
                confidence = emotion_data.get('confidence', 0.0)
                
                # Draw rectangle around face
                cv2.rectangle(result_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                # Add emotion label
                label = f"{emotion} ({confidence:.2f})"
                cv2.putText(result_frame, label, (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imwrite(output_path, result_frame)
            logger.info(f"Analysis image saved to {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save analysis image: {e}")
            return False

# Utility functions
def is_camera_available(camera_index=0):
    """Check if camera is available"""
    try:
        cap = cv2.VideoCapture(camera_index)
        if cap.isOpened():
            ret, _ = cap.read()
            cap.release()
            return ret
        return False
    except:
        return False

def list_available_cameras():
    """List available cameras"""
    available_cameras = []
    for i in range(5):  # Check first 5 camera indices
        if is_camera_available(i):
            available_cameras.append(i)
    return available_cameras

# Example usage and testing
if __name__ == "__main__":
    analyzer = FaceEmotionAnalyzer()
    
    print("Facial Emotion Analysis Testing")
    print("=" * 40)
    
    # Check camera availability
    available_cameras = list_available_cameras()
    if available_cameras:
        print(f"✓ Cameras available: {available_cameras}")
        
        # Test facial emotion analysis
        print("\nTesting facial emotion analysis...")
        print("Look at your camera for 3 seconds...")
        
        result = analyzer.analyze_face(camera_duration=3)
        
        print(f"\nAnalysis Results:")
        print(f"Faces detected: {result.get('faces_detected', 0)}")
        print(f"Emotion: {result.get('emotion', 'N/A')}")
        print(f"Confidence: {result.get('confidence', 0):.2f}")
        print(f"Intensity: {result.get('intensity', 'N/A')}")
        
        if 'all_emotions' in result:
            print(f"All emotions detected:")
            for emotion, score in result['all_emotions'].items():
                print(f"  {emotion}: {score:.2f}")
    else:
        print("✗ No camera available")
        print("Facial emotion analysis requires a working camera")