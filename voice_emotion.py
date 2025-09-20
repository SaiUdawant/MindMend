"""
Voice Emotion Recognition Module for MindMend
Analyzes emotional state from voice recordings using audio feature extraction
"""

import numpy as np
import librosa
import soundfile as sf
import pyaudio
import wave
import threading
import time
from datetime import datetime
from scipy.stats import skew, kurtosis
import logging
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VoiceEmotionAnalyzer:
    """Voice emotion analysis using audio feature extraction"""
    
    def __init__(self):
        """Initialize the voice emotion analyzer"""
        self.sample_rate = 22050
        self.duration = 5  # seconds
        self.chunk_size = 1024
        self.format = pyaudio.paInt16
        self.channels = 1
        self.recording = False
        self.audio_data = []
        
        # Emotion classification thresholds (empirically determined)
        self.emotion_thresholds = {
            'happy': {'mfcc_mean': 0.1, 'pitch_std': 50, 'energy_mean': 0.02},
            'sad': {'mfcc_mean': -0.1, 'pitch_std': 20, 'energy_mean': 0.005},
            'angry': {'mfcc_mean': 0.05, 'pitch_std': 80, 'energy_mean': 0.05},
            'fearful': {'mfcc_mean': -0.05, 'pitch_std': 60, 'energy_mean': 0.01},
            'neutral': {'mfcc_mean': 0, 'pitch_std': 30, 'energy_mean': 0.01}
        }
    
    def record_audio(self, duration=5):
        """Record audio from microphone"""
        try:
            audio = pyaudio.PyAudio()
            
            stream = audio.open(
                format=self.format,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size
            )
            
            logger.info(f"Recording for {duration} seconds...")
            frames = []
            
            for _ in range(0, int(self.sample_rate / self.chunk_size * duration)):
                data = stream.read(self.chunk_size)
                frames.append(data)
            
            stream.stop_stream()
            stream.close()
            audio.terminate()
            
            # Convert to numpy array
            audio_data = b''.join(frames)
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
            
            # Normalize
            audio_array = audio_array.astype(np.float32) / 32768.0
            
            logger.info("Audio recording completed")
            return audio_array
            
        except Exception as e:
            logger.error(f"Recording failed: {e}")
            return None
    
    def save_audio(self, audio_data, filename):
        """Save audio data to file"""
        try:
            sf.write(filename, audio_data, self.sample_rate)
            logger.info(f"Audio saved to {filename}")
            return True
        except Exception as e:
            logger.error(f"Failed to save audio: {e}")
            return False
    
    def load_audio(self, filename):
        """Load audio from file"""
        try:
            audio_data, sr = librosa.load(filename, sr=self.sample_rate)
            return audio_data
        except Exception as e:
            logger.error(f"Failed to load audio: {e}")
            return None
    
    def extract_mfcc_features(self, audio_data):
        """Extract MFCC (Mel-frequency cepstral coefficients) features"""
        try:
            # Extract MFCCs
            mfccs = librosa.feature.mfcc(
                y=audio_data, 
                sr=self.sample_rate, 
                n_mfcc=13,
                hop_length=512,
                n_fft=2048
            )
            
            # Statistical features
            mfcc_features = {
                'mean': np.mean(mfccs, axis=1),
                'std': np.std(mfccs, axis=1),
                'max': np.max(mfccs, axis=1),
                'min': np.min(mfccs, axis=1),
                'skew': skew(mfccs, axis=1),
                'kurtosis': kurtosis(mfccs, axis=1)
            }
            
            return mfcc_features
            
        except Exception as e:
            logger.error(f"MFCC extraction failed: {e}")
            return None
    
    def extract_pitch_features(self, audio_data):
        """Extract pitch-related features"""
        try:
            # Extract fundamental frequency (pitch)
            f0, voiced_flag, voiced_probs = librosa.pyin(
                audio_data,
                fmin=librosa.note_to_hz('C2'),
                fmax=librosa.note_to_hz('C7'),
                sr=self.sample_rate
            )
            
            # Remove NaN values
            f0_clean = f0[~np.isnan(f0)]
            
            if len(f0_clean) == 0:
                return {
                    'pitch_mean': 0,
                    'pitch_std': 0,
                    'pitch_range': 0,
                    'voiced_ratio': 0
                }
            
            pitch_features = {
                'pitch_mean': np.mean(f0_clean),
                'pitch_std': np.std(f0_clean),
                'pitch_range': np.max(f0_clean) - np.min(f0_clean),
                'voiced_ratio': np.sum(voiced_flag) / len(voiced_flag)
            }
            
            return pitch_features
            
        except Exception as e:
            logger.error(f"Pitch extraction failed: {e}")
            return {
                'pitch_mean': 0,
                'pitch_std': 0,
                'pitch_range': 0,
                'voiced_ratio': 0
            }
    
    def extract_energy_features(self, audio_data):
        """Extract energy and spectral features"""
        try:
            # RMS energy
            rms = librosa.feature.rms(y=audio_data, hop_length=512)[0]
            
            # Spectral centroid
            spectral_centroids = librosa.feature.spectral_centroid(
                y=audio_data, sr=self.sample_rate, hop_length=512
            )[0]
            
            # Spectral rolloff
            spectral_rolloff = librosa.feature.spectral_rolloff(
                y=audio_data, sr=self.sample_rate, hop_length=512
            )[0]
            
            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(
                audio_data, hop_length=512
            )[0]
            
            energy_features = {
                'rms_mean': np.mean(rms),
                'rms_std': np.std(rms),
                'spectral_centroid_mean': np.mean(spectral_centroids),
                'spectral_centroid_std': np.std(spectral_centroids),
                'spectral_rolloff_mean': np.mean(spectral_rolloff),
                'spectral_rolloff_std': np.std(spectral_rolloff),
                'zcr_mean': np.mean(zcr),
                'zcr_std': np.std(zcr)
            }
            
            return energy_features
            
        except Exception as e:
            logger.error(f"Energy feature extraction failed: {e}")
            return None
    
    def extract_all_features(self, audio_data):
        """Extract all audio features"""
        features = {}
        
        # MFCC features
        mfcc_features = self.extract_mfcc_features(audio_data)
        if mfcc_features:
            features.update({f'mfcc_{k}': v for k, v in mfcc_features.items()})
        
        # Pitch features
        pitch_features = self.extract_pitch_features(audio_data)
        features.update(pitch_features)
        
        # Energy features
        energy_features = self.extract_energy_features(audio_data)
        if energy_features:
            features.update(energy_features)
        
        return features
    
    def classify_emotion(self, features):
        """Classify emotion based on extracted features"""
        try:
            # Simple rule-based classification
            emotion_scores = {}
            
            # Get key features for classification
            mfcc_mean = np.mean(features.get('mfcc_mean', [0]))
            pitch_std = features.get('pitch_std', 0)
            energy_mean = features.get('rms_mean', 0)
            spectral_centroid = features.get('spectral_centroid_mean', 0)
            
            # Calculate scores for each emotion
            for emotion, thresholds in self.emotion_thresholds.items():
                score = 0
                
                # MFCC-based scoring
                mfcc_diff = abs(mfcc_mean - thresholds.get('mfcc_mean', 0))
                score += max(0, 1 - mfcc_diff * 10)
                
                # Pitch variation scoring
                pitch_diff = abs(pitch_std - thresholds.get('pitch_std', 30))
                score += max(0, 1 - pitch_diff / 100)
                
                # Energy scoring
                energy_diff = abs(energy_mean - thresholds.get('energy_mean', 0.01))
                score += max(0, 1 - energy_diff * 100)
                
                emotion_scores[emotion] = score / 3  # Normalize
            
            # Additional heuristics
            if energy_mean > 0.03 and pitch_std > 60:
                emotion_scores['angry'] += 0.3
            
            if energy_mean < 0.01 and pitch_std < 25:
                emotion_scores['sad'] += 0.3
            
            if spectral_centroid > 2000 and pitch_std > 40:
                emotion_scores['happy'] += 0.2
            
            # Find dominant emotion
            if emotion_scores:
                dominant_emotion = max(emotion_scores.items(), key=lambda x: x[1])
                return {
                    'emotion': dominant_emotion[0],
                    'confidence': min(dominant_emotion[1], 1.0),
                    'all_scores': emotion_scores
                }
            else:
                return {
                    'emotion': 'neutral',
                    'confidence': 0.5,
                    'all_scores': {'neutral': 0.5}
                }
                
        except Exception as e:
            logger.error(f"Emotion classification failed: {e}")
            return {
                'emotion': 'neutral',
                'confidence': 0.0,
                'all_scores': {'neutral': 0.0}
            }
    
    def analyze_voice(self, audio_data=None, audio_file=None, record_duration=5):
        """Complete voice emotion analysis"""
        try:
            # Get audio data
            if audio_file:
                audio_data = self.load_audio(audio_file)
            elif audio_data is None:
                audio_data = self.record_audio(duration=record_duration)
            
            if audio_data is None or len(audio_data) == 0:
                return {
                    'error': 'No audio data available',
                    'emotion': 'neutral',
                    'confidence': 0.0
                }
            
            # Extract features
            features = self.extract_all_features(audio_data)
            
            if not features:
                return {
                    'error': 'Feature extraction failed',
                    'emotion': 'neutral',
                    'confidence': 0.0
                }
            
            # Classify emotion
            classification = self.classify_emotion(features)
            
            # Determine intensity based on feature values
            energy_mean = features.get('rms_mean', 0)
            pitch_std = features.get('pitch_std', 0)
            
            if energy_mean > 0.04 or pitch_std > 80:
                intensity = 'high'
            elif energy_mean > 0.02 or pitch_std > 50:
                intensity = 'moderate'
            else:
                intensity = 'low'
            
            # Compile results
            result = {
                'timestamp': datetime.now().isoformat(),
                'emotion': classification['emotion'],
                'confidence': classification['confidence'],
                'intensity': intensity,
                'features': {
                    'pitch_mean': features.get('pitch_mean', 0),
                    'pitch_std': features.get('pitch_std', 0),
                    'energy_mean': energy_mean,
                    'spectral_centroid': features.get('spectral_centroid_mean', 0)
                },
                'all_emotion_scores': classification['all_scores'],
                'analysis_success': True
            }
            
            logger.info(f"Voice analysis completed: {classification['emotion']} (confidence: {classification['confidence']:.2f})")
            return result
            
        except Exception as e:
            logger.error(f"Voice analysis failed: {e}")
            return {
                'error': str(e),
                'emotion': 'neutral',
                'confidence': 0.0,
                'analysis_success': False
            }

# Audio recording utility functions
def is_microphone_available():
    """Check if microphone is available"""
    try:
        audio = pyaudio.PyAudio()
        # Try to get default input device
        info = audio.get_default_input_device_info()
        audio.terminate()
        return True
    except:
        return False

def list_audio_devices():
    """List available audio devices"""
    try:
        audio = pyaudio.PyAudio()
        device_list = []
        
        for i in range(audio.get_device_count()):
            info = audio.get_device_info_by_index(i)
            if info['maxInputChannels'] > 0:  # Input device
                device_list.append({
                    'index': i,
                    'name': info['name'],
                    'channels': info['maxInputChannels'],
                    'sample_rate': int(info['defaultSampleRate'])
                })
        
        audio.terminate()
        return device_list
    except Exception as e:
        logger.error(f"Failed to list audio devices: {e}")
        return []

# Example usage and testing
if __name__ == "__main__":
    analyzer = VoiceEmotionAnalyzer()
    
    print("Voice Emotion Analysis Testing")
    print("=" * 40)
    
    # Check microphone availability
    if is_microphone_available():
        print("✓ Microphone available")
        
        # List audio devices
        devices = list_audio_devices()
        print(f"Available audio devices: {len(devices)}")
        for device in devices:
            print(f"  - {device['name']} ({device['channels']} channels)")
        
        # Test recording and analysis
        print("\nTesting voice recording and analysis...")
        print("Speak into your microphone for 3 seconds...")
        
        result = analyzer.analyze_voice(record_duration=3)
        
        print(f"\nAnalysis Results:")
        print(f"Emotion: {result.get('emotion', 'N/A')}")
        print(f"Confidence: {result.get('confidence', 0):.2f}")
        print(f"Intensity: {result.get('intensity', 'N/A')}")
        
        if 'features' in result:
            features = result['features']
            print(f"Features:")
            print(f"  Pitch (mean): {features.get('pitch_mean', 0):.1f} Hz")
            print(f"  Pitch (std): {features.get('pitch_std', 0):.1f}")
            print(f"  Energy: {features.get('energy_mean', 0):.4f}")
    else:
        print("✗ No microphone available")
        print("Voice emotion analysis requires a working microphone")