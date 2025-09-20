"""
MindMend Simple Demo - Text Emotion Analysis
A lightweight version that works without heavy dependencies
"""

import re
import json
from datetime import datetime

class SimpleMoodAnalyzer:
    """Simple text-based mood analyzer using keyword matching"""
    
    def __init__(self):
        # Simple emotion keywords
        self.emotion_keywords = {
            'happy': ['happy', 'joy', 'excited', 'great', 'wonderful', 'amazing', 'fantastic', 'good', 'excellent', 'cheerful', 'delighted'],
            'sad': ['sad', 'depressed', 'down', 'upset', 'miserable', 'unhappy', 'gloomy', 'melancholy', 'blue', 'dejected'],
            'angry': ['angry', 'mad', 'furious', 'irritated', 'annoyed', 'frustrated', 'rage', 'pissed', 'livid', 'outraged'],
            'anxious': ['anxious', 'worried', 'nervous', 'stressed', 'panic', 'fear', 'afraid', 'overwhelmed', 'tense', 'uneasy'],
            'neutral': ['okay', 'fine', 'normal', 'regular', 'usual', 'alright', 'decent']
        }
        
        # Simple suggestions for each emotion
        self.suggestions = {
            'happy': {
                'message': "Great to hear you're feeling positive!",
                'activities': [
                    "Share your joy with someone you care about",
                    "Write down what made you happy today",
                    "Take a moment to appreciate this good feeling"
                ],
                'breathing': "Try gratitude breathing: breathe in for 4 counts while thinking of something you're grateful for"
            },
            'sad': {
                'message': "It's okay to feel sad sometimes. Be gentle with yourself.",
                'activities': [
                    "Talk to a trusted friend or family member",
                    "Do something small that usually brings you comfort",
                    "Remember that this feeling will pass"
                ],
                'breathing': "Try calming breath: inhale for 4, hold for 7, exhale slowly for 8"
            },
            'angry': {
                'message': "Anger is a valid emotion. Let's find healthy ways to process it.",
                'activities': [
                    "Take a 10-minute walk to cool down",
                    "Write about what's making you angry",
                    "Do some physical exercise to release tension"
                ],
                'breathing': "Try cooling breath: inhale slowly through nose, exhale very slowly through mouth"
            },
            'anxious': {
                'message': "Anxiety can be overwhelming. You're not alone in this.",
                'activities': [
                    "Try the 5-4-3-2-1 technique: name 5 things you see, 4 you can touch, 3 you hear, 2 you smell, 1 you taste",
                    "Do some gentle stretching or yoga",
                    "Focus on slow, deep breathing"
                ],
                'breathing': "Try box breathing: inhale for 4, hold for 4, exhale for 4, hold empty for 4"
            },
            'neutral': {
                'message': "You seem to be in a balanced state today.",
                'activities': [
                    "Check in with yourself about how you're really feeling",
                    "Set a small, achievable goal for today",
                    "Practice gratitude by thinking of three good things"
                ],
                'breathing': "Try mindful breathing: simply focus on your natural breath for a few minutes"
            }
        }
    
    def analyze_text(self, text):
        """Analyze emotion from text using keyword matching"""
        if not text or len(text.strip()) < 2:
            return {
                'error': 'Please enter some text to analyze',
                'emotion': 'neutral',
                'confidence': 0.0
            }
        
        text_lower = text.lower()
        emotion_scores = {}
        
        # Count keywords for each emotion
        for emotion, keywords in self.emotion_keywords.items():
            score = 0
            for keyword in keywords:
                # Simple keyword matching with word boundaries
                pattern = r'\b' + re.escape(keyword) + r'\b'
                matches = len(re.findall(pattern, text_lower))
                score += matches
            
            # Add partial matches for longer phrases
            for keyword in keywords:
                if keyword in text_lower:
                    score += 0.5
            
            emotion_scores[emotion] = score
        
        # Find dominant emotion
        if max(emotion_scores.values()) == 0:
            # No keywords found, default to neutral
            detected_emotion = 'neutral'
            confidence = 0.3
        else:
            detected_emotion = max(emotion_scores.items(), key=lambda x: x[1])[0]
            total_score = sum(emotion_scores.values())
            confidence = emotion_scores[detected_emotion] / total_score if total_score > 0 else 0.3
        
        # Cap confidence at reasonable level for simple analysis
        confidence = min(confidence, 0.9)
        
        return {
            'emotion': detected_emotion,
            'confidence': confidence,
            'timestamp': datetime.now().isoformat(),
            'text': text,
            'all_scores': emotion_scores,
            'analysis_success': True
        }
    
    def get_suggestions(self, emotion):
        """Get suggestions for the detected emotion"""
        return self.suggestions.get(emotion, self.suggestions['neutral'])

def main():
    """Simple command-line interface for MindMend demo"""
    print("🧠 MindMend - Simple Demo")
    print("=" * 40)
    print("AI-Powered Mental Health Assistant (Lightweight Version)")
    print("Type 'quit' to exit\n")
    
    analyzer = SimpleMoodAnalyzer()
    session_history = []
    
    while True:
        # Get user input
        print("💬 How are you feeling? (or describe your current mood)")
        user_input = input("> ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            break
        
        if not user_input:
            print("Please enter some text to analyze.\n")
            continue
        
        # Analyze emotion
        result = analyzer.analyze_text(user_input)
        
        if result.get('analysis_success'):
            emotion = result['emotion'].title()
            confidence = result['confidence']
            
            print(f"\n🎯 Analysis Results:")
            print(f"   Detected Emotion: {emotion}")
            print(f"   Confidence: {confidence:.1%}")
            
            # Get suggestions
            suggestions = analyzer.get_suggestions(result['emotion'])
            
            print(f"\n💭 {suggestions['message']}")
            
            print(f"\n🫁 Breathing Exercise:")
            print(f"   {suggestions['breathing']}")
            
            print(f"\n🎯 Suggested Activities:")
            for i, activity in enumerate(suggestions['activities'], 1):
                print(f"   {i}. {activity}")
            
            # Save to session history
            session_history.append(result)
            
            print(f"\n{'='*50}")
            
        else:
            print(f"❌ Analysis failed: {result.get('error')}")
        
        print()  # Add spacing
    
    # Session summary
    if session_history:
        print(f"\n📊 Session Summary:")
        print(f"   Total analyses: {len(session_history)}")
        
        emotions = [entry['emotion'] for entry in session_history]
        most_common = max(set(emotions), key=emotions.count)
        print(f"   Most common emotion: {most_common.title()}")
        
        avg_confidence = sum(entry['confidence'] for entry in session_history) / len(session_history)
        print(f"   Average confidence: {avg_confidence:.1%}")
    
    print("\nThank you for using MindMend! Take care of your mental health. 💙")

if __name__ == "__main__":
    main()