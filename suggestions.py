"""
Mental Health Suggestions Engine for MindMend
Provides personalized mental health recommendations based on emotional state
"""

import random
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Any

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MentalHealthSuggestions:
    """Personalized mental health suggestions based on emotional analysis"""
    
    def __init__(self):
        """Initialize the suggestions engine"""
        self.suggestions_database = self._initialize_suggestions_database()
        self.crisis_keywords = [
            'suicide', 'kill myself', 'end it all', 'want to die', 'no point living',
            'harm myself', 'hurt myself', 'can\'t go on', 'hopeless', 'worthless'
        ]
        
        # Crisis helplines (can be customized by region)
        self.crisis_resources = {
            'National Suicide Prevention Lifeline': '988',
            'Crisis Text Line': 'Text HOME to 741741',
            'NAMI Helpline': '1-800-950-NAMI (6264)',
            'SAMHSA National Helpline': '1-800-662-4357'
        }
    
    def _initialize_suggestions_database(self):
        """Initialize the comprehensive suggestions database"""
        return {
            'happy': {
                'breathing_exercises': [
                    {
                        'title': 'Gratitude Breathing',
                        'description': 'Breathe deeply while thinking of three things you\'re grateful for',
                        'duration': '5 minutes',
                        'instructions': 'Inhale for 4 counts, hold for 4, exhale for 6 while focusing on gratitude'
                    },
                    {
                        'title': 'Energizing Breath',
                        'description': 'Boost your positive energy with rhythmic breathing',
                        'duration': '3 minutes',
                        'instructions': 'Quick inhales and exhales to maintain your positive momentum'
                    }
                ],
                'activities': [
                    'Share your positive mood with a friend or family member',
                    'Write in a gratitude journal about what made you happy today',
                    'Take a walk outside to enjoy nature',
                    'Listen to uplifting music or dance',
                    'Engage in a creative activity like drawing or writing',
                    'Plan something fun for the near future'
                ],
                'mindfulness': [
                    'Practice loving-kindness meditation',
                    'Savor the positive moment mindfully',
                    'Take photos of beautiful things around you'
                ],
                'social': [
                    'Call someone you care about',
                    'Volunteer for a cause you believe in',
                    'Compliment a stranger or colleague'
                ]
            },
            
            'sad': {
                'breathing_exercises': [
                    {
                        'title': 'Calming Breath',
                        'description': 'Gentle breathing to soothe emotional pain',
                        'duration': '10 minutes',
                        'instructions': 'Inhale for 4 counts, hold for 7, exhale slowly for 8 counts'
                    },
                    {
                        'title': 'Heart-Centered Breathing',
                        'description': 'Focus on your heart while breathing deeply',
                        'duration': '8 minutes',
                        'instructions': 'Place hand on heart, breathe into that space with self-compassion'
                    }
                ],
                'activities': [
                    'Allow yourself to feel the sadness without judgment',
                    'Write about your feelings in a journal',
                    'Take a warm bath or shower',
                    'Watch a comforting movie or read a favorite book',
                    'Reach out to a trusted friend or family member',
                    'Practice gentle stretching or yoga',
                    'Listen to soothing music'
                ],
                'mindfulness': [
                    'Practice self-compassion meditation',
                    'Try a body scan to release tension',
                    'Use guided imagery for comfort'
                ],
                'social': [
                    'Talk to someone you trust about how you\'re feeling',
                    'Join a support group (online or in-person)',
                    'Consider scheduling time with a therapist'
                ],
                'professional_help': 'If sadness persists for more than two weeks or interferes with daily activities, consider speaking with a mental health professional.'
            },
            
            'angry': {
                'breathing_exercises': [
                    {
                        'title': 'Cooling Breath',
                        'description': 'Breathing technique to reduce anger and heat',
                        'duration': '5 minutes',
                        'instructions': 'Inhale slowly through nose, hold briefly, exhale very slowly through mouth'
                    },
                    {
                        'title': '4-7-8 Calming Breath',
                        'description': 'Structured breathing to regain emotional control',
                        'duration': '6 minutes',
                        'instructions': 'Inhale for 4, hold for 7, exhale for 8. Repeat 4-6 times'
                    }
                ],
                'activities': [
                    'Take a 10-minute walk to cool down',
                    'Do vigorous exercise like running or jumping jacks',
                    'Punch a pillow or scream into it (if safe to do so)',
                    'Write about your anger without censoring',
                    'Listen to music that matches then gradually calms your mood',
                    'Practice progressive muscle relaxation',
                    'Count to 100 slowly'
                ],
                'mindfulness': [
                    'Practice the STOP technique (Stop, Take a breath, Observe, Proceed)',
                    'Do a mindful anger meditation',
                    'Use visualization to imagine anger leaving your body'
                ],
                'social': [
                    'Talk to someone about what\'s making you angry',
                    'Avoid confrontational situations until you\'ve calmed down',
                    'Practice assertive communication techniques'
                ],
                'immediate': 'Remove yourself from the triggering situation if possible. Take deep breaths and wait until the intensity passes before making decisions.'
            },
            
            'anxious': {
                'breathing_exercises': [
                    {
                        'title': 'Box Breathing',
                        'description': 'Structured breathing to reduce anxiety',
                        'duration': '8 minutes',
                        'instructions': 'Inhale for 4, hold for 4, exhale for 4, hold empty for 4'
                    },
                    {
                        'title': 'Belly Breathing',
                        'description': 'Deep diaphragmatic breathing to activate calm',
                        'duration': '10 minutes',
                        'instructions': 'Place one hand on chest, one on belly. Breathe so only the belly hand moves'
                    }
                ],
                'activities': [
                    'Practice the 5-4-3-2-1 grounding technique',
                    'Do gentle stretching or yoga',
                    'Take a warm shower or bath',
                    'Listen to calming music or nature sounds',
                    'Write down your worries and challenge them',
                    'Organize or clean something small',
                    'Do a puzzle or coloring'
                ],
                'mindfulness': [
                    'Practice mindful observation of your environment',
                    'Do a body scan meditation',
                    'Try progressive muscle relaxation',
                    'Use guided anxiety meditations'
                ],
                'social': [
                    'Talk to someone about your anxious thoughts',
                    'Join an anxiety support group',
                    'Practice social anxiety techniques with trusted friends'
                ],
                'grounding': '5-4-3-2-1 technique: Name 5 things you see, 4 you can touch, 3 you hear, 2 you smell, 1 you taste.',
                'professional_help': 'If anxiety is overwhelming or persistent, consider speaking with a mental health professional about anxiety management techniques.'
            },
            
            'fearful': {
                'breathing_exercises': [
                    {
                        'title': 'Safety Breathing',
                        'description': 'Breathing to restore sense of safety',
                        'duration': '7 minutes',
                        'instructions': 'Slow, gentle breaths while repeating "I am safe" mentally'
                    }
                ],
                'activities': [
                    'Move to a safe, comfortable space',
                    'Ground yourself using the 5-4-3-2-1 technique',
                    'Hug a pillow, stuffed animal, or pet',
                    'Call someone who makes you feel safe',
                    'Write about what you\'re afraid of',
                    'Do something that makes you feel accomplished'
                ],
                'mindfulness': [
                    'Practice present-moment awareness',
                    'Use visualization of safe, happy places',
                    'Try loving-kindness meditation for yourself'
                ],
                'social': [
                    'Reach out to supportive friends or family',
                    'Consider professional help if fears are limiting your life'
                ]
            },
            
            'neutral': {
                'activities': [
                    'Check in with yourself about how you\'re really feeling',
                    'Set a small, achievable goal for today',
                    'Do something creative or learn something new',
                    'Take a walk in nature',
                    'Practice gratitude by listing three good things',
                    'Connect with a friend or family member'
                ],
                'mindfulness': [
                    'Practice general mindfulness meditation',
                    'Do a brief body scan',
                    'Try mindful walking or eating'
                ],
                'wellness': [
                    'Maintain your regular self-care routines',
                    'Stay hydrated and eat nutritious foods',
                    'Get adequate sleep tonight'
                ]
            }
        }
    
    def detect_crisis_indicators(self, text_input='', emotion='', intensity='', confidence=0.0):
        """Detect if user might be in crisis"""
        crisis_score = 0
        
        # Check text for crisis keywords
        if text_input:
            text_lower = text_input.lower()
            for keyword in self.crisis_keywords:
                if keyword in text_lower:
                    crisis_score += 3
        
        # Check emotion and intensity
        if emotion in ['sad', 'angry', 'fearful'] and intensity in ['high', 'very_high']:
            crisis_score += 2
        
        # Check confidence and consistency
        if confidence > 0.8 and emotion in ['sad', 'fearful']:
            crisis_score += 1
        
        return crisis_score >= 3
    
    def get_crisis_resources(self):
        """Get crisis intervention resources"""
        return {
            'immediate_action': 'If you are having thoughts of self-harm, please reach out for help immediately.',
            'resources': self.crisis_resources,
            'additional_help': [
                'Go to your nearest emergency room',
                'Call 911 if in immediate danger',
                'Contact a trusted friend, family member, or mental health professional',
                'Use a crisis chat service online'
            ],
            'self_care': [
                'Stay with someone you trust',
                'Remove any means of self-harm from your environment',
                'Focus on getting through the next hour, then the next',
                'Remember that these intense feelings will pass'
            ]
        }
    
    def get_suggestions(self, emotion, intensity='moderate', confidence=0.5, text_input='', user_history=None):
        """Get personalized suggestions based on emotional state"""
        
        # Check for crisis situation
        if self.detect_crisis_indicators(text_input, emotion, intensity, confidence):
            logger.warning("Crisis indicators detected - providing crisis resources")
            return {
                'crisis_detected': True,
                'resources': self.get_crisis_resources(),
                'emotion': emotion,
                'message': 'We\'re concerned about you. Please consider reaching out for professional help.'
            }
        
        # Get base suggestions for the emotion
        emotion_key = emotion.lower()
        if emotion_key not in self.suggestions_database:
            emotion_key = 'neutral'
        
        base_suggestions = self.suggestions_database[emotion_key]
        
        # Customize based on intensity and confidence
        suggestions = {
            'emotion': emotion,
            'intensity': intensity,
            'confidence': confidence,
            'timestamp': datetime.now().isoformat()
        }
        
        # Add breathing exercises
        if 'breathing_exercises' in base_suggestions:
            breathing = random.choice(base_suggestions['breathing_exercises'])
            suggestions['breathing_exercise'] = breathing
        
        # Add activities (select 3-5 based on intensity)
        if 'activities' in base_suggestions:
            num_activities = 5 if intensity in ['high', 'very_high'] else 3
            activities = random.sample(
                base_suggestions['activities'], 
                min(num_activities, len(base_suggestions['activities']))
            )
            suggestions['activities'] = activities
        
        # Add mindfulness practices
        if 'mindfulness' in base_suggestions:
            mindfulness = random.choice(base_suggestions['mindfulness'])
            suggestions['mindfulness_practice'] = mindfulness
        
        # Add social suggestions
        if 'social' in base_suggestions:
            social = random.choice(base_suggestions['social'])
            suggestions['social_connection'] = social
        
        # Add specific guidance based on emotion
        for key in ['immediate', 'grounding', 'professional_help', 'wellness']:
            if key in base_suggestions:
                suggestions[key] = base_suggestions[key]
        
        # Add YouTube/resource links (placeholder - would be real links in production)
        suggestions['resources'] = self._get_resource_links(emotion, intensity)
        
        # Add journaling prompts
        suggestions['journaling_prompt'] = self._get_journaling_prompt(emotion)
        
        # Personalize based on user history if available
        if user_history:
            suggestions = self._personalize_suggestions(suggestions, user_history)
        
        return suggestions
    
    def _get_resource_links(self, emotion, intensity):
        """Get relevant resource links for the emotion"""
        base_resources = {
            'meditation_apps': [
                'Headspace: Guided meditations for every mood',
                'Calm: Sleep stories and anxiety relief',
                'Insight Timer: Free meditation library'
            ],
            'mental_health_info': [
                'NAMI.org: Mental health information and support',
                'MentalHealth.gov: Government mental health resources',
                'Psychology Today: Find therapists and read articles'
            ]
        }
        
        emotion_specific = {
            'sad': {
                'videos': [
                    'YouTube: Depression support and coping strategies',
                    'TED Talks: Overcoming depression and finding hope'
                ],
                'support': [
                    'Depression support groups in your area',
                    'Online depression communities and forums'
                ]
            },
            'anxious': {
                'videos': [
                    'YouTube: Anxiety relief techniques and exercises',
                    'Guided anxiety meditations'
                ],
                'tools': [
                    'Anxiety tracking apps',
                    'Cognitive behavioral therapy worksheets'
                ]
            },
            'angry': {
                'videos': [
                    'YouTube: Anger management techniques',
                    'Conflict resolution strategies'
                ],
                'tools': [
                    'Anger management apps',
                    'Communication skills resources'
                ]
            }
        }
        
        resources = base_resources.copy()
        if emotion in emotion_specific:
            resources.update(emotion_specific[emotion])
        
        return resources
    
    def _get_journaling_prompt(self, emotion):
        """Get emotion-specific journaling prompts"""
        prompts = {
            'happy': [
                'What specifically made you feel happy today?',
                'How can you share this positive feeling with others?',
                'What are you most grateful for right now?'
            ],
            'sad': [
                'What is contributing to your sadness right now?',
                'What would you tell a friend who was feeling this way?',
                'What small step could you take to care for yourself today?'
            ],
            'angry': [
                'What triggered your anger? Was it the situation or something deeper?',
                'What would need to change for you to feel better about this?',
                'How can you express this anger in a healthy way?'
            ],
            'anxious': [
                'What are you worried about? How likely is it to actually happen?',
                'What would you do if your worry came true?',
                'What evidence do you have that contradicts your anxious thoughts?'
            ],
            'fearful': [
                'What specifically are you afraid of?',
                'What would make you feel safer right now?',
                'What strengths have helped you overcome fears before?'
            ],
            'neutral': [
                'How are you really feeling beneath the surface?',
                'What would bring more joy or meaning to your day?',
                'What are you looking forward to?'
            ]
        }
        
        return random.choice(prompts.get(emotion, prompts['neutral']))
    
    def _personalize_suggestions(self, suggestions, user_history):
        """Personalize suggestions based on user history"""
        # This would analyze user preferences, what worked before, etc.
        # For now, just add a personalized message
        
        recent_emotions = [entry.get('emotion') for entry in user_history[-7:] if entry.get('emotion')]
        
        if len(recent_emotions) >= 3:
            common_emotion = max(set(recent_emotions), key=recent_emotions.count)
            if common_emotion == suggestions['emotion']:
                suggestions['personal_note'] = f"I've noticed you've been feeling {common_emotion} frequently. Consider speaking with someone about patterns you're noticing."
        
        return suggestions

# Example usage and testing
if __name__ == "__main__":
    suggestions_engine = MentalHealthSuggestions()
    
    print("Mental Health Suggestions Testing")
    print("=" * 40)
    
    # Test different emotional states
    test_cases = [
        {'emotion': 'happy', 'intensity': 'high', 'confidence': 0.9},
        {'emotion': 'sad', 'intensity': 'moderate', 'confidence': 0.7},
        {'emotion': 'angry', 'intensity': 'high', 'confidence': 0.8},
        {'emotion': 'anxious', 'intensity': 'high', 'confidence': 0.85},
        {'emotion': 'neutral', 'intensity': 'low', 'confidence': 0.6}
    ]
    
    for test_case in test_cases:
        print(f"\nTesting: {test_case['emotion']} ({test_case['intensity']} intensity)")
        print("-" * 30)
        
        suggestions = suggestions_engine.get_suggestions(**test_case)
        
        print(f"Breathing exercise: {suggestions.get('breathing_exercise', {}).get('title', 'N/A')}")
        print(f"Activities: {len(suggestions.get('activities', []))} suggested")
        print(f"Mindfulness: {suggestions.get('mindfulness_practice', 'N/A')}")
        print(f"Journaling prompt: {suggestions.get('journaling_prompt', 'N/A')}")
        
        if suggestions.get('crisis_detected'):
            print("⚠️  CRISIS INDICATORS DETECTED")
    
    # Test crisis detection
    print(f"\n{'='*40}")
    print("Testing crisis detection...")
    crisis_test = suggestions_engine.get_suggestions(
        emotion='sad',
        intensity='very_high',
        confidence=0.9,
        text_input="I don't want to live anymore, there's no point"
    )
    
    if crisis_test.get('crisis_detected'):
        print("✓ Crisis detection working correctly")
    else:
        print("✗ Crisis detection failed")