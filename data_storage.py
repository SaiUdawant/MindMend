"""
Data Storage Module for MindMend
Handles local data storage for mood tracking, user preferences, and analysis history
"""

import json
import sqlite3
import pandas as pd
from datetime import datetime, timedelta
import os
import logging
from typing import Dict, List, Any, Optional
import hashlib
import uuid

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MoodDataManager:
    """Manages local storage of mood and emotional data"""
    
    def __init__(self, data_dir='data', use_database=True):
        """Initialize the data manager"""
        self.data_dir = data_dir
        self.use_database = use_database
        
        # Ensure data directory exists
        os.makedirs(self.data_dir, exist_ok=True)
        
        # File paths
        self.json_file = os.path.join(self.data_dir, 'mood_log.json')
        self.db_file = os.path.join(self.data_dir, 'mindmend.db')
        self.user_prefs_file = os.path.join(self.data_dir, 'user_preferences.json')
        
        # Initialize storage
        if self.use_database:
            self.init_database()
        else:
            self.init_json_storage()
        
        self.load_user_preferences()
    
    def init_database(self):
        """Initialize SQLite database"""
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            
            # Create mood_entries table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS mood_entries (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    date TEXT NOT NULL,
                    time TEXT NOT NULL,
                    analysis_type TEXT NOT NULL,
                    emotion TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    intensity TEXT,
                    severity TEXT,
                    input_text TEXT,
                    features TEXT,
                    suggestions TEXT,
                    user_rating INTEGER,
                    notes TEXT
                )
            ''')
            
            # Create user_sessions table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS user_sessions (
                    id TEXT PRIMARY KEY,
                    start_time TEXT NOT NULL,
                    end_time TEXT,
                    session_type TEXT,
                    total_analyses INTEGER DEFAULT 0,
                    mood_summary TEXT
                )
            ''')
            
            # Create mood_trends table for aggregated data
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS mood_trends (
                    id TEXT PRIMARY KEY,
                    date TEXT NOT NULL,
                    dominant_emotion TEXT,
                    average_confidence REAL,
                    mood_score REAL,
                    entries_count INTEGER,
                    trend_direction TEXT
                )
            ''')
            
            conn.commit()
            conn.close()
            logger.info("Database initialized successfully")
            
        except Exception as e:
            logger.error(f"Database initialization failed: {e}")
            self.use_database = False
            self.init_json_storage()
    
    def init_json_storage(self):
        """Initialize JSON file storage"""
        try:
            if not os.path.exists(self.json_file):
                initial_data = {
                    'mood_entries': [],
                    'user_sessions': [],
                    'metadata': {
                        'created': datetime.now().isoformat(),
                        'version': '1.0',
                        'total_entries': 0
                    }
                }
                with open(self.json_file, 'w') as f:
                    json.dump(initial_data, f, indent=2)
                logger.info("JSON storage initialized")
        except Exception as e:
            logger.error(f"JSON storage initialization failed: {e}")
    
    def load_user_preferences(self):
        """Load user preferences"""
        try:
            if os.path.exists(self.user_prefs_file):
                with open(self.user_prefs_file, 'r') as f:
                    self.user_preferences = json.load(f)
            else:
                self.user_preferences = {
                    'privacy_mode': True,
                    'save_audio': False,
                    'save_images': False,
                    'anonymous_mode': False,
                    'reminder_frequency': 'daily',
                    'preferred_suggestions': ['breathing', 'mindfulness', 'activities'],
                    'crisis_contacts': [],
                    'timezone': 'UTC'
                }
                self.save_user_preferences()
        except Exception as e:
            logger.error(f"Failed to load user preferences: {e}")
            self.user_preferences = {}
    
    def save_user_preferences(self):
        """Save user preferences"""
        try:
            with open(self.user_prefs_file, 'w') as f:
                json.dump(self.user_preferences, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save user preferences: {e}")
    
    def generate_entry_id(self):
        """Generate unique entry ID"""
        return str(uuid.uuid4())
    
    def save_mood_entry(self, analysis_result: Dict[str, Any], analysis_type: str, 
                       user_input: str = '', suggestions: Dict = None) -> str:
        """Save a mood analysis entry"""
        try:
            entry_id = self.generate_entry_id()
            timestamp = datetime.now()
            
            # Prepare entry data
            entry_data = {
                'id': entry_id,
                'timestamp': timestamp.isoformat(),
                'date': timestamp.strftime('%Y-%m-%d'),
                'time': timestamp.strftime('%H:%M:%S'),
                'analysis_type': analysis_type,
                'emotion': analysis_result.get('emotion', 'neutral'),
                'confidence': analysis_result.get('confidence', 0.0),
                'intensity': analysis_result.get('intensity', 'moderate'),
                'severity': analysis_result.get('severity', 'mild'),
                'input_text': user_input if not self.user_preferences.get('anonymous_mode') else '',
                'features': json.dumps(analysis_result.get('features', {})),
                'suggestions': json.dumps(suggestions) if suggestions else '{}',
                'user_rating': None,
                'notes': ''
            }
            
            # Save to database or JSON
            if self.use_database:
                self._save_to_database(entry_data)
            else:
                self._save_to_json(entry_data)
            
            logger.info(f"Mood entry saved: {entry_id}")
            return entry_id
            
        except Exception as e:
            logger.error(f"Failed to save mood entry: {e}")
            return None
    
    def _save_to_database(self, entry_data: Dict):
        """Save entry to SQLite database"""
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO mood_entries 
                (id, timestamp, date, time, analysis_type, emotion, confidence, 
                 intensity, severity, input_text, features, suggestions, user_rating, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                entry_data['id'], entry_data['timestamp'], entry_data['date'],
                entry_data['time'], entry_data['analysis_type'], entry_data['emotion'],
                entry_data['confidence'], entry_data['intensity'], entry_data['severity'],
                entry_data['input_text'], entry_data['features'], entry_data['suggestions'],
                entry_data['user_rating'], entry_data['notes']
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Database save failed: {e}")
            raise
    
    def _save_to_json(self, entry_data: Dict):
        """Save entry to JSON file"""
        try:
            with open(self.json_file, 'r') as f:
                data = json.load(f)
            
            data['mood_entries'].append(entry_data)
            data['metadata']['total_entries'] += 1
            data['metadata']['last_updated'] = datetime.now().isoformat()
            
            with open(self.json_file, 'w') as f:
                json.dump(data, f, indent=2)
                
        except Exception as e:
            logger.error(f"JSON save failed: {e}")
            raise
    
    def get_mood_history(self, days: int = 30, emotion_filter: str = None) -> List[Dict]:
        """Get mood history for specified period"""
        try:
            cutoff_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
            
            if self.use_database:
                return self._get_history_from_database(cutoff_date, emotion_filter)
            else:
                return self._get_history_from_json(cutoff_date, emotion_filter)
                
        except Exception as e:
            logger.error(f"Failed to get mood history: {e}")
            return []
    
    def _get_history_from_database(self, cutoff_date: str, emotion_filter: str = None) -> List[Dict]:
        """Get history from database"""
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            
            query = 'SELECT * FROM mood_entries WHERE date >= ? ORDER BY timestamp DESC'
            params = [cutoff_date]
            
            if emotion_filter:
                query = 'SELECT * FROM mood_entries WHERE date >= ? AND emotion = ? ORDER BY timestamp DESC'
                params.append(emotion_filter)
            
            cursor.execute(query, params)
            rows = cursor.fetchall()
            
            # Convert to list of dictionaries
            columns = [description[0] for description in cursor.description]
            history = [dict(zip(columns, row)) for row in rows]
            
            conn.close()
            return history
            
        except Exception as e:
            logger.error(f"Database history retrieval failed: {e}")
            return []
    
    def _get_history_from_json(self, cutoff_date: str, emotion_filter: str = None) -> List[Dict]:
        """Get history from JSON file"""
        try:
            with open(self.json_file, 'r') as f:
                data = json.load(f)
            
            entries = data.get('mood_entries', [])
            
            # Filter by date
            filtered_entries = [
                entry for entry in entries 
                if entry.get('date', '') >= cutoff_date
            ]
            
            # Filter by emotion if specified
            if emotion_filter:
                filtered_entries = [
                    entry for entry in filtered_entries
                    if entry.get('emotion') == emotion_filter
                ]
            
            # Sort by timestamp (newest first)
            filtered_entries.sort(key=lambda x: x.get('timestamp', ''), reverse=True)
            
            return filtered_entries
            
        except Exception as e:
            logger.error(f"JSON history retrieval failed: {e}")
            return []
    
    def get_mood_statistics(self, days: int = 30) -> Dict[str, Any]:
        """Get mood statistics for the specified period"""
        try:
            history = self.get_mood_history(days)
            
            if not history:
                return {'error': 'No data available'}
            
            # Convert to DataFrame for easier analysis
            df = pd.DataFrame(history)
            
            # Basic statistics
            stats = {
                'total_entries': len(history),
                'date_range': {
                    'start': df['date'].min(),
                    'end': df['date'].max()
                },
                'emotion_distribution': df['emotion'].value_counts().to_dict(),
                'average_confidence': df['confidence'].mean(),
                'analysis_types': df['analysis_type'].value_counts().to_dict(),
                'mood_trends': self._calculate_mood_trends(df),
                'intensity_distribution': df['intensity'].value_counts().to_dict() if 'intensity' in df else {},
                'daily_mood_scores': self._calculate_daily_scores(df)
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to calculate mood statistics: {e}")
            return {'error': str(e)}
    
    def _calculate_mood_trends(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate mood trends from dataframe"""
        try:
            # Map emotions to numeric scores for trend analysis
            emotion_scores = {
                'happy': 5,
                'neutral': 3,
                'surprised': 3,
                'sad': 1,
                'angry': 1,
                'fearful': 1,
                'anxious': 1,
                'disgusted': 2
            }
            
            df['mood_score'] = df['emotion'].map(emotion_scores).fillna(3)
            
            # Group by date and calculate daily averages
            daily_trends = df.groupby('date').agg({
                'mood_score': 'mean',
                'confidence': 'mean',
                'emotion': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'neutral'
            }).reset_index()
            
            # Calculate trend direction
            if len(daily_trends) >= 2:
                recent_score = daily_trends['mood_score'].tail(3).mean()
                older_score = daily_trends['mood_score'].head(3).mean()
                
                if recent_score > older_score + 0.5:
                    trend_direction = 'improving'
                elif recent_score < older_score - 0.5:
                    trend_direction = 'declining'
                else:
                    trend_direction = 'stable'
            else:
                trend_direction = 'insufficient_data'
            
            return {
                'trend_direction': trend_direction,
                'current_average': daily_trends['mood_score'].tail(7).mean() if len(daily_trends) >= 7 else daily_trends['mood_score'].mean(),
                'weekly_change': daily_trends['mood_score'].tail(7).mean() - daily_trends['mood_score'].head(7).mean() if len(daily_trends) >= 14 else 0,
                'daily_trends': daily_trends.to_dict('records')
            }
            
        except Exception as e:
            logger.error(f"Trend calculation failed: {e}")
            return {'trend_direction': 'unknown'}
    
    def _calculate_daily_scores(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate daily mood scores"""
        try:
            emotion_scores = {
                'happy': 5, 'neutral': 3, 'surprised': 3,
                'sad': 1, 'angry': 1, 'fearful': 1, 'anxious': 1, 'disgusted': 2
            }
            
            df['mood_score'] = df['emotion'].map(emotion_scores).fillna(3)
            daily_scores = df.groupby('date')['mood_score'].mean().to_dict()
            
            return daily_scores
            
        except Exception as e:
            logger.error(f"Daily score calculation failed: {e}")
            return {}
    
    def update_entry_rating(self, entry_id: str, rating: int, notes: str = ''):
        """Update user rating and notes for an entry"""
        try:
            if self.use_database:
                conn = sqlite3.connect(self.db_file)
                cursor = conn.cursor()
                cursor.execute(
                    'UPDATE mood_entries SET user_rating = ?, notes = ? WHERE id = ?',
                    (rating, notes, entry_id)
                )
                conn.commit()
                conn.close()
            else:
                with open(self.json_file, 'r') as f:
                    data = json.load(f)
                
                for entry in data['mood_entries']:
                    if entry['id'] == entry_id:
                        entry['user_rating'] = rating
                        entry['notes'] = notes
                        break
                
                with open(self.json_file, 'w') as f:
                    json.dump(data, f, indent=2)
            
            logger.info(f"Entry {entry_id} updated with rating {rating}")
            
        except Exception as e:
            logger.error(f"Failed to update entry rating: {e}")
    
    def export_data(self, format='json', anonymize=True) -> str:
        """Export user data in specified format"""
        try:
            history = self.get_mood_history(days=365)  # Get full year
            
            if anonymize:
                for entry in history:
                    entry.pop('input_text', None)
                    entry['id'] = hashlib.md5(entry['id'].encode()).hexdigest()[:8]
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            if format.lower() == 'json':
                filename = f'mindmend_export_{timestamp}.json'
                filepath = os.path.join(self.data_dir, filename)
                with open(filepath, 'w') as f:
                    json.dump(history, f, indent=2)
            
            elif format.lower() == 'csv':
                filename = f'mindmend_export_{timestamp}.csv'
                filepath = os.path.join(self.data_dir, filename)
                df = pd.DataFrame(history)
                df.to_csv(filepath, index=False)
            
            logger.info(f"Data exported to {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Data export failed: {e}")
            return None
    
    def clear_old_data(self, days_to_keep: int = 90):
        """Clear data older than specified days"""
        try:
            cutoff_date = (datetime.now() - timedelta(days=days_to_keep)).strftime('%Y-%m-%d')
            
            if self.use_database:
                conn = sqlite3.connect(self.db_file)
                cursor = conn.cursor()
                cursor.execute('DELETE FROM mood_entries WHERE date < ?', (cutoff_date,))
                deleted_count = cursor.rowcount
                conn.commit()
                conn.close()
            else:
                with open(self.json_file, 'r') as f:
                    data = json.load(f)
                
                original_count = len(data['mood_entries'])
                data['mood_entries'] = [
                    entry for entry in data['mood_entries']
                    if entry.get('date', '') >= cutoff_date
                ]
                deleted_count = original_count - len(data['mood_entries'])
                
                with open(self.json_file, 'w') as f:
                    json.dump(data, f, indent=2)
            
            logger.info(f"Deleted {deleted_count} old entries")
            return deleted_count
            
        except Exception as e:
            logger.error(f"Failed to clear old data: {e}")
            return 0

# Example usage and testing
if __name__ == "__main__":
    # Initialize data manager
    data_manager = MoodDataManager()
    
    print("Data Storage Testing")
    print("=" * 30)
    
    # Test saving mood entries
    test_analysis = {
        'emotion': 'happy',
        'confidence': 0.85,
        'intensity': 'moderate',
        'severity': 'mild',
        'features': {'pitch_mean': 150, 'energy': 0.02}
    }
    
    entry_id = data_manager.save_mood_entry(
        analysis_result=test_analysis,
        analysis_type='text',
        user_input='I feel great today!',
        suggestions={'breathing_exercise': 'Gratitude breathing'}
    )
    
    print(f"Saved entry: {entry_id}")
    
    # Test retrieving history
    history = data_manager.get_mood_history(days=7)
    print(f"Retrieved {len(history)} entries from last 7 days")
    
    # Test statistics
    stats = data_manager.get_mood_statistics(days=30)
    print(f"Statistics: {stats.get('total_entries', 0)} total entries")
    
    # Test export
    export_path = data_manager.export_data(format='json')
    if export_path:
        print(f"Data exported to: {export_path}")
    
    print("Data storage testing completed!")