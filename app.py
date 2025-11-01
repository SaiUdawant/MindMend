"""
MindMend - AI-Based Mental Health Assistant (Part 1)
Streamlit GUI Application with multi-modal emotion analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import time
import json

# Import our custom modules
try:
    from text_emotion import TextEmotionAnalyzer
    TEXT_EMOTION_AVAILABLE = True
except ImportError as e:
    st.error(f"Text emotion module error: {e}")
    TEXT_EMOTION_AVAILABLE = False
    TextEmotionAnalyzer = None

try:
    from voice_emotion import VoiceEmotionAnalyzer, is_microphone_available
    VOICE_EMOTION_AVAILABLE = True
except ImportError as e:
    st.warning(f"Voice emotion module not available: {e}")
    VOICE_EMOTION_AVAILABLE = False
    VoiceEmotionAnalyzer = None
    is_microphone_available = lambda: False

try:
    from face_emotion import FaceEmotionAnalyzer, is_camera_available
    FACE_EMOTION_AVAILABLE = True
except ImportError as e:
    st.warning(f"Face emotion module not available: {e}")
    FACE_EMOTION_AVAILABLE = False
    FaceEmotionAnalyzer = None
    is_camera_available = lambda: False

try:
    from suggestions import MentalHealthSuggestions
    SUGGESTIONS_AVAILABLE = True
except ImportError as e:
    st.warning(f"Suggestions module not available: {e}")
    SUGGESTIONS_AVAILABLE = False
    MentalHealthSuggestions = None

try:
    from data_storage import MoodDataManager
    DATA_STORAGE_AVAILABLE = True
except ImportError as e:
    st.warning(f"Data storage module not available: {e}")
    DATA_STORAGE_AVAILABLE = False
    MoodDataManager = None

# Configure Streamlit page
st.set_page_config(
    page_title="MindMend - AI Mental Health Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    color: #2E4057;
    text-align: center;
    margin-bottom: 2rem;
    font-weight: bold;
}
.emotion-result {
    background-color: #f8f9fa;
    padding: 1.5rem;
    border-radius: 12px;
    margin: 1rem 0;
    border-left: 5px solid #28a745;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
}
.emotion-result h2 {
    color: #1a1a1a !important;
    font-weight: bold;
    margin-bottom: 1rem;
}
.emotion-result h3 {
    color: #2c3e50 !important;
    margin-bottom: 1rem;
}
.emotion-result p {
    color: #495057 !important;
    font-size: 1.1rem;
    margin: 0.5rem 0;
}
.emotion-result strong {
    color: #212529 !important;
}
.suggestion-box {
    background-color: #e3f2fd;
    padding: 1.2rem;
    border-radius: 10px;
    margin: 0.8rem 0;
    border-left: 4px solid #2196f3;
}
.suggestion-box h4 {
    color: #1565c0 !important;
    margin-bottom: 0.8rem;
}
.suggestion-box p {
    color: #37474f !important;
}
.crisis-warning {
    background-color: #ffebee;
    padding: 1.5rem;
    border-radius: 10px;
    border-left: 5px solid #f44336;
    color: #c62828 !important;
}
.crisis-warning h3 {
    color: #c62828 !important;
}
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'analyzers_initialized' not in st.session_state:
    st.session_state.analyzers_initialized = False

@st.cache_resource
def initialize_analyzers():
    """Initialize all analyzers (cached for performance)"""
    try:
        text_analyzer = TextEmotionAnalyzer() if TEXT_EMOTION_AVAILABLE else None
        voice_analyzer = VoiceEmotionAnalyzer() if VOICE_EMOTION_AVAILABLE else None
        face_analyzer = FaceEmotionAnalyzer() if FACE_EMOTION_AVAILABLE else None
        suggestions_engine = MentalHealthSuggestions() if SUGGESTIONS_AVAILABLE else None
        data_manager = MoodDataManager() if DATA_STORAGE_AVAILABLE else None
        
        return text_analyzer, voice_analyzer, face_analyzer, suggestions_engine, data_manager
    except Exception as e:
        st.error(f"Failed to initialize analyzers: {e}")
        return None, None, None, None, None

def main():
    """Main application function"""
    
    # Header
    st.markdown('<h1 class="main-header">🧠 MindMend</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">AI-Powered Mental Health Assistant</p>', unsafe_allow_html=True)
    
    # Initialize analyzers
    if not st.session_state.analyzers_initialized:
        with st.spinner("Initializing AI models... This may take a moment."):
            analyzers = initialize_analyzers()
            
            # Store analyzers (even if some are None)
            (st.session_state.text_analyzer, 
             st.session_state.voice_analyzer,
             st.session_state.face_analyzer,
             st.session_state.suggestions_engine,
             st.session_state.data_manager) = analyzers
            
            st.session_state.analyzers_initialized = True
            
            # Show status
            available_modules = []
            if st.session_state.text_analyzer:
                available_modules.append("💬 Text Analysis")
            if st.session_state.voice_analyzer:
                available_modules.append("🎤 Voice Analysis")
            if st.session_state.face_analyzer:
                available_modules.append("📸 Face Analysis")
            if st.session_state.suggestions_engine:
                available_modules.append("💡 Suggestions")
            if st.session_state.data_manager:
                available_modules.append("📊 Data Storage")
            
            if available_modules:
                st.success(f"✅ Available modules: {', '.join(available_modules)}")
            else:
                st.error("❌ No modules could be loaded. Please check dependencies.")
    
    # Sidebar for navigation
    with st.sidebar:
        st.title("🎯 Navigation")
        page = st.selectbox(
            "Choose Analysis Method",
            ["🏠 Home", "💬 Text Analysis", "🎤 Voice Analysis", "📸 Face Analysis", "📊 Dashboard", "⚙️ Settings"]
        )
        
        st.markdown("---")
        st.markdown("### 🛡️ Privacy Notice")
        st.info("All data is stored locally on your device.")
    
    # Route to different pages
    if page == "🏠 Home":
        show_home_page()
    elif page == "💬 Text Analysis":
        show_text_analysis()
    elif page == "🎤 Voice Analysis":
        show_voice_analysis()
    elif page == "📸 Face Analysis":
        show_face_analysis()
    elif page == "📊 Dashboard":
        show_mood_dashboard()
    elif page == "⚙️ Settings":
        show_settings()

def show_home_page():
    """Display the home page"""
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 💬 Text Analysis
        Analyze emotions through written text and daily check-ins.
        
        **Features:**
        - Sentiment analysis using VADER
        - Advanced NLP with transformers
        - Emotional tone detection
        """)
        
    with col2:
        st.markdown("""
        ### 🎤 Voice Analysis
        Detect emotions from voice tone and speech patterns.
        
        **Features:**
        - Voice tone analysis
        - Pitch and energy detection
        - Real-time audio processing
        """)
        
    with col3:
        st.markdown("""
        ### 📸 Face Analysis
        Analyze emotions through facial expressions.
        
        **Features:**
        - Facial emotion recognition
        - Real-time expression analysis
        - Privacy-focused processing
        """)

def show_text_analysis():
    """Display text emotion analysis page"""
    st.header("💬 Text Emotion Analysis")
    
    if not st.session_state.text_analyzer:
        st.error("❌ Text analysis module is not available. Please check dependencies.")
        st.info("To enable text analysis, ensure the following packages are installed: vaderSentiment, textblob, transformers")
        return
    
    analysis_type = st.radio(
        "Choose analysis type:",
        ["Free Text Input", "Daily Check-in Questions"],
        horizontal=True
    )
    
    if analysis_type == "Free Text Input":
        user_input = st.text_area(
            "How are you feeling?",
            placeholder="I feel...",
            height=150
        )
    else:
        st.write("**Daily Check-in Question:**")
        st.write("How would you describe your energy level today?")
        user_input = st.text_area(
            "Your response:",
            placeholder="Share your thoughts...",
            height=100
        )
    
    if st.button("Analyze Text", type="primary"):
        if user_input.strip():
            with st.spinner("Analyzing your text..."):
                result = st.session_state.text_analyzer.analyze_text(user_input)
                
                if result.get('analysis_success'):
                    display_emotion_results(result, 'text')
                    
                    if st.session_state.suggestions_engine:
                        suggestions = st.session_state.suggestions_engine.get_suggestions(
                            emotion=result['emotion'],
                            intensity=result.get('intensity', 'moderate'),
                            confidence=result['confidence'],
                            text_input=user_input
                        )
                        display_suggestions(suggestions)
                    
                    # Save to database
                    if st.session_state.data_manager:
                        st.session_state.data_manager.save_mood_entry(
                            analysis_result=result,
                            analysis_type='text',
                            user_input=user_input,
                            suggestions=suggestions if st.session_state.suggestions_engine else None
                        )
                        st.success("✅ Analysis saved!")
                else:
                    st.error(f"Analysis failed: {result.get('error')}")
        else:
            st.warning("Please enter some text to analyze.")

def show_voice_analysis():
    """Display voice emotion analysis page"""
    st.header("🎤 Voice Emotion Analysis")
    
    if not is_microphone_available():
        st.error("❌ No microphone detected.")
        return
    
    st.success("✅ Microphone ready!")
    
    duration = st.slider("Recording duration (seconds)", 3, 10, 5)
    
    if st.button("🎙️ Start Recording", type="primary"):
        countdown_placeholder = st.empty()
        
        for i in range(3, 0, -1):
            countdown_placeholder.markdown(f"### Recording starts in {i}...")
            time.sleep(1)
        
        countdown_placeholder.markdown("### 🔴 Recording now!")
        
        try:
            with st.spinner("Analyzing your voice..."):
                result = st.session_state.voice_analyzer.analyze_voice(record_duration=duration)
            
            countdown_placeholder.empty()
            
            if result.get('analysis_success'):
                display_emotion_results(result, 'voice')
                
                suggestions = st.session_state.suggestions_engine.get_suggestions(
                    emotion=result['emotion'],
                    intensity=result.get('intensity', 'moderate'),
                    confidence=result['confidence']
                )
                
                display_suggestions(suggestions)
                
                st.session_state.data_manager.save_mood_entry(
                    analysis_result=result,
                    analysis_type='voice',
                    suggestions=suggestions
                )
            else:
                st.error(f"Analysis failed: {result.get('error')}")
        except Exception as e:
            st.error(f"Recording failed: {e}")

def show_face_analysis():
    """Display facial emotion analysis page"""
    st.header("📸 Facial Emotion Analysis")
    
    # Add tabs for different input methods
    tab1, tab2 = st.tabs(["📸 Camera Capture", "📤 Upload Image"])
    
    with tab1:
        st.subheader("Live Camera Analysis")
        
        available_cameras = [i for i in range(3) if is_camera_available(i)]
        
        if not available_cameras:
            st.warning("No camera detected. You can still upload an image for analysis.")
        else:
            st.success("✅ Camera ready!")
            
            # Add Streamlit's built-in camera input
            st.markdown("### Take a photo with your camera:")
            camera_image = st.camera_input("Take a picture", key="camera_input")
            
            if camera_image:
                st.info("📸 Photo captured! Analyzing your facial expression...")
                with st.spinner("Analyzing facial expression..."):
                    try:
                        # Convert the uploaded file to OpenCV format
                        import cv2
                        import numpy as np
                        from PIL import Image
                        
                        # Convert UploadedFile to numpy array
                        bytes_data = camera_image.getvalue()
                        np_array = np.frombuffer(bytes_data, np.uint8)
                        frame = cv2.imdecode(np_array, cv2.IMREAD_COLOR)
                        
                        # Analyze the frame
                        result = st.session_state.face_analyzer.analyze_face(frame=frame)
                        
                        if result.get('analysis_success'):
                            display_emotion_results(result, 'face')
                            st.info(f"👤 {result.get('faces_detected', 0)} face(s) detected")
                            
                            suggestions = st.session_state.suggestions_engine.get_suggestions(
                                emotion=result['emotion'],
                                intensity=result.get('intensity', 'moderate'),
                                confidence=result['confidence']
                            )
                            
                            display_suggestions(suggestions)
                            
                            st.session_state.data_manager.save_mood_entry(
                                analysis_result=result,
                                analysis_type='face',
                                suggestions=suggestions
                            )
                        else:
                            st.error(f"Analysis failed: {result.get('error')}")
                    except Exception as e:
                        st.error(f"Camera analysis failed: {e}")
            
            # Keep the original camera capture method as well
            st.markdown("---")
            st.subheader("Timed Camera Capture")
            capture_duration = st.slider("Capture duration (seconds)", 2, 5, 3)
            
            if st.button("📷 Capture & Analyze", type="primary"):
                countdown_placeholder = st.empty()
                
                for i in range(3, 0, -1):
                    countdown_placeholder.markdown(f"### Camera activates in {i}...")
                    time.sleep(1)
                
                countdown_placeholder.markdown("### 📸 Capturing now!")
                
                try:
                    with st.spinner("Analyzing facial expression..."):
                        result = st.session_state.face_analyzer.analyze_face(camera_duration=capture_duration)
                    
                    countdown_placeholder.empty()
                    
                    if result.get('analysis_success'):
                        display_emotion_results(result, 'face')
                        st.info(f"👤 {result.get('faces_detected', 0)} face(s) detected")
                        
                        suggestions = st.session_state.suggestions_engine.get_suggestions(
                            emotion=result['emotion'],
                            intensity=result.get('intensity', 'moderate'),
                            confidence=result['confidence']
                        )
                        
                        display_suggestions(suggestions)
                        
                        st.session_state.data_manager.save_mood_entry(
                            analysis_result=result,
                            analysis_type='face',
                            suggestions=suggestions
                        )
                    else:
                        st.error(f"Analysis failed: {result.get('error')}")
                except Exception as e:
                    st.error(f"Camera capture failed: {e}")
    
    with tab2:
        st.subheader("Upload Image for Analysis")
        st.markdown("### Upload a photo for emotion analysis:")
        uploaded_file = st.file_uploader("Choose an image file", type=["jpg", "jpeg", "png"])
        
        if uploaded_file:
            st.info("📁 Image uploaded! Analyzing facial expression...")
            with st.spinner("Analyzing facial expression..."):
                try:
                    # Convert the uploaded file to OpenCV format
                    import cv2
                    import numpy as np
                    from PIL import Image
                    
                    # Convert UploadedFile to numpy array
                    bytes_data = uploaded_file.getvalue()
                    np_array = np.frombuffer(bytes_data, np.uint8)
                    frame = cv2.imdecode(np_array, cv2.IMREAD_COLOR)
                    
                    # Analyze the frame
                    result = st.session_state.face_analyzer.analyze_face(frame=frame)
                    
                    if result.get('analysis_success'):
                        display_emotion_results(result, 'face')
                        st.info(f"👤 {result.get('faces_detected', 0)} face(s) detected")
                        
                        suggestions = st.session_state.suggestions_engine.get_suggestions(
                            emotion=result['emotion'],
                            intensity=result.get('intensity', 'moderate'),
                            confidence=result['confidence']
                        )
                        
                        display_suggestions(suggestions)
                        
                        st.session_state.data_manager.save_mood_entry(
                            analysis_result=result,
                            analysis_type='face',
                            suggestions=suggestions
                        )
                    else:
                        st.error(f"Analysis failed: {result.get('error')}")
                except Exception as e:
                    st.error(f"Image analysis failed: {e}")

def display_emotion_results(result, analysis_type):
    """Display emotion analysis results"""
    emotion = result.get('emotion', 'neutral').title()
    confidence = result.get('confidence', 0.0)
    
    # Handle intensity - could be float or string
    intensity_raw = result.get('intensity', 'moderate')
    if isinstance(intensity_raw, (int, float)):
        # Convert numeric intensity to descriptive text
        if intensity_raw >= 0.8:
            intensity = 'Very High'
        elif intensity_raw >= 0.6:
            intensity = 'High'
        elif intensity_raw >= 0.4:
            intensity = 'Moderate'
        elif intensity_raw >= 0.2:
            intensity = 'Mild'
        else:
            intensity = 'Minimal'
    else:
        # String intensity
        intensity = str(intensity_raw).title()
    
    st.markdown(f"""
    <div class="emotion-result">
        <h3>🎯 Analysis Results</h3>
        <h2>Detected Emotion: {emotion}</h2>
        <p><strong>Confidence:</strong> {confidence:.1%}</p>
        <p><strong>Intensity:</strong> {intensity}</p>
        <p><strong>Analysis Type:</strong> {analysis_type.title()}</p>
    </div>
    """, unsafe_allow_html=True)

def display_suggestions(suggestions):
    """Display personalized suggestions"""
    if suggestions.get('crisis_detected'):
        st.markdown("""
        <div class="crisis-warning">
            <h3>⚠️ Important Notice</h3>
            <p>We're concerned about you. Please reach out for help.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.subheader("🆘 Crisis Resources")
        resources = suggestions['resources']['resources']
        for name, contact in resources.items():
            st.markdown(f"**{name}:** {contact}")
        return
    
    st.subheader("💡 Personalized Suggestions")
    
    if 'breathing_exercise' in suggestions:
        breathing = suggestions['breathing_exercise']
        st.markdown(f"""
        <div class="suggestion-box">
            <h4>🫁 Breathing Exercise: {breathing['title']}</h4>
            <p>{breathing['description']}</p>
            <p><strong>Duration:</strong> {breathing['duration']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    if 'activities' in suggestions:
        st.markdown("### 🎯 Recommended Activities")
        for i, activity in enumerate(suggestions['activities'], 1):
            st.markdown(f"{i}. {activity}")

def show_mood_dashboard():
    """Display mood tracking dashboard"""
    st.header("📊 Mood Dashboard")
    
    time_period = st.selectbox("Time period:", ["7 days", "30 days", "90 days"])
    days_map = {"7 days": 7, "30 days": 30, "90 days": 90}
    days = days_map[time_period]
    
    try:
        stats = st.session_state.data_manager.get_mood_statistics(days=days)
        
        if stats.get('total_entries', 0) == 0:
            st.info("No data available. Start analyzing to see your dashboard!")
            return
        
        # Overview metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Entries", stats['total_entries'])
        with col2:
            avg_confidence = stats.get('average_confidence', 0)
            st.metric("Avg Confidence", f"{avg_confidence:.1%}")
        with col3:
            emotion_dist = stats.get('emotion_distribution', {})
            if emotion_dist:
                dominant = max(emotion_dist.items(), key=lambda x: x[1])[0]
                st.metric("Most Common", dominant.title())
        
        # Emotion distribution
        if emotion_dist:
            fig = px.pie(
                values=list(emotion_dist.values()),
                names=[name.title() for name in emotion_dist.keys()],
                title="Emotion Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
            
    except Exception as e:
        st.error(f"Dashboard error: {e}")

def show_settings():
    """Display settings page"""
    st.header("⚙️ Settings")
    
    st.subheader("🛡️ Privacy Settings")
    privacy_mode = st.checkbox("Privacy Mode", value=True)
    save_audio = st.checkbox("Save Audio Recordings", value=False)
    save_images = st.checkbox("Save Facial Images", value=False)
    
    st.subheader("📊 Data Management")
    if st.button("Export Data"):
        export_path = st.session_state.data_manager.export_data()
        if export_path:
            st.success(f"Data exported to: {export_path}")
    
    if st.button("Clear Old Data (90+ days)"):
        deleted = st.session_state.data_manager.clear_old_data(90)
        st.success(f"Deleted {deleted} old entries")

if __name__ == "__main__":
    main()