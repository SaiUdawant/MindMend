# 🧠 MindMend - AI Mental Health Assistant

An intelligent, privacy-focused mental health companion that uses advanced AI to analyze emotions through multiple modalities and provide personalized support.

![MindMend Logo](https://img.shields.io/badge/MindMend-AI%20Mental%20Health-blue?style=for-the-badge&logo=brain&logoColor=white)

## ✨ Features

### 🎯 Multi-Modal Emotion Detection
- **💬 Text Analysis**: Advanced NLP using VADER sentiment analysis and transformer models
- **🎤 Voice Analysis**: Real-time emotion detection through voice tone and speech patterns  
- **📸 Facial Analysis**: Computer vision-based facial expression recognition

### 🧘‍♀️ Personalized Mental Health Support
- **🎯 Intelligent Suggestions**: Customized breathing exercises and activities
- **📊 Mood Tracking**: Visual dashboard with trends and insights
- **🆘 Crisis Detection**: Automatic identification with emergency resources
- **🛡️ Privacy First**: All data stored locally on your device

### 🚀 Technology Stack
- **Frontend**: Streamlit web interface
- **NLP**: VADER, TextBlob, Transformers (RoBERTa)
- **Audio**: Librosa, PyAudio for real-time processing
- **Vision**: OpenCV, DeepFace, TensorFlow
- **Storage**: Local JSON/SQLite for privacy

## 🚀 Quick Start

### Prerequisites
- Python 3.8+ 
- Microphone (for voice analysis)
- Camera (for facial analysis)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/mindmend.git
cd mindmend
```

2. **Install dependencies**
```bash
# For full features
pip install -r requirements.txt

# For deployment (text-only)
pip install -r requirements-deploy.txt
```

3. **Run the application**
```bash
streamlit run app.py
```

4. **Open your browser** to `http://localhost:8501`

## 🎯 Usage

### Text Analysis
1. Navigate to "💬 Text Analysis"
2. Choose between free text input or daily check-in questions
3. Enter your thoughts or feelings
4. Get instant emotion analysis and personalized suggestions

### Voice Analysis
1. Go to "🎤 Voice Analysis" 
2. Allow microphone access
3. Record for 3-10 seconds
4. Receive voice tone emotion analysis

### Facial Analysis
1. Visit "📸 Face Analysis"
2. Allow camera access  
3. Capture for 2-5 seconds
4. Get facial expression emotion detection

### Dashboard
- View mood trends over time
- Analyze emotion distributions
- Track confidence levels
- Export your data

## 🌐 Deployment

### Streamlit Community Cloud (Recommended)
1. Push to GitHub
2. Visit [share.streamlit.io](https://share.streamlit.io)
3. Connect repository and deploy

### Docker
```bash
docker build -t mindmend .
docker run -p 8501:8501 mindmend
```

### Other Platforms
- **Heroku**: Use included `Procfile`
- **Railway**: Auto-deployment ready
- **Render**: Configure with provided settings

See [`DEPLOYMENT.md`](DEPLOYMENT.md) for detailed instructions.

## 📁 Project Structure

```
mindmend/
├── app.py                 # Main Streamlit application
├── text_emotion.py        # Text emotion analysis module
├── voice_emotion.py       # Voice emotion recognition
├── face_emotion.py        # Facial emotion detection
├── suggestions.py         # Mental health suggestions engine
├── data_storage.py        # Local data management
├── requirements.txt       # Full dependencies
├── requirements-deploy.txt # Lightweight dependencies
├── Dockerfile            # Docker configuration
├── Procfile              # Heroku deployment
└── DEPLOYMENT.md         # Deployment guide
```

## 🔧 Configuration

### Environment Variables
```bash
# Optional: For enhanced NLP features
HUGGINGFACE_HUB_TOKEN=your_token

# Streamlit configuration
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=0.0.0.0
```

### Privacy Settings
- All emotion data stored locally
- No external API calls for core features
- Optional cloud model downloads only on first run
- User-controlled data export and deletion

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ⚠️ Disclaimer

MindMend is designed to support mental wellness and is not a replacement for professional mental health treatment. If you're experiencing a mental health crisis, please contact emergency services or a mental health professional immediately.

### Crisis Resources
- **US**: National Suicide Prevention Lifeline: 988
- **UK**: Samaritans: 116 123
- **International**: [Crisis Text Line](https://www.crisistextline.org/)

## 🌟 Acknowledgments

- **Transformers**: Hugging Face for NLP models
- **OpenCV**: Computer vision library
- **Streamlit**: Web application framework
- **VADER**: Sentiment analysis tool
- **DeepFace**: Facial emotion recognition

## 📧 Contact

For questions, suggestions, or support:
- Create an issue on GitHub
- Email: mindmend.dev@example.com

---

**Built with ❤️ for mental health awareness and AI-powered wellness**

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red?style=flat-square&logo=streamlit&logoColor=white)
![AI](https://img.shields.io/badge/AI-Transformers-green?style=flat-square&logo=artificial-intelligence&logoColor=white)
![Privacy](https://img.shields.io/badge/Privacy-First-orange?style=flat-square&logo=shield&logoColor=white)
