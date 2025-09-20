# 🚀 MindMend Quick Setup Guide

Welcome to MindMend! This guide will help you get the AI-powered mental health assistant running on your system in just a few steps.

## 📋 Prerequisites

Before starting, ensure you have:

1. **Python 3.8 or higher** installed
   - Download from: https://www.python.org/downloads/
   - ⚠️ **IMPORTANT**: During installation, check "Add Python to PATH"

2. **Working microphone** (for voice analysis)
3. **Working camera** (for facial analysis)
4. **Internet connection** (for initial AI model downloads)

## 🛠️ Installation Options

### Option 1: Automatic Installation (Recommended)

1. **Double-click `install.bat`** (Windows)
   - This will automatically install all required dependencies
   - Wait for installation to complete (may take 5-10 minutes)

### Option 2: Manual Installation

1. **Open Command Prompt/Terminal** in the MindMend folder
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🧪 Testing Your Setup

1. **Run the system test**:
   ```bash
   python test_system.py
   ```
   
   Or double-click `test_system.py`

2. **Check the results**:
   - ✅ Green checkmarks = Everything working
   - ❌ Red X marks = Issues to resolve
   - ⚠️ Yellow warnings = Optional features unavailable

## 🎯 Running MindMend

### Option 1: Using Batch File (Windows)
Double-click `run.bat`

### Option 2: Command Line
```bash
streamlit run app.py
```

The application will open in your web browser at `http://localhost:8501`

## 🔧 Troubleshooting

### Common Issues & Solutions

#### ❌ "Python not found"
**Solution**: 
- Install Python from python.org
- Ensure "Add Python to PATH" is checked during installation
- Restart your computer after installation

#### ❌ Import errors for specific packages
**Solution**:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

#### ❌ "No microphone detected"
**Solutions**:
- Check microphone is plugged in and working
- Allow microphone access in your browser
- Try a different microphone or USB port

#### ❌ "No camera detected" 
**Solutions**:
- Check camera is connected and working
- Allow camera access in your browser
- Close other applications using the camera
- Try a different camera or USB port

#### ❌ Long loading times
**Explanation**: 
- First run downloads AI models (transformers, DeepFace)
- This is normal and only happens once
- Subsequent runs will be much faster

#### ❌ Port already in use
**Solution**:
```bash
streamlit run app.py --server.port 8502
```

## 🎮 First Time Usage

1. **Start with Text Analysis**
   - Type: "I feel excited to try this new app!"
   - This tests the basic functionality

2. **Try Voice Analysis**
   - Click the microphone button
   - Speak naturally for 5 seconds
   - Allow microphone access when prompted

3. **Test Face Analysis**
   - Click the camera button
   - Look at your camera with good lighting
   - Allow camera access when prompted

## 📱 Features Overview

### 💬 Text Analysis
- Type how you're feeling
- Answer daily check-in questions  
- Get instant emotional analysis

### 🎤 Voice Analysis
- Record 3-10 seconds of speech
- AI analyzes tone, pitch, and energy
- Detects emotional state from voice patterns

### 📸 Face Analysis  
- Use your camera for 2-5 seconds
- AI recognizes facial expressions
- Identifies emotional state from face

### 📊 Dashboard
- Track mood over time
- View emotional trends
- Export your data

### 💡 Personalized Suggestions
- Breathing exercises
- Mindfulness practices
- Activity recommendations
- Crisis resources when needed

## 🛡️ Privacy & Safety

- **100% Local**: All data stays on your device
- **No Cloud**: No external servers involved
- **Anonymous Option**: Exclude personal text
- **Crisis Detection**: Automatic help resource provision
- **Data Control**: Export or delete anytime

## 📞 Getting Help

### Technical Issues
1. Run `test_system.py` to diagnose problems
2. Check that all dependencies are installed
3. Verify microphone/camera permissions
4. Try restarting the application

### Mental Health Resources
- **Crisis**: Call 988 (National Suicide Prevention Lifeline)
- **Support**: Text HOME to 741741 (Crisis Text Line)
- **Information**: Visit nami.org or mentalhealth.gov

## 🎉 You're Ready!

Congratulations! MindMend is now set up and ready to help you track and understand your emotional well-being.

### Quick Start Commands:
```bash
# Test everything is working
python test_system.py

# Run MindMend
streamlit run app.py
```

### Remember:
- 🔒 Your data stays private and local
- 🤖 AI provides insights, not medical advice
- 🆘 Seek professional help for serious concerns
- 💙 Your mental health matters

**Happy mood tracking! 🧠✨**