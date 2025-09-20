# 🚀 MindMend Deployment Guide

## Overview
This guide covers multiple deployment options for your MindMend AI Mental Health Assistant.

## ⚠️ Important Notes

### Dependency Considerations
- **Audio/Video features**: May not work on all cloud platforms due to hardware requirements
- **Large ML models**: May exceed free tier limits
- **For deployment**: Use `requirements-deploy.txt` which has optional heavy dependencies commented out

## 🌟 Recommended: Streamlit Community Cloud (Free)

### Prerequisites
1. Create a GitHub account
2. Push your code to a GitHub repository

### Steps
1. Visit [share.streamlit.io](https://share.streamlit.io)
2. Click "New app"
3. Connect your GitHub repository
4. Set main file: `app.py`
5. Use `requirements-deploy.txt` as requirements file
6. Deploy!

**Pros:** Free, easy setup, automatic updates
**Cons:** Limited resources, may not support audio/video features

## 🔧 Alternative Platforms

### 1. Heroku
```bash
# Install Heroku CLI
# Create Heroku app
heroku create your-mindmend-app

# Push to Heroku
git push heroku main
```

**Files needed:** `Procfile`, `runtime.txt` (already created)

### 2. Railway
```bash
# Install Railway CLI
npm install -g @railway/cli

# Deploy
railway login
railway init
railway up
```

### 3. Render
1. Connect GitHub repository
2. Set build command: `pip install -r requirements-deploy.txt`
3. Set start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

### 4. Google Cloud Platform
```bash
# Deploy to Cloud Run
gcloud run deploy mindmend --source .
```

### 5. Docker Deployment
```bash
# Build image
docker build -t mindmend .

# Run locally
docker run -p 8501:8501 mindmend

# Deploy to any Docker-compatible platform
```

## 🎯 Quick Deploy Commands

### For Text-Only Version (Recommended for first deployment)
```bash
# Copy the lightweight requirements
cp requirements-deploy.txt requirements.txt

# Test locally first
streamlit run app.py
```

### For Full Features (Local/VPS deployment)
```bash
# Use full requirements
pip install -r requirements.txt
streamlit run app.py
```

## 🔒 Environment Variables

For production deployment, consider setting:

```bash
# Optional: API keys if using external services
HUGGINGFACE_HUB_TOKEN=your_token

# Streamlit configuration
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=0.0.0.0
```

## 📊 Resource Requirements

### Minimum (Text-only):
- RAM: 512MB
- CPU: 1 core
- Storage: 1GB

### Recommended (Full features):
- RAM: 2GB+
- CPU: 2+ cores
- Storage: 5GB+

## 🛠️ Troubleshooting

### Common Issues:
1. **Large slug size**: Use `requirements-deploy.txt`
2. **Memory errors**: Reduce model complexity or upgrade plan
3. **Build timeouts**: Split dependencies or use Docker
4. **Audio/Video not working**: Expected on most cloud platforms

### Solutions:
- Start with text-only deployment
- Gradually add features
- Use caching for models
- Consider VPS for full features

## 🌐 Custom Domain (Optional)

Most platforms allow custom domains:
- **Streamlit Cloud**: Add domain in settings
- **Heroku**: `heroku domains:add yourdomain.com`
- **Render**: Configure in dashboard

## 📈 Monitoring

Add basic analytics:
```python
# In app.py
import streamlit as st
st.set_page_config(
    page_title="MindMend",
    page_icon="🧠",
    menu_items={
        'About': "MindMend - AI Mental Health Assistant"
    }
)
```

## 🎉 Next Steps

1. **Test locally** with `requirements-deploy.txt`
2. **Choose platform** (Streamlit Cloud recommended)
3. **Deploy text version** first
4. **Add features** gradually
5. **Monitor performance** and user feedback

---

**Happy deploying! 🚀**

For support, refer to platform-specific documentation or create an issue in your repository.