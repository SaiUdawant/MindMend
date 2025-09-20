# GitHub Upload Commands
# 
# After creating repository on GitHub, run these commands:

# 1. Add your GitHub repository as remote (replace YOUR_USERNAME)
cd d:\ML\MindMend
& "C:\Program Files\Git\bin\git.exe" remote add origin https://github.com/YOUR_USERNAME/mindmend.git

# 2. Push to GitHub
& "C:\Program Files\Git\bin\git.exe" push -u origin main

# If you get authentication errors, you might need:
# - Personal Access Token (recommended)
# - Or use GitHub Desktop app

# 3. Verify upload
& "C:\Program Files\Git\bin\git.exe" remote -v

# Your repository will be available at:
# https://github.com/YOUR_USERNAME/mindmend

# 🚀 Then deploy to Streamlit Cloud:
# 1. Go to https://share.streamlit.io
# 2. Click "New app"
# 3. Connect your GitHub repository
# 4. Set main file: app.py
# 5. Requirements file: requirements-deploy.txt
# 6. Deploy!