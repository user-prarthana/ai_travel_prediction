# 🌍 AI Travel Prediction - Mini Project Guide

A beginner-friendly Python project that uses AI to predict travel destinations based on uploaded images. This project uses deep learning (ResNet50) to analyze images and recommend similar travel destinations.

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Prerequisites](#prerequisites)
3. [Step-by-Step Setup Guide](#step-by-step-setup-guide)
4. [How It Works](#how-it-works)
5. [Project Structure](#project-structure)
6. [Usage Instructions](#usage-instructions)
7. [Troubleshooting](#troubleshooting)
8. [Next Steps](#next-steps)

---

## 🎯 Project Overview

This project creates an AI-powered web application that:
- Accepts travel photos as input
- Uses deep learning to extract visual features from images
- Compares these features with a database of destination images
- Recommends the top 3 most similar travel destinations

**Technologies Used:**
- **Python 3.8+**: Programming language
- **Streamlit**: Web interface framework
- **PyTorch**: Deep learning framework
- **ResNet50**: Pre-trained AI model for image recognition
- **Scikit-learn**: For similarity calculations

---

## 📦 Prerequisites

Before starting, make sure you have:

1. **Python 3.8 or higher** installed
   - Windows: Check with `py --version` or `python --version`
   - Mac/Linux: Check with `python3 --version`
   - Download from: https://www.python.org/downloads/

2. **pip** (Python package installer)
   - Usually comes with Python
   - Check: `pip --version`

3. **Basic Python knowledge** (helpful but not required)

---

## 🚀 Step-by-Step Setup Guide

### Step 1: Create Project Folder

1. Create a new folder for your project (or use the current folder)
2. Open terminal/command prompt in this folder

### Step 2: Create Virtual Environment (Recommended)

**Why?** Virtual environments keep your project dependencies separate from other projects.

**Windows:**
```bash
py -m venv venv
venv\Scripts\activate
```

**Mac/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` in your terminal prompt.

### Step 3: Install Dependencies

Install all required packages:

```bash
pip install -r requirements.txt
```

**What this installs:**
- `streamlit`: For the web interface
- `torch` & `torchvision`: Deep learning libraries
- `scikit-learn`: Machine learning utilities
- `Pillow`: Image processing
- `numpy`: Numerical computations
- `pandas`: Data manipulation

**Note:** First-time installation may take 5-10 minutes as PyTorch is large (~2GB).

### Step 4: Prepare Destination Images

1. Create a folder named `destinations` in your project folder
2. Inside `destinations`, create subfolders for each destination:
   ```
   destinations/
   ├── Paris/
   │   ├── paris1.jpg
   │   └── paris2.jpg
   ├── Tokyo/
   │   ├── tokyo1.jpg
   │   └── tokyo2.jpg
   ├── NewYork/
   │   └── newyork1.jpg
   └── ...
   ```

3. Add 1-5 images per destination (JPG or PNG format)
   - You can use images from the existing `ai_travel_db/destinations/` folder
   - Or download images from the internet

**Tip:** More images per destination = better predictions!

### Step 5: Build the Database

Run the database builder script to process all destination images:

**Windows:**
```bash
py build_database.py
```

**Mac/Linux:**
```bash
python3 build_database.py
```

**What this does:**
- Scans the `destinations` folder
- Processes each image through the AI model
- Extracts feature vectors
- Saves everything to `destination_features.pkl`

**Expected output:**
```
🌍 AI Travel Prediction - Database Builder
🖥️  Using device: cpu
📥 Loading AI model...
✅ Model loaded successfully!
📸 Processing: Paris...
   ✅ Added Paris (2 images processed)
...
🎉 Database build complete!
```

### Step 6: Run the Application

Start the Streamlit web app:

```bash
streamlit run app.py
```

Your browser should automatically open to `http://localhost:8501`

If it doesn't, manually open that URL in your browser.

---

## 🔬 How It Works

### 1. **Image Feature Extraction**
   - Uses ResNet50 (a pre-trained deep learning model)
   - Converts images into numerical feature vectors (2048 numbers)
   - These vectors represent the "essence" of the image

### 2. **Similarity Comparison**
   - Compares your uploaded image features with destination features
   - Uses cosine similarity (measures angle between vectors)
   - Higher similarity = more similar images

### 3. **Recommendation**
   - Sorts destinations by similarity score
   - Shows top 3 matches
   - Displays match percentage

**Visual Flow:**
```
Your Photo → AI Model → Feature Vector → Compare → Recommendations
```

---

## 📁 Project Structure

```
AI Travel Prediction/
│
├── app.py                    # Main Streamlit application
├── build_database.py         # Script to build destination database
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── destination_features.pkl  # Generated database (after running build_database.py)
│
└── destinations/             # Folder with destination images
    ├── Paris/
    │   ├── paris1.jpg
    │   └── paris2.jpg
    ├── Tokyo/
    │   └── tokyo1.jpg
    └── ...
```

---

## 💻 Usage Instructions

### Using the Web App

1. **Start the app** (if not already running):
   ```bash
   streamlit run app.py
   ```

2. **Upload images:**
   - Click "Choose travel photos"
   - Select one or more images from your computer
   - Images will be displayed

3. **Get predictions:**
   - Click "🔍 Analyze & Predict" button
   - Wait for AI processing (10-30 seconds)
   - View top 3 recommendations with match scores

4. **Interpret results:**
   - Higher match % = more similar to your photos
   - Top recommendation is the best match
   - Scroll down to see all destination scores

### Adding New Destinations

1. Add a new folder in `destinations/` (e.g., `destinations/Dubai/`)
2. Add 1-5 images to that folder
3. Run `py build_database.py` again (Windows) or `python3 build_database.py` (Mac/Linux)
4. Restart the app

---

## 🐛 Troubleshooting

### Problem: "python is not recognized" (Windows)
**Solution:** 
- Use `py` instead of `python` on Windows
- Example: `py build_database.py` instead of `python build_database.py`
- If `py` doesn't work, try `python3` or check your Python installation

### Problem: "destination_features.pkl not found"
**Solution:** 
- Windows: Run `py build_database.py` first
- Mac/Linux: Run `python3 build_database.py` first

### Problem: "No module named 'streamlit'"
**Solution:** 
```bash
pip install -r requirements.txt
```

### Problem: Model download is slow
**Solution:** This is normal on first run. ResNet50 is ~100MB. Be patient!

### Problem: "No images found"
**Solution:** 
- Check that `destinations/` folder exists
- Ensure subfolders contain JPG/PNG files
- Check file names (case-sensitive on Mac/Linux)

### Problem: App won't start
**Solution:**
- Make sure you're in the project folder
- Check that Streamlit is installed: `pip install streamlit`
- Windows: Try `py -m streamlit run app.py`
- Mac/Linux: Try `python3 -m streamlit run app.py`

### Problem: Predictions seem wrong
**Solution:**
- Add more images per destination (3-5 is ideal)
- Use clear, representative images
- Rebuild database: `py build_database.py` (Windows) or `python3 build_database.py` (Mac/Linux)

---

## 🎓 Learning Points

This project teaches you:

1. **Deep Learning Basics:**
   - Using pre-trained models (transfer learning)
   - Feature extraction from images
   - Image preprocessing

2. **Machine Learning Concepts:**
   - Similarity metrics (cosine similarity)
   - Feature vectors
   - Recommendation systems

3. **Python Skills:**
   - Working with images (PIL/Pillow)
   - NumPy arrays
   - File I/O (pickle)
   - Web app development (Streamlit)

4. **AI/ML Workflow:**
   - Data preparation
   - Model loading
   - Inference (prediction)
   - Results visualization

---

## 🚀 Next Steps & Enhancements

Once you've mastered the basics, try these improvements:

### Easy Enhancements:
- [ ] Add more destinations
- [ ] Improve UI with custom CSS
- [ ] Add destination descriptions
- [ ] Show multiple images per destination

### Intermediate:
- [ ] Add user feedback (thumbs up/down)
- [ ] Save prediction history
- [ ] Filter by travel type (beach, city, nature)
- [ ] Add travel tips for each destination

### Advanced:
- [ ] Train custom model on travel images
- [ ] Add weather/climate information
- [ ] Integrate with travel APIs
- [ ] Deploy to cloud (Heroku, Streamlit Cloud)

---

## 📚 Additional Resources

- **Streamlit Docs:** https://docs.streamlit.io/
- **PyTorch Tutorials:** https://pytorch.org/tutorials/
- **ResNet Paper:** https://arxiv.org/abs/1512.03385
- **Python for Beginners:** https://www.python.org/about/gettingstarted/

---

## ❓ FAQ

**Q: Do I need a GPU?**  
A: No! The app works on CPU, just slower. GPU is optional.

**Q: Can I use my own images?**  
A: Yes! Add them to the `destinations/` folder and rebuild the database.

**Q: How accurate is it?**  
A: It depends on image quality and similarity. It's a demo project, not production-grade.

**Q: Can I modify the code?**  
A: Absolutely! Experiment and learn. That's the best way to understand AI.

---

## 📝 License

This is an educational project. Feel free to use and modify for learning purposes.

---

## 🙏 Credits

- Built with PyTorch and Streamlit
- Uses ResNet50 pre-trained on ImageNet
- Designed for educational purposes

---

**Happy Coding! 🎉**

If you encounter any issues, check the Troubleshooting section or review the code comments for guidance.

