# ⚡ Quick Start Guide - AI Travel Prediction

## 🚀 Get Started in 5 Minutes!

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Prepare Images
- Make sure you have a `destinations/` folder
- Each destination should have its own subfolder with images
- Example structure:
  ```
  destinations/
  ├── Paris/
  │   └── paris1.jpg
  └── Tokyo/
      └── tokyo1.jpg
  ```

### Step 3: Build Database
**Windows:**
```bash
py build_database.py
```

**Mac/Linux:**
```bash
python3 build_database.py
```

### Step 4: Run App
```bash
streamlit run app.py
```

### Step 5: Test Setup (Optional)
**Windows:**
```bash
py test_app.py
```

**Mac/Linux:**
```bash
python3 test_app.py
```

---

## ✅ That's it! Your app should be running at http://localhost:8501

For detailed instructions, see [README.md](README.md)

