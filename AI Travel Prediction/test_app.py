"""
Simple test script to verify everything is working
Run this before using the main app to check your setup
"""

import os
import sys

def check_dependencies():
    """Check if all required packages are installed"""
    print("🔍 Checking dependencies...")
    required_packages = {
        'streamlit': 'streamlit',
        'torch': 'torch',
        'torchvision': 'torchvision',
        'sklearn': 'scikit-learn',
        'PIL': 'Pillow',
        'numpy': 'numpy',
        'pandas': 'pandas'
    }
    
    missing = []
    for module_name, package_name in required_packages.items():
        try:
            __import__(module_name)
            print(f"  ✅ {package_name}")
        except ImportError:
            print(f"  ❌ {package_name} - MISSING")
            missing.append(package_name)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("💡 Install with: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All dependencies installed!")
        return True

def check_destinations_folder():
    """Check if destinations folder exists and has images"""
    print("\n🔍 Checking destinations folder...")
    
    if not os.path.exists("destinations"):
        print("  ❌ 'destinations' folder not found!")
        print("  💡 Create it and add destination subfolders with images")
        return False
    
    destinations = [d for d in os.listdir("destinations") 
                   if os.path.isdir(os.path.join("destinations", d))]
    
    if not destinations:
        print("  ❌ No destination folders found!")
        return False
    
    print(f"  ✅ Found {len(destinations)} destinations: {', '.join(destinations)}")
    
    # Check for images
    total_images = 0
    for dest in destinations:
        dest_path = os.path.join("destinations", dest)
        images = [f for f in os.listdir(dest_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        total_images += len(images)
        print(f"     - {dest}: {len(images)} image(s)")
    
    if total_images == 0:
        print("  ⚠️  No images found in destination folders!")
        return False
    
    print(f"  ✅ Total images: {total_images}")
    return True

def check_database():
    """Check if database file exists"""
    print("\n🔍 Checking database...")
    
    if os.path.exists("destination_features.pkl"):
        print("  ✅ Database file found!")
        try:
            import pickle
            with open("destination_features.pkl", 'rb') as f:
                data = pickle.load(f)
            print(f"  ✅ Database contains {len(data)} destinations")
            return True
        except Exception as e:
            print(f"  ❌ Error reading database: {e}")
            return False
    else:
        print("  ⚠️  Database file not found!")
        print("  💡 Run 'python build_database.py' to create it")
        return False

def main():
    print("=" * 60)
    print("🧪 AI Travel Prediction - Setup Test")
    print("=" * 60)
    
    all_ok = True
    
    # Check dependencies
    if not check_dependencies():
        all_ok = False
    
    # Check destinations
    if not check_destinations_folder():
        all_ok = False
    
    # Check database
    db_exists = check_database()
    if not db_exists:
        all_ok = False
    
    print("\n" + "=" * 60)
    if all_ok:
        print("🎉 Everything looks good! You can run the app now:")
        print("   streamlit run app.py")
    else:
        print("⚠️  Some issues found. Please fix them before running the app.")
    print("=" * 60)

if __name__ == "__main__":
    main()

