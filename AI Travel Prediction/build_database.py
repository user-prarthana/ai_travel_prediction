"""
Build Database Script - Creates feature vectors for all destination images
This script processes all images in the destinations folder and creates
a pickle file with feature vectors for fast lookup.
"""

import os
import sys
import glob
import pickle
import torch
import numpy as np
from PIL import Image
from torchvision import models, transforms

# Fix Windows console encoding for emojis
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

print("=" * 60)
print("AI Travel Prediction - Database Builder")
print("=" * 60)

# Check if destinations folder exists
DESTINATIONS_FOLDER = "destinations"
if not os.path.exists(DESTINATIONS_FOLDER):
    print(f"[ERROR] '{DESTINATIONS_FOLDER}' folder not found!")
    print("[INFO] Please create a 'destinations' folder with subfolders for each destination.")
    exit(1)

# Setup device (use GPU if available, otherwise CPU)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Using device: {DEVICE}")

# Load pre-trained ResNet50 model
print("\n[INFO] Loading AI model (this may take a moment on first run)...")
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
# Remove classification layer to get feature vectors
model.fc = torch.nn.Identity()
model.eval().to(DEVICE)
print("[SUCCESS] Model loaded successfully!")

# Image preprocessing pipeline
preprocess = transforms.Compose([
    transforms.Resize(256),      # Resize to 256x256
    transforms.CenterCrop(224),  # Crop center 224x224
    transforms.ToTensor(),        # Convert to tensor
    transforms.Normalize(         # Normalize pixel values
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

@torch.no_grad()
def extract_image_features(img_path):
    """
    Extract features from a single image.
    
    Args:
        img_path: Path to the image file
    
    Returns:
        numpy array: Feature vector
    """
    try:
        img = Image.open(img_path).convert("RGB")
        img_tensor = preprocess(img).unsqueeze(0).to(DEVICE)
        features = model(img_tensor).cpu().numpy()
        return features
    except Exception as e:
        print(f"[WARNING] Error processing {img_path}: {e}")
        return None

# Process all destinations
print(f"\n[INFO] Scanning '{DESTINATIONS_FOLDER}' folder...")
destination_features = {}

# Get all subfolders (each represents a destination)
destinations = [d for d in os.listdir(DESTINATIONS_FOLDER) 
                if os.path.isdir(os.path.join(DESTINATIONS_FOLDER, d))]

if not destinations:
    print(f"[ERROR] No destination folders found in '{DESTINATIONS_FOLDER}'!")
    print("[INFO] Create subfolders like: destinations/Paris/, destinations/Tokyo/, etc.")
    exit(1)

print(f"[INFO] Found {len(destinations)} destinations: {', '.join(destinations)}\n")

# Process each destination
for dest_name in destinations:
    dest_folder = os.path.join(DESTINATIONS_FOLDER, dest_name)
    print(f"[PROCESSING] {dest_name}...")
    
    # Find all image files
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(dest_folder, ext)))
    
    if not image_files:
        print(f"   [WARNING] No images found in {dest_name}")
        continue
    
    print(f"   Found {len(image_files)} image(s)")
    
    # Extract features from all images in this destination
    features_list = []
    for img_path in image_files:
        features = extract_image_features(img_path)
        if features is not None:
            features_list.append(features)
    
    if features_list:
        # Average all features for this destination
        avg_features = np.mean(np.vstack(features_list), axis=0)
        destination_features[dest_name] = avg_features.reshape(1, -1)
        print(f"   [SUCCESS] Added {dest_name} ({len(features_list)} images processed)")
    else:
        print(f"   [ERROR] Failed to process images for {dest_name}")

# Save to pickle file
if destination_features:
    output_file = "destination_features.pkl"
    with open(output_file, 'wb') as f:
        pickle.dump(destination_features, f)
    
    print("\n" + "=" * 60)
    print(f"[SUCCESS] Database build complete!")
    print(f"[INFO] Saved to: {output_file}")
    print(f"[INFO] Total destinations: {len(destination_features)}")
    print("=" * 60)
    print("\n[SUCCESS] You can now run the app with: streamlit run app.py")
else:
    print("\n[ERROR] No destinations were processed. Please check your images.")

