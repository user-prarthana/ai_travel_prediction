"""
Example script showing how to use the AI model programmatically
This is useful for understanding how the code works behind the scenes
"""

import torch
import numpy as np
from PIL import Image
from torchvision import models, transforms
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import os

def load_model():
    """Load the pre-trained ResNet50 model"""
    print("Loading AI model...")
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.fc = torch.nn.Identity()  # Remove classification layer
    model.eval()
    return model

def preprocess_image(image_path):
    """Load and preprocess an image"""
    # Load image
    img = Image.open(image_path).convert("RGB")
    
    # Define preprocessing
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # Preprocess
    img_tensor = preprocess(img).unsqueeze(0)  # Add batch dimension
    return img_tensor, img

def extract_features(model, image_tensor):
    """Extract features from preprocessed image"""
    with torch.no_grad():
        features = model(image_tensor).numpy()
    return features

def main():
    print("=" * 60)
    print("📚 Example: Using AI Model Programmatically")
    print("=" * 60)
    
    # Step 1: Load model
    model = load_model()
    print("✅ Model loaded\n")
    
    # Step 2: Load destination features (if database exists)
    if os.path.exists("destination_features.pkl"):
        print("Loading destination database...")
        with open("destination_features.pkl", 'rb') as f:
            destinations = pickle.load(f)
        print(f"✅ Loaded {len(destinations)} destinations\n")
    else:
        print("⚠️  Database not found. Run 'python build_database.py' first.")
        return
    
    # Step 3: Process a test image (if you have one)
    # Replace with path to your test image
    test_image_path = input("Enter path to a test image (or press Enter to skip): ").strip()
    
    if test_image_path and os.path.exists(test_image_path):
        print(f"\nProcessing: {test_image_path}")
        
        # Preprocess image
        img_tensor, original_img = preprocess_image(test_image_path)
        print("✅ Image preprocessed")
        
        # Extract features
        test_features = extract_features(model, img_tensor)
        print(f"✅ Features extracted (shape: {test_features.shape})")
        
        # Compare with destinations
        print("\n🔍 Comparing with destinations...")
        similarities = []
        for dest_name, dest_features in destinations.items():
            similarity = cosine_similarity(test_features, dest_features)[0][0]
            similarities.append((dest_name, similarity))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Display results
        print("\n📊 Results:")
        print("-" * 40)
        for rank, (dest, score) in enumerate(similarities[:5], 1):
            print(f"{rank}. {dest:15s} - Similarity: {score:.4f} ({score*100:.1f}%)")
    else:
        print("\n💡 Example usage:")
        print("1. Load model: model = load_model()")
        print("2. Preprocess image: img_tensor, img = preprocess_image('path/to/image.jpg')")
        print("3. Extract features: features = extract_features(model, img_tensor)")
        print("4. Compare with destinations using cosine_similarity()")
        print("\nSee the code above for full implementation!")

if __name__ == "__main__":
    main()

