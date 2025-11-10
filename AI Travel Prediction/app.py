"""
AI Travel Prediction App - Simplified Version for Beginners
This app predicts travel destinations based on uploaded images using AI.
"""

import streamlit as st
import torch
import numpy as np
import pickle
import os
from PIL import Image
from torchvision import models, transforms
from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(
    page_title="AI Travel Predictor",
    page_icon="🌍",
    layout="wide"
)

# Load the pre-trained model (ResNet50) - this is cached so it loads only once
@st.cache_resource
def load_model():
    """
    Load a pre-trained ResNet50 model for image feature extraction.
    ResNet50 is a deep learning model trained on millions of images.
    """
    print("Loading AI model...")
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    # Remove the final classification layer to get feature vectors
    model.fc = torch.nn.Identity()
    model.eval()  # Set to evaluation mode (no training)
    return model

# Image preprocessing - prepares images for the AI model
def get_preprocessing():
    """
    Define how to preprocess images before feeding them to the model.
    This includes resizing, cropping, and normalizing pixel values.
    """
    return transforms.Compose([
        transforms.Resize(256),      # Resize image to 256x256
        transforms.CenterCrop(224),  # Crop center 224x224
        transforms.ToTensor(),       # Convert to tensor (array)
        transforms.Normalize(        # Normalize pixel values
            mean=[0.485, 0.456, 0.406],  # Mean values for RGB
            std=[0.229, 0.224, 0.225]    # Standard deviation for RGB
        )
    ])

# Load the AI model
model = load_model()
preprocess = get_preprocessing()

@torch.no_grad()  # Disable gradient calculation for faster inference
def extract_features(img):
    """
    Extract features from an image using the AI model.
    
    Args:
        img: PIL Image object
    
    Returns:
        numpy array: Feature vector representing the image
    """
    # Preprocess the image
    img_tensor = preprocess(img).unsqueeze(0)  # Add batch dimension
    # Get features from the model
    features = model(img_tensor).cpu().numpy()
    return features

def load_destination_features():
    """
    Load pre-computed features for all destinations from pickle file.
    
    Returns:
        dict: Dictionary mapping destination names to their feature vectors
    """
    features_file = "destination_features.pkl"
    
    if not os.path.exists(features_file):
        st.error(f"❌ Error: {features_file} not found!")
        st.info("💡 Please run 'python build_database.py' first to create the database.")
        return {}
    
    try:
        with open(features_file, 'rb') as f:
            destination_features = pickle.load(f)
        st.success(f"✅ Loaded {len(destination_features)} destinations")
        return destination_features
    except Exception as e:
        st.error(f"❌ Error loading features: {e}")
        return {}

# Load destination features
destination_features = load_destination_features()

# ==================== STREAMLIT UI ====================

st.title("🌍 AI Travel Destination Predictor")
st.markdown("""
### Upload your travel photos and let AI predict your next destination!

**How it works:**
1. Upload one or more travel photos
2. AI analyzes the visual features in your images
3. Compare with known destination images
4. Get personalized destination recommendations
""")

# File uploader
uploaded_files = st.file_uploader(
    "Choose travel photos",
    accept_multiple_files=True,
    type=["jpg", "jpeg", "png"],
    help="You can upload multiple images at once"
)

if uploaded_files and destination_features:
    # Display uploaded images
    st.subheader("📸 Your Uploaded Photos")
    images = []
    for uploaded_file in uploaded_files:
        img = Image.open(uploaded_file).convert("RGB")
        images.append(img)
    
    # Show images in a grid
    cols = st.columns(min(len(images), 3))
    for idx, img in enumerate(images):
        with cols[idx % 3]:
            st.image(img, caption=uploaded_files[idx].name, use_container_width=True)
    
    # Analyze images
    if st.button("🔍 Analyze & Predict", type="primary"):
        with st.spinner("🤖 AI is analyzing your photos... This may take a moment."):
            # Extract features from all uploaded images
            image_features = []
            for img in images:
                features = extract_features(img)
                image_features.append(features)
            
            # Average the features from all images to get user preference
            user_feature_vector = np.mean(np.vstack(image_features), axis=0, keepdims=True)
            
            # Compare with destination features using improved matching
            similarities = []
            for dest_name, dest_features in destination_features.items():
                # Calculate cosine similarity (how similar the images are)
                similarity = cosine_similarity(user_feature_vector, dest_features)[0][0]
                # Convert to Python float to avoid numpy type issues
                similarity = float(similarity)
                similarities.append((dest_name, similarity))
            
            # Sort by similarity (highest first)
            similarities.sort(key=lambda x: x[1], reverse=True)
            
            # Get top 3 recommendations
            top_recommendations = similarities[:3]
            
            # Debug: Show where London ranks (if it exists)
            london_rank = None
            for idx, (dest_name, score) in enumerate(similarities, 1):
                if dest_name.lower() == "london":
                    london_rank = idx
                    london_score = score
                    break
        
        # Display results
        st.success("✅ Analysis Complete!")
        
        # Show debug info if London exists in database
        if london_rank is not None:
            if london_rank > 3:
                st.warning(f"⚠️ **Note:** London is ranked #{london_rank} with {london_score:.3f} similarity (not in top 3)")
            else:
                st.info(f"ℹ️ London is ranked #{london_rank} with {london_score:.3f} similarity")
        
        st.subheader("✈️ Your Top Recommended Destinations:")
        
        # Create columns for better display
        result_cols = st.columns(3)
        
        for rank, (dest_name, similarity_score) in enumerate(top_recommendations, 1):
            with result_cols[rank - 1]:
                # Calculate percentage match
                # IMPORTANT: Convert numpy float32 to Python float for Streamlit
                similarity_score = float(similarity_score)
                match_percentage = similarity_score * 100
                
                # Display destination name
                st.markdown(f"### {rank}. {dest_name}")
                
                # Progress bar for similarity (must be Python float, not numpy float32)
                st.progress(similarity_score)
                st.caption(f"Match: {match_percentage:.1f}%")
                
                # Show destination image if available
                dest_folder = os.path.join("destinations", dest_name)
                if os.path.exists(dest_folder):
                    image_files = [f for f in os.listdir(dest_folder) 
                                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                    if image_files:
                        sample_img_path = os.path.join(dest_folder, image_files[0])
                        st.image(sample_img_path, use_container_width=True)
        
        # Show all results in a table with better formatting
        st.subheader("📊 All Destination Scores (Ranked)")
        import pandas as pd
        df = pd.DataFrame(similarities, columns=["Destination", "Similarity Score"])
        df["Rank"] = range(1, len(df) + 1)
        df["Match %"] = (df["Similarity Score"] * 100).round(2)
        df = df[["Rank", "Destination", "Similarity Score", "Match %"]]
        
        # Highlight London if it exists
        if london_rank is not None:
            st.info(f"🔍 **London** is ranked **#{london_rank}** with **{london_score:.4f}** similarity score")
        
        st.dataframe(df, use_container_width=True, hide_index=True)
        
        # Show score differences
        if len(similarities) > 1:
            top_score = similarities[0][1]
            second_score = similarities[1][1] if len(similarities) > 1 else top_score
            score_diff = (top_score - second_score) * 100
            st.caption(f"💡 Score difference between #1 and #2: {score_diff:.2f}%")
            
            # Warning if scores are too close
            if score_diff < 1.0:
                st.warning("⚠️ **Note:** Similarity scores are very close. The model may have difficulty distinguishing between destinations. Consider adding more diverse images to each destination folder.")
        
        # Tips for improving accuracy
        with st.expander("💡 Tips to Improve Prediction Accuracy"):
            st.markdown("""
            **Why might predictions be inaccurate?**
            1. **Similar scores**: If all destinations have similar scores (within 1-2%), the model can't distinguish well
            2. **Limited images**: Each destination needs 3-5 diverse, high-quality images
            3. **Image quality**: Use clear, representative images of each destination
            
            **How to improve:**
            - Add more images to each destination folder (especially London if it's not matching)
            - Use diverse images: different angles, times of day, landmarks
            - Rebuild the database: `py build_database.py` (Windows) or `python3 build_database.py` (Mac/Linux)
            - Check the scores table above - if London's score is close to top 3, the model is working but needs better data
            """)

elif uploaded_files and not destination_features:
    st.warning("⚠️ Please build the destination database first by running 'python build_database.py'")

else:
    st.info("👆 Please upload one or more travel photos to get started!")

# Sidebar with information
with st.sidebar:
    st.header("ℹ️ About This Project")
    st.markdown("""
    **AI Travel Prediction** uses deep learning to:
    - Analyze visual features in your photos
    - Compare with a database of destination images
    - Recommend similar travel destinations
    
    **Technologies Used:**
    - PyTorch (Deep Learning)
    - ResNet50 (Pre-trained AI model)
    - Streamlit (Web Interface)
    - Scikit-learn (Similarity calculation)
    """)
    
    st.header("📝 Instructions")
    st.markdown("""
    1. Make sure you've run `build_database.py`
    2. Upload your travel photos
    3. Click "Analyze & Predict"
    4. View your recommendations!
    """)
    
    if st.button("🔄 Reload Database"):
        st.cache_resource.clear()
        st.rerun()

