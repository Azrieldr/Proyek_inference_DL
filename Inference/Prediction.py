import torch
import torch.nn as nn
import streamlit as st
import cv2
import numpy as np
from torchvision import transforms
from transformers import ViTForImageClassification, ViTImageProcessor
from PIL import Image
import os

# Load the Models

# ============================================================================
# 1. SETUP
# ============================================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# print(f"Using device: {device}")

# Define your class names (same as training)
class_names = ['NORMAL', 'PNEUMONIA']  # Update based on your actual classes
num_classes = len(class_names)

# Model configuration
model_name = "google/vit-base-patch16-224-in21k"
model = ViTForImageClassification.from_pretrained(
    model_name,
    num_labels=num_classes,
    ignore_mismatched_sizes=True
)

# Load trained weights
model.load_state_dict(torch.load('best_vit_model.pth', map_location=device))
model.to(device)
model.eval()
processor = ViTImageProcessor.from_pretrained(model_name)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=processor.image_mean,
        std=processor.image_std
    )
])

def predict(image):
    # Resize the image
    if isinstance(image, np.ndarray):
        # Convert BGR to RGB if it's from OpenCV
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    image_tensor = image_tensor.to(device)

    # Make predictions
    with torch.no_grad():
        outputs = model(pixel_values=image_tensor)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)
    
    predicted_class = class_names[predicted_idx.item()]
    confidence_score = confidence.item() * 100
   # Get all probabilities
    all_probs = {class_names[i]: probabilities[0][i].item() * 100 
                 for i in range(len(class_names))}
    
    return predicted_class, confidence_score, all_probs



def app():
    st.title('🩺 Chest X-Ray Pneumonia Classifier')
    st.write('Upload a chest X-ray image to classify it as NORMAL or PNEUMONIA')
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image...", 
        type=['jpg', 'jpeg', 'png']
    )
    
    if uploaded_file is not None:
        # Read the uploaded image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        # Convert BGR to RGB for display
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Create two columns
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Uploaded Image")
            st.image(image_rgb, use_container_width=True)
        
        with col2:
            st.subheader("Prediction Results")
            
            # Make prediction
            with st.spinner('Analyzing image...'):
                predicted_class, confidence, all_probs = predict(image)
            
            # Display results
            if predicted_class == 'PNEUMONIA':
                st.error(f"**Prediction: {predicted_class}**")
            else:
                st.success(f"**Prediction: {predicted_class}**")
            
            st.metric("Confidence", f"{confidence:.2f}%")
            
            # Display all probabilities
            st.write("### Class Probabilities:")
            for class_name, prob in all_probs.items():
                st.progress(prob/100, text=f"{class_name}: {prob:.2f}%")
        
        # Additional info
        st.divider()
        st.info("""
        **Note:** This is a demo application for educational purposes. 
        Always consult with healthcare professionals for medical diagnosis.
        """)
