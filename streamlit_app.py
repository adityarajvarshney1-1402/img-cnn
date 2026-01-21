import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os

# Set page config
st.set_page_config(
    page_title="AI Image Classifier",
    page_icon="📸",
    layout="centered"
)

# Custom CSS for high-end look
st.markdown("""
<style>
    .main {
        background: radial-gradient(circle at top right, #1e1b4b, #0f172a);
    }
    .stApp {
        background: transparent;
    }
    h1 {
        background: linear-gradient(to right, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        text-align: center;
    }
    .stMarkdown p {
        color: #94a3b8;
        text-align: center;
    }
    .css-1r6slb0 {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 30px;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(to right, #6366f1, #a855f7);
        color: white;
        border: none;
        padding: 10px;
        border-radius: 12px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: scale(1.02);
        box-shadow: 0 0 20px rgba(99, 102, 241, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# Title and Description
st.title("CNN Image Classifier")
st.markdown("Upload an image to identify its class using our deep learning model.")

# CIFAR-10 classes
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

# Load the model
@st.cache_resource
def load_cnn_model():
    MODEL_PATH = 'models/best_model.keras'
    if os.path.exists(MODEL_PATH):
        return tf.keras.models.load_model(MODEL_PATH)
    elif os.path.exists('models/final_cnn_model.h5'):
        return tf.keras.models.load_model('models/final_cnn_model.h5')
    return None

model = load_cnn_model()

# Sidebar for additional info
with st.sidebar:
    st.header("Project Info")
    st.info("This project uses a CNN trained on the CIFAR-10 dataset.")
    st.subheader("Classes")
    for c in CLASSES:
        st.write(f"- {c.capitalize()}")

# Image Upload
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Image', use_container_width=True)
    
    if st.button('Identify Image'):
        if model is None:
            st.error("Model not found! Please ensure 'models/best_model.keras' exists.")
        else:
            with st.spinner('Analyzing...'):
                # Preprocess the image
                img_resized = img.resize((32, 32))
                img_array = np.array(img_resized)
                img_array = img_array.astype('float32') / 255.0
                img_array = np.expand_dims(img_array, axis=0)
                
                # If images are RGBA (have transparency), convert to RGB
                if img_array.shape[-1] == 4:
                    img_array = img_array[..., :3]
                
                # Make prediction
                preds = model.predict(img_array)
                result_idx = np.argmax(preds[0])
                confidence = np.max(preds[0]) * 100
                
                # Display result
                st.success(f"**Prediction:** {CLASSES[result_idx].capitalize()}")
                st.markdown(f"**Confidence:** {confidence:.2f}%")
                
                # Plot probabilities
                st.subheader("Class Probabilities")
                import pandas as pd
                prob_df = pd.DataFrame({
                    'Class': [c.capitalize() for c in CLASSES],
                    'Probability (%)': preds[0] * 100
                })
                st.bar_chart(prob_df.set_index('Class'))
else:
    st.info("Please upload an image file (JPG, PNG) to get started.")
