# Image Classification using CNN (CIFAR-10)

This project implements a deep learning model to classify images into 10 distinct categories using a Convolutional Neural Network (CNN). The categories include airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck.

## 🚀 Features
- **CNN Architecture**: Multi-layer CNN with Batch Normalization, Dropout, and Data Augmentation.
- **Web Interface**: A sleek, modern Streamlit application with high-end UI components.
- **EDA & Evaluation**: Scripts for visualizing the dataset and evaluating model performance (Confusion Matrix, Classification Report).
- **Automation**: Early stopping and model checkpointing to ensure the best model is saved.

## 📁 Project Structure
```text
img-cnn/
├── streamlit_app.py    # Streamlit Web Application
├── app.py              # Flask Web Application (Legacy)
├── requirements.txt    # Project Dependencies
├── notebooks/
│   ├── eda.py          # Data Exploration script
|   └── create_mock_data.py # For testing purposes
├── models/
│   ├── train.py        # CNN Training script
│   ├── evaluate.py     # performance evaluation script
│   └── best_model.keras # Saved trained model (post-training)
├── static/
│   ├── samples/        # Dataset sample visualizations
│   ├── results/        # Training plots & Confusion Matrix
│   └── uploads/        # User-uploaded images for prediction
└── templates/
    └── index.html      # Glassmorphism UI (for Flask)
```

## 🛠️ Setup & Usage

### 1. Installation
Clone the project and install dependencies:
```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Training the Model
To train the CNN from scratch:
```bash
python models/train.py
```
*Note: This script will download CIFAR-10, perform augmentation, and save the best model to `models/`.*

### 3. Evaluation
After training, check the model's accuracy and confusion matrix:
```bash
python models/evaluate.py
```

### 4. Running the Web App
Launch the Streamlit interface:
```bash
streamlit run streamlit_app.py
```
Visit the local URL shown in your terminal (usually `http://localhost:8501`).

## 📊 Results (Expected)
- **Training Accuracy**: ~75-85% (depending on epochs)
- **Validation Accuracy**: ~70-80%
- **Tools Used**: TensorFlow, Keras, OpenCV, Flask, Matplotlib, Seaborn.

---
Developed as part of the Data Science & ML Engineering track.
