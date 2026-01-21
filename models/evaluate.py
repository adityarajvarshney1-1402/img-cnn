import tensorflow as tf
from tensorflow.keras import datasets
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os

def evaluate_model():
    print("Loading test data...")
    (_, _), (test_images, test_labels) = datasets.cifar10.load_data()
    test_images = test_images / 255.0

    # Load the best model
    model_path = 'models/best_model.keras'
    if not os.path.exists(model_path):
        model_path = 'models/final_cnn_model.h5'
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}. Please finish training first.")
        return

    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)

    print("Evaluating on test set...")
    loss, accuracy = model.evaluate(test_images, test_labels, verbose=0)
    print(f"Test accuracy: {accuracy*100:.2f}%")

    # Generate predictions
    y_pred = model.predict(test_images)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Classification Report
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']
    print("\nClassification Report:")
    print(classification_report(test_labels, y_pred_classes, target_names=class_names))

    # Confusion Matrix
    cm = confusion_matrix(test_labels, y_pred_classes)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    
    if not os.path.exists('static/results'):
        os.makedirs('static/results')
    plt.savefig('static/results/confusion_matrix.png')
    print("Confusion matrix saved to static/results/confusion_matrix.png")

if __name__ == "__main__":
    evaluate_model()
