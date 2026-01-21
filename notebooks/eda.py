import tensorflow as tf
from tensorflow.keras import datasets
import matplotlib.pyplot as plt
import os
import numpy as np

def perform_eda():
    print("Loading CIFAR-10 dataset...")
    # Load dataset
    (train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()

    # Define class names
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

    print(f"Train images shape: {train_images.shape}")
    print(f"Train labels shape: {train_labels.shape}")
    print(f"Test images shape: {test_images.shape}")
    print(f"Test labels shape: {test_labels.shape}")

    # Check class distribution
    unique, counts = np.unique(train_labels, return_counts=True)
    print("\nClass distribution in training set:")
    for i in range(len(class_names)):
        print(f"{class_names[i]}: {counts[i]}")

    # Save a few sample images to visualize
    print("\nSaving sample images for visualization...")
    if not os.path.exists('static/samples'):
        os.makedirs('static/samples')

    plt.figure(figsize=(10,10))
    for i in range(25):
        plt.subplot(5,5,i+1)
        plt.xticks([])
        plt.yticks([])
        plt.grid(False)
        plt.imshow(train_images[i])
        plt.xlabel(class_names[train_labels[i][0]])
        plt.savefig(f'static/samples/sample_{i}.png')
    
    plt.close()
    print("EDA samples saved to static/samples/")

if __name__ == "__main__":
    perform_eda()
