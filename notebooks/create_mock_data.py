import numpy as np
import cv2
import os

def create_mock_data():
    print("Creating mock dataset for testing...")
    if not os.path.exists('data/train'):
        os.makedirs('data/train')
    
    # Create 10 dummy images (32x32) for each of the 10 classes
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
    
    for i, cls in enumerate(classes):
        class_path = os.path.join('data/train', cls)
        if not os.path.exists(class_path):
            os.makedirs(class_path)
        
        for j in range(5):
            # Create a random color image
            img = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
            # Add some text to make it distinguishable (not really used by model but good for us)
            cv2.putText(img, cls[:2], (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.imwrite(os.path.join(class_path, f'{cls}_{j}.png'), img)
    
    print("Mock dataset created in data/train/")

if __name__ == "__main__":
    create_mock_data()
