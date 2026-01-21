import os
from flask import Flask, render_template, request, jsonify
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB limit

# Create upload folder if not exists
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

# Load the model (ensure the file exists)
MODEL_PATH = 'models/best_model.keras'
model = None
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
elif os.path.exists('models/final_cnn_model.h5'):
    model = tf.keras.models.load_model('models/final_cnn_model.h5')

# CIFAR-10 classes
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

def model_predict(img_path, model):
    img = image.load_img(img_path, target_size=(32, 32))
    x = image.img_to_array(img)
    x = x / 255.0
    x = np.expand_dims(x, axis=0)
    
    preds = model.predict(x)
    return preds

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        if model is None:
            return jsonify({'error': 'Model not loaded. Please train the model first.'})
        
        preds = model_predict(filepath, model)
        result_idx = np.argmax(preds[0])
        confidence = float(np.max(preds[0]) * 100)
        
        return jsonify({
            'prediction': CLASSES[result_idx],
            'confidence': f"{confidence:.2f}%",
            'image_url': filepath
        })

if __name__ == '__main__':
    app.run(debug=True)
