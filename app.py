import numpy as np
import os
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load improved model
model = load_model("models/rf_cnn_model_final.h5")

# Define modulation labels (must match training order)
labels = ['AM-DSB', 'BPSK', 'QAM16', 'QPSK', 'WBFM']


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded"

    file = request.files['file']

    if file.filename == '':
        return "No selected file"

    # Load numpy file
    sample = np.load(file)

    # Ensure correct shape (128,2)
    if sample.shape != (128, 2):
        return "Invalid input shape. Required: (128,2)"

    # Normalize (same as training)
    sample = sample / np.max(np.abs(sample))

    # Add batch dimension
    sample = np.expand_dims(sample, axis=0)

    # Predict
    prediction = model.predict(sample)
    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    result = labels[predicted_class]

    return render_template("index.html",
                           prediction=result,
                           confidence=round(confidence, 2))


if __name__ == "__main__":
    app.run(debug=True)
