import os
from flask import Flask, redirect, render_template, request
from werkzeug.utils import secure_filename
from PIL import Image
import torchvision.transforms.functional as TF
import CNN
import numpy as np
import torch
import pandas as pd

# Load data
disease_info = pd.read_csv('disease_info.csv', encoding='cp1252')
supplement_info = pd.read_csv('supplement_info.csv', encoding='cp1252')

# Load model (force CPU for compatibility)
model = CNN.CNN(39)
state_dict = torch.load("plant_disease_model_1_latest.pt", map_location=torch.device('cpu'))
model.load_state_dict(state_dict)
model.to('cpu')
model.eval()

# Predict function with error handling
def prediction(image_path):
    try:
        image = Image.open(image_path).convert("RGB")
        image = image.resize((224, 224))
        input_data = TF.to_tensor(image)

        if input_data.shape != (3, 224, 224):
            raise ValueError("Unexpected image shape")

        input_data = input_data.view((-1, 3, 224, 224))
        with torch.no_grad():
            output = model(input_data)
        output = output.detach().cpu().numpy()
        index = np.argmax(output)
        return index
    except Exception as e:
        print("Prediction Error:", e)
        return None

# Flask app
app = Flask(__name__)

@app.route('/')
def home_page():
    return render_template('home.html')

@app.route('/contact')
def contact():
    return render_template('contact-us.html')

@app.route('/index')
def ai_engine_page():
    return render_template('index.html')

@app.route('/mobile-device')
def mobile_device_detected_page():
    return render_template('mobile-device.html')

@app.route('/submit', methods=['GET', 'POST'])
def submit():
    if request.method == 'POST':
        if 'image' not in request.files:
            return render_template('error.html', message="No file part in the request.")
        image = request.files['image']
        if image is None or image.filename == '':
            return render_template('error.html', message="No file selected.")

        # Ensure uploads directory exists
        upload_dir = os.path.join('static', 'uploads')
        os.makedirs(upload_dir, exist_ok=True)

        filename = secure_filename(image.filename)
        file_path = os.path.join(upload_dir, filename)
        try:
            image.save(file_path)
        except Exception as e:
            return render_template('error.html', message=f"Failed to save file: {e}")

        pred = prediction(file_path)
        if pred is None:
            return render_template('error.html', message="Please upload a valid image of a plant leaf.")

        title = disease_info['disease_name'][pred]
        description = disease_info['description'][pred]
        prevent = disease_info['Possible Steps'][pred]
        image_url = disease_info['image_url'][pred]
        supplement_name = supplement_info['supplement name'][pred]
        supplement_image_url = supplement_info['supplement image'][pred]
        supplement_buy_link = supplement_info['buy link'][pred]

        return render_template('submit.html', title=title, desc=description, prevent=prevent,
                               image_url=image_url, pred=pred, sname=supplement_name,
                               simage=supplement_image_url, buy_link=supplement_buy_link)

@app.route('/market', methods=['GET', 'POST'])
def market():
    return render_template('market.html',
        supplement_image=list(supplement_info['supplement image']),
        supplement_name=list(supplement_info['supplement name']),
        disease=list(disease_info['disease_name']),
        buy=list(supplement_info['buy link'])
    )

if __name__ == '__main__':
    app.run(debug=True)
