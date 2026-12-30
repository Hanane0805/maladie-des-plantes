from flask import Flask, request, jsonify, send_from_directory
import os
import cv2
import numpy as np
from PIL import Image
import io
import random

app = Flask(__name__)

# --- Preprocessor du notebook ---
class PlantPreprocessor:
    def __init__(self, use_clahe=True, use_gamma=True, use_denoise=False, use_sharpen=True, gamma=1.2, clahe_clip=2.0, clahe_grid=(8, 8)):
        self.use_clahe = use_clahe
        self.use_gamma = use_gamma
        self.use_denoise = use_denoise
        self.use_sharpen = use_sharpen
        self.gamma = gamma
        self.clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=clahe_grid)

    def apply_clahe(self, img_bgr):
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self.clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    def apply_gamma(self, img_bgr):
        inv_gamma = 1.0 / self.gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(img_bgr, table)

    def apply_denoise(self, img_bgr):
        return cv2.fastNlMeansDenoisingColored(img_bgr, None, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21)

    def apply_sharpen(self, img_bgr):
        kernel = np.array([[ 0, -1,  0], [-1,  5, -1], [ 0, -1,  0]])
        return cv2.filter2D(img_bgr, -1, kernel)

    def __call__(self, pil_image):
        img_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        if self.use_clahe: img_bgr = self.apply_clahe(img_bgr)
        if self.use_gamma: img_bgr = self.apply_gamma(img_bgr)
        if self.use_denoise: img_bgr = self.apply_denoise(img_bgr)
        if self.use_sharpen: img_bgr = self.apply_sharpen(img_bgr)
        return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

preprocessor = PlantPreprocessor()

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transform

from plant_cnn import PlantCNN

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# True = uniquement PlantCNN from scratch + best_plant_cnn_scratch.pth (pas de ResNet).
# False = PlantCNN si le fichier existe, sinon repli sur best_resnet18_prep.pth.
USE_ONLY_SCRATCH_CNN = True

CNN_PATH = 'best_plant_cnn_scratch.pth'
RESNET_PATH = 'best_resnet18_prep.pth'

model = None
MODEL_PATH = None
model_loaded = False

if USE_ONLY_SCRATCH_CNN:
    if os.path.exists(CNN_PATH):
        model = PlantCNN(num_classes=2, dropout_rate=0.5)
        MODEL_PATH = CNN_PATH
    else:
        print(
            f"⚠️ Mode CNN from scratch uniquement : fichier « {CNN_PATH} » introuvable.\n"
            "   Lance l’entraînement pour le générer :\n"
            "   D:\\Bureau\\pfaplan\\venv\\Scripts\\python.exe model_code.py\n"
            "   (dans model_code.py, USE_PLANT_CNN doit rester à True.)\n"
            "   Mode Démo (aléatoire) activé tant que le fichier est absent."
        )
else:
    if os.path.exists(CNN_PATH):
        model = PlantCNN(num_classes=2, dropout_rate=0.5)
        MODEL_PATH = CNN_PATH
    elif os.path.exists(RESNET_PATH):
        model = models.resnet18(weights=None)
        num_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 2),
        )
        MODEL_PATH = RESNET_PATH

if model is not None and MODEL_PATH is not None:
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    )
    model.to(DEVICE)
    model.eval()
    model_loaded = True
    print(f"✅ Modèle chargé (CNN from scratch) : {MODEL_PATH}")
elif not USE_ONLY_SCRATCH_CNN and model is None:
    print(
        "⚠️ Aucun poids trouvé (best_plant_cnn_scratch.pth ou best_resnet18_prep.pth). "
        "Mode Démo (aléatoire) activé pour tester l'interface."
    )

inference_transform = transform.Compose([
    transform.Resize((224, 224)),
    # Attention: preprocessor est déjà appliqué avant ce transform
    transform.ToTensor(),
    transform.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@app.route('/')
def serve_index():
    return send_from_directory('static', 'index.html')

@app.route('/about')
def serve_about():
    return send_from_directory('static', 'about.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('static', path)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'Veuillez envoyer une image.'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Aucun fichier sélectionné.'}), 400

    try:
        # Lecture de l'image
        image_bytes = file.read()
        pil_image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # 1. Pipeline de preprocessing
        processed_image = preprocessor(pil_image)
        
        # 2. Inférence du modèle
        if model_loaded:
            tensor = inference_transform(processed_image).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                outputs = model(tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                conf, predicted = torch.max(probabilities, 1)
                predicted_idx = predicted.item()
                confidence_score = round(conf.item() * 100, 2)
            
            # Les classes du dataset ImageFolder : 'diseased' (0), 'healthy' (1)
            is_healthy = bool(predicted_idx == 1)
            status = "healthy" if is_healthy else "diseased"
            label = "Feuille Saine" if is_healthy else "Feuille Malade"
            confidence = confidence_score
        else:
            # Mode Démo si modèle non trouvé
            import time
            time.sleep(1.5)
            is_healthy = random.choice([True, False])
            confidence = round(random.uniform(85.0, 99.9), 2)
            status = "healthy" if is_healthy else "diseased"
            label = "Feuille Saine (Démo)" if is_healthy else "Feuille Malade (Démo)"

        return jsonify({
            'status': status,
            'label': label,
            'confidence': confidence
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
