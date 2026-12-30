# 🌿 AgriScan AI — Détection des Maladies des Plantes

Application web de bout en bout basée sur le **Deep Learning (PyTorch)** et le traitement d’images (**OpenCV**) permettant de diagnostiquer automatiquement l’état sanitaire d’une plante à partir d’une simple photo de feuille (**Feuille Saine** / **Feuille Malade**), avec un score de confiance.

---

## ✨ Fonctionnalités

- **Diagnostic instantané** : classification binaire (`diseased` = `0`, `healthy` = `1`) via une API Flask (`POST /predict`).
- **Pipeline de prétraitement avancé** (`PlantPreprocessor` avec OpenCV) :
  - **CLAHE** (amélioration du contraste local en espace LAB)
  - **Correction Gamma** (`gamma = 1.2`)
  - **Accentuation de netteté** (filtre de *sharpening*)
  - **Débruitage** (optionnel, désactivé par défaut)
- **Modèle CNN entraîné from scratch (`PlantCNN`)** avec PyTorch (`best_plant_cnn_scratch.pth`), et support optionnel d’un modèle **ResNet-18** (`best_resnet18_prep.pth`).
- **Interface web bilingue (Français / Arabe RTL)** avec glisser-déposer d’image, affichage du résultat et du score de confiance.
- **Mode Démo automatique** si les poids du modèle sont absents.

---

## 🌱 Cultures couvertes

Le dataset équilibré (`moroccan_plants_balanced`) est construit à partir de **PlantVillage** et **Zeytin** (olivier) :

- **Olivier** (*Olive*) — `sağlam` / `hastalıklı`
- **Tomate** (*Tomato*)
- **Pomme de terre** (*Potato*)
- **Maïs** (*Corn*)
- **Poivron** (*Pepper, bell*)
- **Vigne** (*Grape*)

---

## 🧠 Architecture du modèle (`PlantCNN`)

Définie dans [plant_cnn.py](plant_cnn.py) (voir aussi le diagramme détaillé dans [plantcnn_architecture.md](plantcnn_architecture.md)) :

- **5 blocs convolutifs** : `2 × (Conv2d 3×3 + BatchNorm + ReLU) + MaxPool2d + Dropout2d` (32 → 64 → 128 → 256 → 512 canaux)
- **Global Average Pooling** (`AdaptiveAvgPool2d(1, 1)`)
- **Classifieur** : `Flatten → Dropout(0.5) → Linear(512, 256) → ReLU → BatchNorm1d → Dropout(0.25) → Linear(256, 2)`

---

## 📁 Structure du projet

```text
pfaplan/
├── app.py                              # Serveur Flask + prétraitement + inférence (/predict)
├── plant_cnn.py                        # Définition de l'architecture PlantCNN (PyTorch)
├── model_code.py                       # Script complet de préparation des données et d'entraînement
├── appai (1).ipynb                     # Notebook d'expérimentation et d'entraînement
├── append_cell.py                      # Utilitaire de modification du notebook
├── best_plant_cnn_scratch.pth          # Poids entraînés du modèle PlantCNN (utilisé par défaut)
├── best_resnet18_prep.pth              # Poids entraînés du modèle ResNet-18 (optionnel)
├── requirements.txt                    # Dépendances Python
├── static/                             # Interface web (HTML, CSS, JS, traductions FR/AR)
│   ├── index.html
│   ├── about.html
│   ├── script.js
│   ├── style.css
│   └── translations.js
├── confusion_matrix.png                # Matrice de confusion du modèle
├── preprocessing_visualization.png     # Aperçu visuel du pipeline de prétraitement
├── plantcnn_architecture.md            # Diagramme Mermaid de l'architecture PlantCNN
└── rapport_pfa.md                      # Rapport détaillé du projet
```

> Les dossiers `datasets/`, `moroccan_plants_balanced/` et `venv/` sont exclus du dépôt via `.gitignore`.

---

## 🚀 Installation et lancement

### 1. Cloner le dépôt
```bash
git clone https://github.com/Hanane0805/maladie-des-plantes.git
cd maladie-des-plantes
```

### 2. Créer un environnement virtuel et installer les dépendances
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Lancer l’application web
```powershell
python app.py
```

Puis ouvrir dans le navigateur : **http://127.0.0.1:5000**

---

## 🔌 API

### `POST /predict`
Envoie une image en `multipart/form-data` avec le champ `file`.

**Réponse JSON (succès) :**
```json
{
  "status": "healthy",
  "label": "Feuille Saine",
  "confidence": 97.42
}
```
Valeurs possibles pour `status` : `"healthy"` ou `"diseased"`.

---

## 🏋️ Entraînement du modèle

Pour réentraîner le modèle localement, placer les jeux de données dans :
- `./datasets/plantvillage/color/plantvillage dataset/color`
- `./datasets/zeytin`

Puis lancer :
```powershell
python model_code.py
```
Paramètres par défaut dans `model_code.py` :
- `USE_PLANT_CNN = True` (passer à `False` pour entraîner ResNet-18)
- `BATCH_SIZE = 32`, `LEARNING_RATE = 0.001`
- `NUM_EPOCHS = 40`, `PATIENCE = 8` (early stopping)

Dans `app.py`, la variable `USE_ONLY_SCRATCH_CNN = True` force l’utilisation de `best_plant_cnn_scratch.pth`. Passe-la à `False` pour activer le repli automatique sur `best_resnet18_prep.pth`.

---

## 🛠️ Technologies utilisées

- **Python**, **PyTorch**, **Torchvision**
- **OpenCV**, **Pillow**, **NumPy**
- **Flask** (API REST)
- **HTML / CSS / JavaScript** (interface web responsive FR / AR)
- **Matplotlib**, **Seaborn**, **Scikit-learn**, **tqdm**

---

## 📊 Visualisations

### Prétraitement des images
![Visualisation du prétraitement](preprocessing_visualization.png)

### Matrice de confusion
![Matrice de confusion](confusion_matrix.png)

---

## 👥 Équipe

- **Farid Farchi**
- **Hanane Morakib**
- **Hafsa Lagmihi**
