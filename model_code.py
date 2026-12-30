# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transform
import torchvision.models as models
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import os
import shutil
import random
import hashlib
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from plant_cnn import PlantCNN

BATCH_SIZE = 32
LEARNING_RATE = 0.001
# True = même pipeline que le notebook appai (PlantCNN + CosineAnnealingLR, 40 epochs, etc.)
USE_PLANT_CNN = True
USE_PRETRAINED = False  # utilisé seulement si USE_PLANT_CNN est False (ResNet18)
NUM_EPOCHS = 15
PATIENCE = 5
if USE_PLANT_CNN:
    NUM_EPOCHS = 40
    PATIENCE = 8

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Device: {DEVICE}")
print(f"Modèle   : {'PlantCNN (notebook)' if USE_PLANT_CNN else 'ResNet18'}")
print(f"Epochs   : {NUM_EPOCHS} | Early stopping patience : {PATIENCE}")
if DEVICE == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Chemins modifiés pour fonctionner en local sur Windows
PLANTVILLAGE = "./datasets/plantvillage/color/plantvillage dataset/color"
OLIVE = "./datasets/zeytin"
OUTPUT = "./moroccan_plants_balanced"

if os.path.exists(OUTPUT):
    shutil.rmtree(OUTPUT)

for split in ['train', 'val', 'test']:
    for cls in ['healthy', 'diseased']:
        os.makedirs(f"{OUTPUT}/{split}/{cls}", exist_ok=True)

random.seed(42)

PLANTS = {
    'olive': {
        'path': OLIVE,
        'healthy': ['sağlam'],
        'diseased': ['hastalıklı']
    },
    'tomato': {
        'path': PLANTVILLAGE,
        'healthy': ['Tomato___healthy'],
        'diseased': [
            'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
            'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
            'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
            'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus'
        ]
    },
    'potato': {
        'path': PLANTVILLAGE,
        'healthy': ['Potato___healthy'],
        'diseased': ['Potato___Early_blight', 'Potato___Late_blight']
    },
    'corn': {
        'path': PLANTVILLAGE,
        'healthy': ['Corn_(maize)___healthy'],
        'diseased': [
            'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
            'Corn_(maize)___Common_rust_',
            'Corn_(maize)___Northern_Leaf_Blight'
        ]
    },
    'pepper': {
        'path': PLANTVILLAGE,
        'healthy': ['Pepper,_bell___healthy'],
        'diseased': ['Pepper,_bell___Bacterial_spot']
    },
    'grape': {
        'path': PLANTVILLAGE,
        'healthy': ['Grape___healthy'],
        'diseased': ['Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)']
    }
}

def get_images(folders, base_path):
    all_images = []
    for folder in folders:
        path = Path(base_path) / folder
        if path.exists():
            images = list(path.glob('*.JPG')) + list(path.glob('*.jpg'))
            images += list(path.glob('*.png')) + list(path.glob('*.PNG'))
            all_images.extend(images)
    return all_images

def file_md5(path):
    """Calcule le hash MD5 d'une image pour détecter les doublons exacts."""
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def split_by_hash(images, train_ratio=0.70, val_ratio=0.15, seed=42):
    """
    Split déterministe par groupe de hash pour éviter toute fuite train/val/test.
    Toutes les images identiques (même contenu) restent dans le même split.
    """
    groups = {}
    for img in images:
        h = file_md5(img)
        groups.setdefault(h, []).append(img)

    grouped_items = list(groups.values())
    rng = random.Random(seed)
    rng.shuffle(grouped_items)

    total_images = sum(len(g) for g in grouped_items)
    train_target = int(total_images * train_ratio)
    val_target = int(total_images * val_ratio)

    splits = {"train": [], "val": [], "test": []}
    n_train, n_val = 0, 0

    for group in grouped_items:
        gsize = len(group)
        if n_train + gsize <= train_target:
            splits["train"].extend(group)
            n_train += gsize
        elif n_val + gsize <= val_target:
            splits["val"].extend(group)
            n_val += gsize
        else:
            splits["test"].extend(group)

    return splits

def collect_balanced_images_for_plant(plant_name, plant_info, max_per_class=None):
    healthy_images  = get_images(plant_info['healthy'],  plant_info['path'])
    diseased_images = get_images(plant_info['diseased'], plant_info['path'])

    random.shuffle(healthy_images)
    random.shuffle(diseased_images)

    min_count = min(len(healthy_images), len(diseased_images))
    if max_per_class:
        min_count = min(min_count, max_per_class)

    healthy_images  = healthy_images[:min_count]
    diseased_images = diseased_images[:min_count]

    return {
        'healthy_images': healthy_images,
        'diseased_images': diseased_images,
        'healthy': len(healthy_images),
        'diseased': len(diseased_images)
    }

print("🌱 Préparation des données ÉQUILIBRÉES")
print("=" * 60)

emojis = {'olive': '🫒', 'tomato': '🍅', 'potato': '🥔',
          'corn': '🌽', 'pepper': '🌶️', 'grape': '🍇'}
total_healthy = total_diseased = 0
all_healthy_images = []
all_diseased_images = []

for plant_name, plant_info in PLANTS.items():
    stats  = collect_balanced_images_for_plant(plant_name, plant_info)
    emoji  = emojis.get(plant_name, '🌱')
    print(f"{emoji} {plant_name.upper():10} | Saines: {stats['healthy']:5} | Malades: {stats['diseased']:5} | ✅ Équilibré")
    total_healthy  += stats['healthy']
    total_diseased += stats['diseased']
    all_healthy_images.extend(stats['healthy_images'])
    all_diseased_images.extend(stats['diseased_images'])

# Split anti-fuite basé sur hash globalement (toutes plantes confondues)
healthy_splits = split_by_hash(all_healthy_images, seed=42)
diseased_splits = split_by_hash(all_diseased_images, seed=42)

for split in ['train', 'val', 'test']:
    for img in healthy_splits[split]:
        dst = f"{OUTPUT}/{split}/healthy/{img.parent.name}_{img.name}"
        shutil.copy2(img, dst)
    for img in diseased_splits[split]:
        dst = f"{OUTPUT}/{split}/diseased/{img.parent.name}_{img.name}"
        shutil.copy2(img, dst)

print("=" * 60)
print(f" TOTAL | Saines: {total_healthy:5} | Malades: {total_diseased:5}")
print(f"  Ratio: 50% / 50% (Parfaitement équilibré!)")

for split in ['train', 'val', 'test']:
    h = len(list(Path(f"{OUTPUT}/{split}/healthy").glob('*')))
    d = len(list(Path(f"{OUTPUT}/{split}/diseased").glob('*')))
    print(f" {split.upper():5} | Saines: {h:5} | Malades: {d:5} | "
          f"Ratio: {h/(h+d)*100:.1f}% / {d/(h+d)*100:.1f}%")

class PlantPreprocessor:
    """
    Pipeline de preprocessing pour améliorer la qualité des images de feuilles.
    Étapes : CLAHE → Correction Gamma → Débruitage → Netteté
    """

    def __init__(self,
                 use_clahe=True,
                 use_gamma=True,
                 use_denoise=False,   # Désactivé par défaut (lent sur CPU)
                 use_sharpen=True,
                 gamma=1.2,
                 clahe_clip=2.0,
                 clahe_grid=(8, 8)):

        self.use_clahe   = use_clahe
        self.use_gamma   = use_gamma
        self.use_denoise = use_denoise
        self.use_sharpen = use_sharpen
        self.gamma       = gamma
        self.clahe       = cv2.createCLAHE(clipLimit=clahe_clip,
                                           tileGridSize=clahe_grid)

    def apply_clahe(self, img_bgr):
        """Améliore le contraste local via l'espace LAB (canal L uniquement)."""
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self.clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    def apply_gamma(self, img_bgr):
        """Correction gamma : >1 éclaircit, <1 assombrit."""
        inv_gamma = 1.0 / self.gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255
                          for i in range(256)], dtype=np.uint8)
        return cv2.LUT(img_bgr, table)

    def apply_denoise(self, img_bgr):
        """Débruitage Non-Local Means (préserve les contours)."""
        return cv2.fastNlMeansDenoisingColored(
            img_bgr, None, h=10, hColor=10,
            templateWindowSize=7, searchWindowSize=21
        )

    def apply_sharpen(self, img_bgr):
        """Renforce la netteté des contours (taches de maladies)."""
        kernel = np.array([[ 0, -1,  0],
                           [-1,  5, -1],
                           [ 0, -1,  0]])
        return cv2.filter2D(img_bgr, -1, kernel)

    def __call__(self, pil_image):
        """Pipeline complet : PIL → PIL."""
        img_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        if self.use_clahe:
            img_bgr = self.apply_clahe(img_bgr)
        if self.use_gamma:
            img_bgr = self.apply_gamma(img_bgr)
        if self.use_denoise:
            img_bgr = self.apply_denoise(img_bgr)
        if self.use_sharpen:
            img_bgr = self.apply_sharpen(img_bgr)

        return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


preprocessor = PlantPreprocessor(
    use_clahe=True,
    use_gamma=True,
    use_denoise=False,
    use_sharpen=True,
    gamma=1.2,
    clahe_clip=2.0,
    clahe_grid=(8, 8)
)

print("✅ Preprocessor initialisé")
print(f"   CLAHE   : {preprocessor.use_clahe}")
print(f"   Gamma   : {preprocessor.use_gamma} (γ={preprocessor.gamma})")
print(f"   Denoise : {preprocessor.use_denoise}")
print(f"   Sharpen : {preprocessor.use_sharpen}")

def visualize_preprocessing(image_path, preprocessor):
    pil_img = Image.open(image_path).convert('RGB').resize((224, 224))
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    steps = {
        'Originale'        : img_bgr.copy(),
        'CLAHE'            : preprocessor.apply_clahe(img_bgr.copy()),
        'Gamma (x1.2)'     : preprocessor.apply_gamma(img_bgr.copy()),
        'Netteté'          : preprocessor.apply_sharpen(img_bgr.copy()),
        'Pipeline complet' : cv2.cvtColor(
                                np.array(preprocessor(pil_img)),
                                cv2.COLOR_RGB2BGR),
    }

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for ax, (title, img) in zip(axes, steps.items()):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.axis('off')

    plt.suptitle('Effet du Preprocessing', fontsize=13)
    plt.tight_layout()
    plt.savefig('./preprocessing_visualization.png', dpi=150)
    plt.close() # Remplacé plt.show() par plt.close() pour ne pas bloquer l'entrainement

sample_path = list(Path(f"{OUTPUT}/test/diseased").glob("*"))[0]
visualize_preprocessing(sample_path, preprocessor)

transforms_train = transform.Compose([
    transform.Resize((256, 256)),
    transform.Lambda(lambda img: preprocessor(img)),   # Preprocessing
    transform.RandomCrop(224),
    transform.RandomHorizontalFlip(),
    transform.RandomVerticalFlip(p=0.3),
    transform.RandomRotation(30),
    transform.ColorJitter(brightness=0.3, contrast=0.3,
                          saturation=0.3, hue=0.1),
    transform.ToTensor(),
    transform.Normalize([0.485, 0.456, 0.406],
                        [0.229, 0.224, 0.225])
])

transforms_test = transform.Compose([
    transform.Resize((224, 224)),
    transform.Lambda(lambda img: preprocessor(img)),   # Même preprocessing
    transform.ToTensor(),
    transform.Normalize([0.485, 0.456, 0.406],
                        [0.229, 0.224, 0.225])
])

dataTrain = ImageFolder(f"{OUTPUT}/train", transform=transforms_train)
dataVal   = ImageFolder(f"{OUTPUT}/val",   transform=transforms_test)
dataTest  = ImageFolder(f"{OUTPUT}/test",  transform=transforms_test)

PIN_MEMORY = True if DEVICE == 'cuda' else False

# num_workers mis à 0 pour éviter le plantage "multiprocessing" de PyTorch sous Windows
dataTrainLoader = DataLoader(dataTrain, BATCH_SIZE, shuffle=True,
                             num_workers=0, pin_memory=PIN_MEMORY)
dataValLoader   = DataLoader(dataVal,   BATCH_SIZE, shuffle=False,
                             num_workers=0, pin_memory=PIN_MEMORY)
dataTestLoader  = DataLoader(dataTest,  BATCH_SIZE, shuffle=False,
                             num_workers=0, pin_memory=PIN_MEMORY)
print(f"\n Classes : {dataTrain.classes}")
print(f" Train   : {len(dataTrain)} images")
print(f" Val     : {len(dataVal)} images")
print(f" Test    : {len(dataTest)} images")
print(f" Class to idx : {dataTrain.class_to_idx}")

labels = [lbl for _, lbl in dataTrain]
counts = Counter(labels)
print(f"\n  Distribution Train :")
for i, count in counts.items():
    print(f"   {dataTrain.classes[i]}: {count} images")



if USE_PLANT_CNN:
    model = PlantCNN(num_classes=2, dropout_rate=0.5).to(DEVICE)
    CKPT_PATH = "./best_plant_cnn_scratch.pth"
else:
    weights = models.ResNet18_Weights.DEFAULT if USE_PRETRAINED else None
    model = models.resnet18(weights=weights)
    for param in model.parameters():
        param.requires_grad = True
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_features, 2),
    )
    model = model.to(DEVICE)
    CKPT_PATH = "./best_resnet18_prep.pth"

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
if USE_PLANT_CNN:
    print(" Modèle               : PlantCNN (from scratch, comme le notebook)")
else:
    print(
        f" Modèle               : ResNet18 ({'pré-entraîné ImageNet' if USE_PRETRAINED else 'from scratch'})"
    )
print(f" Paramètres totaux    : {total_params:,}")
print(f" Paramètres entraînés : {trainable_params:,}")
print(f" Checkpoint           : {CKPT_PATH}")

criterion = nn.CrossEntropyLoss()

if USE_PLANT_CNN:
    optimizer = optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-6
    )
elif USE_PRETRAINED:
    backbone_params = [
        p for name, p in model.named_parameters() if not name.startswith("fc.")
    ]
    optimizer = optim.Adam(
        [
            {"params": backbone_params, "lr": 1e-4},
            {"params": model.fc.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
else:
    optimizer = optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

train_losses, train_accs = [], []
val_losses,   val_accs   = [], []
best_acc         = 0
patience_counter = 0

print(
    "\n Entraînement - "
    + ("PlantCNN + Preprocessing (notebook)" if USE_PLANT_CNN else "ResNet18 + Preprocessing")
)
print("=" * 65)

for epoch in range(NUM_EPOCHS):

    # ── TRAIN ──────────────────────────────────────────────────
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(dataTrainLoader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} - Train"):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted  = torch.max(outputs, 1)
        total        += labels.size(0)
        correct      += (predicted == labels).sum().item()

    train_loss = running_loss / len(dataTrainLoader)
    train_acc  = 100 * correct / total

    # ── VALIDATION ─────────────────────────────────────────────
    model.eval()
    val_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in tqdm(dataValLoader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} - Val  "):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss    = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total   += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_loss = val_loss / len(dataValLoader)
    val_acc  = 100 * correct / total

    if USE_PLANT_CNN:
        scheduler.step()
    else:
        scheduler.step(val_loss)

    train_losses.append(train_loss)
    train_accs.append(train_acc)
    val_losses.append(val_loss)
    val_accs.append(val_acc)

    # --- Sauvegarder les graphiques "en temps réel" à chaque époque ---
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Evolution de l\'Erreur (Loss)')
    plt.xlabel('Epoques')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Accuracy')
    plt.plot(val_accs, label='Validation Accuracy')
    plt.title('Evolution de la Précision (Accuracy)')
    plt.xlabel('Epoques')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('./training_metrics.png')
    plt.close()
    # ------------------------------------------------------------------

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), CKPT_PATH)
        marker = "  ✅ Best!"
        patience_counter = 0
    else:
        marker = ""
        patience_counter += 1

    lr_info = ""
    if USE_PLANT_CNN:
        lr_info = f" | LR: {optimizer.param_groups[0]['lr']:.2e}"
    print(
        f"Epoch [{epoch+1:2d}/{NUM_EPOCHS}]  "
        f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%  |  "
        f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%{lr_info}{marker}"
    )

    if patience_counter >= PATIENCE:
        print(f"\n⚠️  Early stopping à l'époque {epoch+1}")
        break

print(f"\n Terminé! Meilleure Val Acc: {best_acc:.2f}%")

model.load_state_dict(torch.load(CKPT_PATH, weights_only=True))
model.eval()

correct, total  = 0, 0
all_preds, all_labels = [], []

with torch.no_grad():
    for images, labels in dataTestLoader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs        = model(images)
        _, predicted   = torch.max(outputs, 1)
        total         += labels.size(0)
        correct       += (predicted == labels).sum().item()
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

test_acc = 100 * correct / total
print(f" Test Accuracy : {test_acc:.2f}%\n")



# --- 2. Matrice de Confusion ---
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=dataTest.classes, 
            yticklabels=dataTest.classes)
plt.xlabel('Prédictions')
plt.ylabel('Vraies Valeurs')
plt.title('Matrice de Confusion (Test Data)')
plt.tight_layout()
plt.savefig('./confusion_matrix.png')
print("✅ Matrice de confusion sauvegardée dans 'confusion_matrix.png'")
plt.close()

print("\n" + "=" * 50)
print("  CLASSIFICATION REPORT (test)")
print("=" * 50)
print(
    classification_report(
        all_labels, all_preds, target_names=dataTest.classes
    )
)

