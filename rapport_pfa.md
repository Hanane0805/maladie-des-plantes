# Rapport de Projet : Application de Détection des Maladies des Plantes

## I. Contexte général

### 2. Problématique (en détails)
Les maladies des plantes constituent l'une des principales causes de la baisse des rendements agricoles et des pertes économiques pour les agriculteurs. Actuellement, la détection des maladies repose largement sur l'observation visuelle par des experts agronomes. Cette méthode présente plusieurs limites : elle est lente, coûteuse, sujette aux erreurs humaines et souvent inaccessible pour les petits exploitants situés dans des zones isolées. Un diagnostic tardif entraîne inévitablement la propagation de la maladie, ce qui nécessite ensuite une utilisation excessive de pesticides nuisible à l'environnement et coûteuse.

### 3. Solution actuelle (Critique de l’existant)
Les solutions actuelles se résument généralement à :
- **Consultation d'experts agronomes :** Très fiable, mais coûteuse et le délai d'intervention est souvent trop long.
- **Comparaison manuelle avec des catalogues de maladies :** Fastidieux, peu précis pour un œil non averti, avec un risque d'erreur très élevé.
- **Applications génériques existantes :** Souvent fermées, nécessitent des abonnements, et ne sont pas toujours adaptées aux bases de données locales ou à certaines cultures spécifiques (par exemple, l'intégration spécifique des maladies des oliviers de la région).

### 4. Mission
Notre mission est de concevoir et développer une solution technologique intelligente capable d'automatiser le processus d'identification des maladies des plantes. L'objectif est de fournir un diagnostic instantané, accessible et fiable (classification binaire : plante saine ou malade) à partir d'une simple photographie de la feuille.

### 5. Besoin de l’entreprise
Les acteurs du secteur agricole ont besoin d'un outil :
- **Accessible et intuitif :** Une interface web facile d'utilisation ne nécessitant pas de compétences techniques.
- **Rapide et robuste :** Un système capable de fonctionner avec de bonnes performances même avec des images prises dans des conditions d'éclairage variables.
- **Polyvalent :** Un modèle capable de prendre en charge une grande diversité de cultures (Tomate, Pomme de terre, Vigne, Olivier, Maïs, Poivron).

### 6. Solution proposée
Nous proposons de développer une **application web de bout en bout basée sur le Deep Learning (Intelligence Artificielle)**. L'application permet à l'utilisateur de télécharger la photo d'une feuille. En arrière-plan, l'image subit un pipeline de prétraitement avancé (CLAHE, correction Gamma) pour en améliorer la qualité, avant d'être analysée par un réseau de neurones convolutif développé de zéro (CNN from scratch). L'application restitue un diagnostic clair : "Feuille Saine" ou "Feuille Malade" accompagné d'un score de confiance.

### 7. Méthodologie de travail
Pour mener à bien ce projet, nous avons adopté une méthodologie agile permettant un développement itératif. L'équipe (ou le travail) s'est organisée en plusieurs pôles :
- **Pôle Data & Preprocessing :** Collecte de la base de données (PlantVillage, Zeytin), fusion, équilibrage strict (50% sains / 50% malades) et élaboration d'algorithmes de traitement d'images (OpenCV).
- **Pôle Modélisation IA :** Conception de l'architecture du CNN (`PlantCNN`), entraînement du modèle avec PyTorch, optimisation de la *loss function* et validation.
- **Pôle Développement Web :** Création de l'API avec Flask et réalisation de l'interface front-end pour connecter le modèle aux utilisateurs finaux.

### 8. Planification
1. **Semaine 1-2 :** Étude de l'état de l'art, définition des besoins et collecte des jeux de données.
2. **Semaine 3-4 :** Mise en place du pipeline de prétraitement des images, conception du réseau de neurones (`PlantCNN`).
3. **Semaine 5-6 :** Entraînement du modèle, validation, fine-tuning et sauvegarde du modèle final (`best_plant_cnn_scratch.pth`).
4. **Semaine 7-8 :** Développement de l'interface Web (Flask, HTML/CSS/JS) et intégration du modèle.
5. **Semaine 9 :** Phase de tests, correction de bugs et rédaction de ce rapport de projet.

---

## II. Analyse et conception

### 1. Présentation de l’UML

#### A. Diagramme de cas d’utilisation
**Acteur principal :** Agriculteur / Utilisateur de l'application
**Cas d'utilisation principaux :**
- **Importer une image :** L'utilisateur télécharge une photo de feuille depuis son ordinateur ou smartphone.
- **Consulter le diagnostic :** L'utilisateur visualise le résultat calculé par l'IA (Saine/Malade) ainsi que la probabilité de prédiction.
- **Naviguer sur l'application :** L'utilisateur peut accéder à la page "À propos" pour s'informer sur le fonctionnement du système.

#### B. Diagramme de classe
L'architecture logicielle de notre application est découpée en plusieurs classes et modules spécialisés. Voici les plus importants :

1. **Classe `PlantCNN` (Hérite de `torch.nn.Module`)**
   - *Rôle :* C'est le cœur de l'Intelligence Artificielle. Elle définit l'architecture du réseau de neurones convolutif chargé de la classification binaire.
   - *Attributs principaux :* `conv1`, `conv2`, `conv3`, `conv4`, `conv5` (représentant les blocs d'extraction de caractéristiques incluant Convolution, BatchNorm, ReLU et MaxPool), `global_avg_pool` et `classifier` (les couches denses pour la décision finale).
   - *Méthodes principales :* `forward(x)` (Définit le passage des tenseurs d'images à travers les différentes couches du réseau pour obtenir la prédiction).

2. **Classe `PlantPreprocessor`**
   - *Rôle :* Prépare, nettoie et améliore l'image avant l'inférence par le modèle.
   - *Attributs principaux :* `use_clahe`, `use_gamma`, `gamma` (paramètres de filtres), `clahe` (instance de filtre OpenCV).
   - *Méthodes principales :* 
     - `apply_clahe()` : Améliore le contraste local de la feuille.
     - `apply_gamma()` : Corrige la luminosité de l'image.
     - `apply_sharpen()` : Renforce la netteté des contours (utile pour mettre en évidence les taches de maladies).
     - `__call__(pil_image)` : Fonction déclencheuse qui exécute l'intégralité du pipeline sur l'image reçue.

#### C. Diagramme de séquence
**Définition :** Un diagramme de séquence montre l'ordre chronologique des messages échangés entre les différents objets du système.

**Scénario : "Prédiction de l'état d'une plante"**
1. L'**Utilisateur** charge une image sur l'**Interface Web** (Front-end) et clique sur le bouton d'analyse.
2. L'**Interface Web** envoie une requête HTTP `POST` contenant l'image au **Serveur Flask** (`app.py`).
3. Le **Serveur Flask** réceptionne l'image et la transmet à l'instance de la classe **`PlantPreprocessor`**.
4. Le **`PlantPreprocessor`** applique les divers filtres OpenCV et renvoie l'image optimisée au **Serveur Flask**.
5. Le **Serveur Flask** convertit l'image en tenseur mathématique et l'envoie au modèle d'IA **`PlantCNN`**.
6. **`PlantCNN`** traite le tenseur à travers ses couches de neurones, effectue la prédiction et retourne un score.
7. Le **Serveur Flask** convertit ce score en format JSON (Status, Label, Confidence) et l'envoie en réponse à l'**Interface Web**.
8. L'**Interface Web** met à jour l'affichage avec le résultat final pour l'**Utilisateur**.

---

## III. Réalisation

### 1. Technologie utilisée
Chaque technologie a été minutieusement choisie pour répondre aux besoins spécifiques du projet :

- **Python :** Langage de programmation principal. *Pourquoi ?* Car il est le standard absolu en Data Science et IA, possédant l'écosystème le plus riche en la matière.
- **PyTorch :** Framework de Deep Learning. *Pourquoi ?* Utilisé pour coder l'architecture `PlantCNN` et l'entraîner. Il a été préféré pour son graphe de calcul dynamique, sa lisibilité et sa flexibilité en recherche et développement.
- **OpenCV & PIL :** Bibliothèques de manipulation d'images. *Pourquoi ?* Indispensables pour le pipeline `PlantPreprocessor`. Ils ont permis d'appliquer des filtres complexes (CLAHE, Gamma) pour réduire les ombres, standardiser l'éclairage et augmenter les performances du modèle IA sur des données réelles.
- **Flask :** Micro-framework Web back-end. *Pourquoi ?* Choisi pour sa légèreté et sa rapidité de déploiement. Il est idéal pour encapsuler un modèle de Machine Learning dans une API REST en quelques lignes de code sans lourdeur inutile.
- **HTML / CSS / JavaScript :** Technologies front-end. *Pourquoi ?* Permettent de créer une interface utilisateur réactive (responsive) fonctionnant directement dans n'importe quel navigateur, sans avoir à installer d'application mobile.

### 2. Des captures d’écran de la solution
*(Note pour l'intégration finale : Vous devez coller ici les images de votre projet depuis votre PC)*

- **Capture 1 : Interface d'accueil** 
  *(L'écran principal de l'application où l'utilisateur est invité à uploader une photo)*
- **Capture 2 : Prédiction d'une feuille malade** 
  *(L'écran affichant une feuille infectée avec l'encadré indiquant "Feuille Malade" et le score de confiance, ex: 98.5%)*
- **Capture 3 : Prédiction d'une feuille saine** 
  *(L'écran affichant le résultat de prédiction sur une feuille de plante saine)*
- **Capture 4 : Évaluation du Modèle (Optionnel)** 
  *(Les graphiques générés comme `training_metrics.png` et `confusion_matrix.png` montrant les bonnes performances de l'IA)*
- **Capture 5 : Pipeline de traitement d'images (Optionnel)**
  *(L'image `preprocessing_visualization.png` démontrant l'amélioration visuelle apportée par CLAHE et le filtre de netteté)*
