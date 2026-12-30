# Architecture Visuelle du Modèle PlantCNN

Voici un diagramme que vous pouvez utiliser pour votre présentation. Il montre le flux des données de l'image d'entrée jusqu'à la prédiction finale.

```mermaid
graph TD
    Input["Image d'entrée (Feuille)"] --> B1

    subgraph Extracteur de Caractéristiques
    B1["Bloc 1 : 2x Conv(32) + BatchNorm + ReLU<br>MaxPool + Dropout(20%)"] --> B2
    B2["Bloc 2 : 2x Conv(64) + BatchNorm + ReLU<br>MaxPool + Dropout(30%)"] --> B3
    B3["Bloc 3 : 2x Conv(128) + BatchNorm + ReLU<br>MaxPool + Dropout(30%)"] --> B4
    B4["Bloc 4 : 2x Conv(256) + BatchNorm + ReLU<br>MaxPool + Dropout(40%)"] --> B5
    B5["Bloc 5 : 2x Conv(512) + BatchNorm + ReLU<br>MaxPool + Dropout(40%)"]
    end

    B5 --> GAP["Global Average Pooling<br>(Réduction de dimension)"]
    
    subgraph Classifieur Final
    GAP --> Flat["Flatten (Aplatissement)"]
    Flat --> FC1["Couche Dense (512 ➔ 256)<br>+ ReLU + BatchNorm + Dropout(50%)"]
    FC1 --> FC2["Couche de Sortie (256 ➔ 2)<br>Probabilités"]
    end

    FC2 --> Output["Résultat Final : Saine (0) ou Malade (1)"]

    style Input fill:#e1f5fe,stroke:#039be5,stroke-width:2px
    style Output fill:#e8f5e9,stroke:#43a047,stroke-width:2px
    style B1 fill:#fff3e0,stroke:#fb8c00
    style B2 fill:#fff3e0,stroke:#fb8c00
    style B3 fill:#fff3e0,stroke:#fb8c00
    style B4 fill:#fff3e0,stroke:#fb8c00
    style B5 fill:#fff3e0,stroke:#fb8c00
    style GAP fill:#f3e5f5,stroke:#8e24aa
    style FC1 fill:#e8eaf6,stroke:#3949ab
    style FC2 fill:#e8eaf6,stroke:#3949ab
```
