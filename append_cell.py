import json

with open('modelai.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

new_cell = {
  "cell_type": "code",
  "execution_count": None,
  "metadata": {},
  "outputs": [],
  "source": [
    "# --- FIN DE L'ENTRAÎNEMENT ---\n",
    "# Exécutez cette cellule une fois l'entraînement terminé pour télécharger votre modèle :)\n",
    "import os\n",
    "from IPython.display import FileLink\n",
    "model_path = '/kaggle/working/best_resnet18_prep.pth'\n",
    "if os.path.exists(model_path):\n",
    "    display(FileLink(r'best_resnet18_prep.pth'))\n",
    "else:\n",
    "    print(\"Le modèle n\'a pas encore été généré. Veuillez relancer l\'entraînement.\")\n"
  ]
}

nb['cells'].append(new_cell)

with open('modelai.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
