# Détection du paludisme par deep learning

Réseau de neurones convolutif (CNN) qui classe des images de cellules sanguines vues au microscope en deux catégories : **infectée** par le parasite du paludisme, ou **saine**.

Aujourd'hui, le diagnostic se fait souvent à l'œil, cellule par cellule. C'est lent et cela dépend de l'expertise de la personne. Ce projet montre qu'un CNN entraîné de zéro peut automatiser ce tri avec une précision élevée.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)

<!-- Ajoutez ici une capture, par exemple la matrice de confusion : ![Matrice de confusion](docs/confusion.png) -->

---

## Résultats

Évaluation sur **2 600 images de test** jamais vues pendant l'entraînement (1 300 par classe) :

| Classe | Précision | Rappel | F1-score |
|---|---|---|---|
| Infectée (`parasitized`) | 0,97 | 0,94 | 0,96 |
| Saine (`uninfected`) | 0,94 | 0,97 | 0,96 |

- **Accuracy : 95,6 %**, contre 50 % pour une prédiction au hasard (les classes sont équilibrées).
- **115 erreurs sur 2 600 images**, soit 4,4 % d'erreur.
- Le notebook se termine par une **analyse des erreurs**, avec l'affichage des images mal classées.

> **Contexte médical** : manquer une cellule infectée (faux négatif) coûte plus cher que de signaler à tort une cellule saine. Le rappel sur la classe « infectée » (94 %) est donc la métrique à surveiller en priorité.

---

## Données

- **Source** : jeu de données Malaria du NIH (National Library of Medicine), avec **27 558 images** de cellules segmentées.
- **Répartition** après création d'un jeu de validation (15 % du train) :

| Jeu | Infectées | Saines | Total |
|---|---|---|---|
| Entraînement | 10 608 | 10 608 | 21 216 |
| Validation | 1 871 | 1 871 | 3 742 |
| Test | 1 300 | 1 300 | 2 600 |

Les images **ne sont pas versionnées** (plusieurs centaines de Mo). Le notebook les télécharge et les prépare automatiquement (sections 2 et 5).

---

## Démarche

1. **Exploration** : comptage des images par classe, visualisation d'exemples, analyse des dimensions (les images font environ 120 à 150 pixels de côté, avec des tailles variables).
2. **Préparation** : redimensionnement en 130 × 130 et normalisation des pixels (division par 255).
3. **Augmentation de données**, sur le jeu d'entraînement uniquement : rotations, décalages, cisaillement, zoom et retournement horizontal. Les jeux de validation et de test ne sont pas modifiés, pour refléter les vraies données.
4. **Modèle** : CNN construit de zéro avec Keras.
   ```
   Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Conv2D(128) → MaxPool
   → Flatten → Dense(128) → Dropout(0,5) → Dense(1, sigmoïde)
   ```
   Il compte 3,3 millions de paramètres, avec la perte `binary_crossentropy` et l'optimiseur Adam.
5. **Entraînement** sur 8 époques, avec `EarlyStopping` (patience de 3, meilleurs poids restaurés) et `ModelCheckpoint` (sauvegarde du meilleur modèle selon la perte de validation).
6. **Évaluation** : accuracy, matrice de confusion, rapport de classification, puis analyse visuelle des erreurs.

---

## Structure du projet

```
.
├── CNN_Malaria.ipynb                    # Notebook complet
├── best_malaria_cnn_cell_images.keras   # Meilleur modèle entraîné
├── requirements.txt
├── cell_images/                         # Images d'origine (téléchargées, non versionnées)
└── cell_images_prepared/                # Train / val / test (générés, non versionnés)
```

---

## Installation

Prérequis : **Python 3.10**.

```bash
git clone <url-du-depot>
cd <nom-du-depot>

python3 -m venv venv
source venv/bin/activate          # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

Ouvrez ensuite `CNN_Malaria.ipynb` et exécutez les cellules dans l'ordre. Le téléchargement des images se fait dans le notebook.

### Prédire une seule image avec le modèle sauvegardé

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model("best_malaria_cnn_cell_images.keras")

img = image.load_img("ma_cellule.png", target_size=(130, 130))
x = np.expand_dims(image.img_to_array(img) / 255.0, axis=0)

prob = model.predict(x)[0][0]   # probabilité de la classe 1 (« uninfected »)
print("Saine" if prob >= 0.5 else "Infectée", f"(probabilité « saine » : {prob:.2f})")
```

---

## Limites et pistes d'amélioration

- **Transfer learning** : un modèle pré-entraîné sur ImageNet (MobileNetV2, EfficientNet…) pourrait améliorer les scores et accélérer l'entraînement. C'est la prochaine étape naturelle.
- **Seuil de décision** : le seuil est fixé à 0,5. L'abaisser pour la classe « infectée » augmenterait le rappel, ce qui est préférable en contexte médical, au prix de plus de fausses alertes.
- **Validation clinique** : les performances sont mesurées sur un jeu de données public. Un usage réel demanderait une validation sur des images issues d'autres laboratoires et d'autres microscopes.

---

## Auteur

**Seydina Mouhamed Ndao**, data scientist et data analyst à Dakar
Projet réalisé dans le cadre du module Computer Vision du Master Business Intelligence et Big Data (IAM, Dakar).
[LinkedIn](https://www.linkedin.com/in/seydina-mouhamed-ndao-421940297) · [GitHub](https://github.com/SeydinaMNdao-001)
