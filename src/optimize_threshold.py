
import os
import csv
import torch
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from torch.utils.data import DataLoader

from src.train import LymphoDataset
from src.model import LymphoCNN


# ==========================================
# CONFIGURATION
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = "models/lympho_cnn.pth"
VAL_DIR = "dataset/mini_pcam/validation"

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

BATCH_SIZE = 16
IMAGE_SIZE = 96

print("=" * 55)
print(" LYMPHODETECT AI - OPTIMISATION DU SEUIL")
print("=" * 55)

# ==========================================
# CHARGEMENT DU DATASET
# ==========================================

dataset = LymphoDataset(
    VAL_DIR,
    transform=None
)

# Reprendre les transformations identiques à l'entraînement
from torchvision import transforms

dataset.transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ==========================================
# CHARGEMENT DU MODELE
# ==========================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = LymphoCNN(num_classes=2).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Modèle chargé.")
print("Images de validation :", len(dataset))

# ==========================================
# CALCUL DES PROBABILITES
# ==========================================

all_labels = []
all_probabilities = []

with torch.no_grad():

    for images, labels in loader:

        images = images.to(DEVICE)

        outputs = model(images)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[:, 1]

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

        all_labels.extend(labels.numpy())

y_true = np.array(all_labels)
y_prob = np.array(all_probabilities)

# ==========================================
# ANALYSE DES SEUILS
# ==========================================

thresholds = np.arange(
    0.10,
    0.91,
    0.01
)

results = []

for threshold in thresholds:

    y_pred = (
        y_prob >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    sensitivity = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    specificity = tn / (tn + fp)

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    youden = sensitivity + specificity - 1

    results.append({
        "threshold": round(float(threshold), 2),
        "accuracy": accuracy,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1_score": f1,
        "youden_index": youden,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    })

# ==========================================
# SELECTION DU SEUIL
# ==========================================

# Critère explicite :
# Sensibilité minimale de 85 %
# Parmi les seuils qui satisfont cette contrainte,
# sélectionner celui ayant le meilleur indice de Youden.

eligible = [
    row for row in results
    if row["sensitivity"] >= 0.85
]

if eligible:

    best = max(
        eligible,
        key=lambda row: row["youden_index"]
    )

    print("\nCritère : sensibilité minimale de 85 %")

else:

    # Si aucun seuil ne satisfait la contrainte,
    # retenir celui qui maximise l'indice de Youden.
    best = max(
        results,
        key=lambda row: row["youden_index"]
    )

    print("\nATTENTION : aucun seuil n'atteint 85 % de sensibilité.")
    print("Seuil de meilleur indice de Youden sélectionné.")

# ==========================================
# SAUVEGARDE
# ==========================================

csv_path = os.path.join(
    RESULTS_DIR,
    "analyse_seuils_validation.csv"
)

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

# Sauvegarder le seuil choisi
threshold_path = os.path.join(
    RESULTS_DIR,
    "seuil_optimal.txt"
)

with open(
    threshold_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(str(best["threshold"]))

# ==========================================
# AFFICHAGE
# ==========================================

print("\n" + "=" * 55)
print(" SEUIL SELECTIONNE SUR VALIDATION")
print("=" * 55)

for key, value in best.items():
    print(f"{key:20s}: {value}")

print("\nROC-AUC validation :", round(
    roc_auc_score(y_true, y_prob), 4
))

print("\nFichiers générés :")
print(csv_path)
print(threshold_path)

print("\nOptimisation terminée.")
