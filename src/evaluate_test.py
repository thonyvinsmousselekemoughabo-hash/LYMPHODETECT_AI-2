
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    classification_report
)

import matplotlib.pyplot as plt

from src.model import LymphoCNN


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

TEST_DIR = ROOT / "dataset" / "mini_pcam" / "test"
MODEL_PATH = ROOT / "models" / "lympho_cnn.pth"
THRESHOLD_PATH = ROOT / "results" / "seuil_optimal.txt"
RESULTS_DIR = ROOT / "results"

DEVICE = torch.device("cpu")
BATCH_SIZE = 16


# ==========================================
# LECTURE DES LABELS
# ==========================================

def convert_label(value):
    value = str(value).strip().lower()

    if value in ["1", "true", "tumoral", "tumor"]:
        return 1

    if value in ["0", "false", "non_tumoral", "non-tumoral", "normal"]:
        return 0

    raise ValueError(f"Label inconnu : {value}")


# ==========================================
# DATASET TEST
# ==========================================

class TestDataset(Dataset):

    def __init__(self, folder, transform=None):

        self.folder = Path(folder)
        self.transform = transform
        self.samples = []

        csv_path = self.folder / "labels.csv"

        with open(csv_path, "r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)

            for row in reader:
                filename = row["filename"]
                label = convert_label(row["label"])

                image_path = self.folder / filename

                if not image_path.exists():
                    raise FileNotFoundError(image_path)

                self.samples.append((image_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label, image_path.name


# ==========================================
# CHARGEMENT DU MODELE
# ==========================================

def main():

    RESULTS_DIR.mkdir(exist_ok=True)

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Modèle introuvable.")

    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError("Fichier du seuil optimal introuvable.")

    threshold = float(THRESHOLD_PATH.read_text().strip())

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    image_size = checkpoint.get("image_size", 96)

    model = LymphoCNN(num_classes=2)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        )
    ])

    dataset = TestDataset(TEST_DIR, transform)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # ======================================
    # PREDICTIONS
    # ======================================

    y_true = []
    y_prob = []
    filenames = []

    with torch.no_grad():

        for images, labels, names in loader:

            images = images.to(DEVICE)

            outputs = model(images)

            probabilities = F.softmax(outputs, dim=1)

            tumor_probabilities = probabilities[:, 1]

            y_true.extend(labels.numpy().tolist())
            y_prob.extend(tumor_probabilities.cpu().numpy().tolist())
            filenames.extend(names)

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    # Seuil sélectionné sur validation
    y_pred = (y_prob >= threshold).astype(int)

    # ======================================
    # METRIQUES
    # ======================================

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    sensitivity = recall_score(
        y_true, y_pred, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    auc = roc_auc_score(y_true, y_prob)

    ap = average_precision_score(y_true, y_prob)

    # ======================================
    # AFFICHAGE
    # ======================================

    print("\n" + "=" * 55)
    print(" LYMPHODETECT AI - EVALUATION FINALE TEST")
    print("=" * 55)

    print(f"Appareil             : {DEVICE}")
    print(f"Seuil utilise        : {threshold:.2f}")
    print(f"Nombre d'images      : {len(y_true)}")

    print("\nMATRICE DE CONFUSION")
    print(cm)

    print("\nDETAILS")
    print(f"Vrais negatifs (TN)  : {tn}")
    print(f"Faux positifs (FP)   : {fp}")
    print(f"Faux negatifs (FN)   : {fn}")
    print(f"Vrais positifs (TP)  : {tp}")

    print("\nMETRIQUES")
    print(f"Accuracy             : {accuracy:.4f}")
    print(f"Precision            : {precision:.4f}")
    print(f"Sensibilite          : {sensitivity:.4f}")
    print(f"Specificite          : {specificity:.4f}")
    print(f"F1-score             : {f1:.4f}")
    print(f"ROC-AUC              : {auc:.4f}")
    print(f"Average Precision    : {ap:.4f}")

    print("\nRAPPORT DE CLASSIFICATION")
    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Non tumorale", "Tumorale"],
        zero_division=0
    ))

    # ======================================
    # SAUVEGARDE DES PREDICTIONS
    # ======================================

    predictions = pd.DataFrame({
        "filename": filenames,
        "label_reel": y_true,
        "probabilite_tumorale": y_prob,
        "prediction": y_pred,
        "seuil": threshold
    })

    predictions.to_csv(
        RESULTS_DIR / "predictions_test.csv",
        index=False
    )

    metrics = pd.DataFrame([{
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1_score": f1,
        "roc_auc": auc,
        "average_precision": ap,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }])

    metrics.to_csv(
        RESULTS_DIR / "metriques_test.csv",
        index=False
    )

    # ======================================
    # MATRICE DE CONFUSION
    # ======================================

    plt.figure(figsize=(6, 5))

    plt.imshow(cm, cmap="Blues")
    plt.title(f"Matrice de confusion - Seuil {threshold:.2f}")
    plt.xlabel("Prediction")
    plt.ylabel("Valeur reelle")

    plt.xticks([0, 1], ["Non tumorale", "Tumorale"])
    plt.yticks([0, 1], ["Non tumorale", "Tumorale"])

    for i in range(2):
        for j in range(2):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center",
                color="black",
                fontsize=13
            )

    plt.tight_layout()
    plt.savefig(
        RESULTS_DIR / "matrice_confusion_test.png",
        dpi=300
    )
    plt.close()

    print("\nResultats sauvegardes dans :", RESULTS_DIR)
    print("\nEVALUATION TERMINEE.")


if __name__ == "__main__":
    main()
