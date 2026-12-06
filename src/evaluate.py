
"""
Evaluation experimentale de LymphoDetect AI.
Les resultats sont calcules sur le jeu VALIDATION.
"""

from pathlib import Path
import csv

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

from src.model import LymphoCNN


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset" / "mini_pcam" / "validation"
MODEL_PATH = ROOT / "models" / "lympho_cnn.pth"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = 96
BATCH_SIZE = 16

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# DATASET
# ==========================================

class ValidationDataset(Dataset):

    def __init__(self):

        labels_file = DATA_DIR / "labels.csv"

        if not labels_file.exists():
            raise FileNotFoundError(labels_file)

        self.samples = []

        with open(
            labels_file,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.reader(file)

            for row in reader:

                if len(row) < 2:
                    continue

                if row[0].lower() == "filename":
                    continue

                try:
                    label = int(row[1])
                except ValueError:
                    continue

                if label not in [0, 1]:
                    continue

                image_path = DATA_DIR / row[0]

                if image_path.exists():
                    self.samples.append((image_path, label))

        if not self.samples:
            raise ValueError("Aucune image valide.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        path, label = self.samples[index]

        image = Image.open(path).convert("RGB")
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE))

        array = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        array = (array - 0.5) / 0.5
        array = np.transpose(array, (2, 0, 1))

        tensor = torch.from_numpy(
            np.ascontiguousarray(array)
        )

        return tensor, label, path.name


# ==========================================
# CHARGEMENT DU MODELE
# ==========================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = LymphoCNN()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model


# ==========================================
# EVALUATION
# ==========================================

def main():

    print("\n================================")
    print(" LYMPHODETECT AI - EVALUATION")
    print("================================")

    print("Appareil :", DEVICE)

    dataset = ValidationDataset()

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = load_model()

    y_true = []
    y_pred = []
    y_scores = []
    filenames = []

    with torch.no_grad():

        for images, labels, names in loader:

            images = images.to(DEVICE)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            y_true.extend(labels.numpy().tolist())
            y_pred.extend(predictions.cpu().numpy().tolist())
            y_scores.extend(
                probabilities[:, 1].cpu().numpy().tolist()
            )
            filenames.extend(list(names))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_scores = np.array(y_scores)

    # ======================================
    # METRIQUES
    # ======================================

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0
    )

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    sensitivity = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    auc = roc_auc_score(y_true, y_scores)

    average_precision = average_precision_score(
        y_true,
        y_scores
    )

    print("\nMATRICE DE CONFUSION")
    print(cm)

    print("\nMETRIQUES")
    print(f"Accuracy      : {accuracy:.4f}")
    print(f"Precision     : {precision:.4f}")
    print(f"Sensibilite   : {sensitivity:.4f}")
    print(f"Specificite   : {specificity:.4f}")
    print(f"F1-score      : {f1:.4f}")
    print(f"ROC-AUC       : {auc:.4f}")
    print(f"Average Precision : {average_precision:.4f}")

    print("\nRAPPORT DE CLASSIFICATION")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=[
                "Non tumorale",
                "Tumorale"
            ],
            zero_division=0
        )
    )

    # ======================================
    # EXPORT DES PREDICTIONS
    # ======================================

    predictions_df = pd.DataFrame({
        "image": filenames,
        "label_reelle": y_true,
        "classe_predite": y_pred,
        "score_tumoral": y_scores
    })

    predictions_df.to_csv(
        RESULTS_DIR / "predictions_validation.csv",
        index=False
    )

    # ======================================
    # MATRICE DE CONFUSION
    # ======================================

    plt.figure(figsize=(6, 5))

    plt.imshow(cm, cmap="Blues")
    plt.title("Matrice de confusion")
    plt.colorbar()

    plt.xticks(
        [0, 1],
        ["Non tumorale", "Tumorale"]
    )

    plt.yticks(
        [0, 1],
        ["Non tumorale", "Tumorale"]
    )

    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")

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
        RESULTS_DIR / "matrice_confusion.png",
        dpi=200
    )

    plt.close()

    # ======================================
    # COURBE ROC
    # ======================================

    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_scores
    )

    plt.figure(figsize=(7, 5))

    plt.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {auc:.3f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Classification aléatoire"
    )

    plt.xlabel("Taux de faux positifs")
    plt.ylabel("Sensibilité")
    plt.title("Courbe ROC")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "courbe_ROC.png",
        dpi=200
    )

    plt.close()

    # ======================================
    # COURBE PRECISION-RAPPEL
    # ======================================

    precision_values, recall_values, _ = (
        precision_recall_curve(
            y_true,
            y_scores
        )
    )

    plt.figure(figsize=(7, 5))

    plt.plot(
        recall_values,
        precision_values,
        label=f"AP = {average_precision:.3f}"
    )

    plt.xlabel("Rappel (sensibilité)")
    plt.ylabel("Précision")
    plt.title("Courbe précision-rappel")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "courbe_precision_rappel.png",
        dpi=200
    )

    plt.close()

    # ======================================
    # EXPORT DES METRIQUES
    # ======================================

    metrics = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Sensibilite": sensitivity,
        "Specificite": specificity,
        "F1_score": f1,
        "ROC_AUC": auc,
        "Average_Precision": average_precision
    }

    pd.DataFrame(
        list(metrics.items()),
        columns=["Metrique", "Valeur"]
    ).to_csv(
        RESULTS_DIR / "metriques.csv",
        index=False
    )

    print("\nFichiers enregistrés dans :", RESULTS_DIR)
    print("Evaluation terminee.")


if __name__ == "__main__":
    main()
