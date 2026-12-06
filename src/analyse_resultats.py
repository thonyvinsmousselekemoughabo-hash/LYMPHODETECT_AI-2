
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve
)

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

CURRENT_FILE = RESULTS / "predictions_test.csv"
OUTPUT_COMPARISON = RESULTS / "comparaison_seuils.csv"
OUTPUT_ERRORS = RESULTS / "erreurs_test_seuil_029.csv"


# ==========================================
# CHARGEMENT DES PREDICTIONS
# ==========================================

if not CURRENT_FILE.exists():
    raise FileNotFoundError(
        f"Fichier introuvable : {CURRENT_FILE}"
    )

data = pd.read_csv(CURRENT_FILE)

required_columns = [
    "filename",
    "label_reel",
    "probabilite_tumorale"
]

for column in required_columns:
    if column not in data.columns:
        raise ValueError(
            f"Colonne manquante dans predictions_test.csv : {column}"
        )

y_true = data["label_reel"].astype(int).to_numpy()
y_prob = data["probabilite_tumorale"].astype(float).to_numpy()

if len(y_true) == 0:
    raise ValueError("Aucune prédiction trouvée.")

if not np.isfinite(y_prob).all():
    raise ValueError("Probabilités invalides détectées.")

if not set(np.unique(y_true)).issubset({0, 1}):
    raise ValueError("Les labels doivent être 0 ou 1.")


# ==========================================
# CALCUL DES METRIQUES
# ==========================================

def calculate_metrics(y_true, y_prob, threshold):

    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0
    )

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "sensitivity": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "specificity": specificity,
        "f1_score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


metrics_050 = calculate_metrics(y_true, y_prob, 0.50)
metrics_029 = calculate_metrics(y_true, y_prob, 0.29)

comparison = pd.DataFrame([
    metrics_050,
    metrics_029
])

comparison.to_csv(
    OUTPUT_COMPARISON,
    index=False
)


# ==========================================
# AFFICHAGE COMPARATIF
# ==========================================

print("\n" + "=" * 55)
print(" LYMPHODETECT AI - COMPARAISON DES SEUILS")
print("=" * 55)

print(comparison.to_string(index=False))

auc = roc_auc_score(y_true, y_prob)
ap = average_precision_score(y_true, y_prob)

print(f"\nROC-AUC : {auc:.4f}")
print(f"Average Precision : {ap:.4f}")


# ==========================================
# IDENTIFICATION DES ERREURS
# ==========================================

y_pred_029 = (y_prob >= 0.29).astype(int)

errors = data.copy()
errors["prediction_seuil_029"] = y_pred_029

errors["type_erreur"] = np.where(
    (y_true == 1) & (y_pred_029 == 0),
    "Faux negatif",
    np.where(
        (y_true == 0) & (y_pred_029 == 1),
        "Faux positif",
        "Correct"
    )
)

errors_only = errors[
    errors["type_erreur"] != "Correct"
].copy()

errors_only.to_csv(
    OUTPUT_ERRORS,
    index=False
)

print("\nANALYSE DES ERREURS - SEUIL 0.29")
print("----------------------------------------")
print(
    errors["type_erreur"].value_counts().to_string()
)


# ==========================================
# COURBE ROC
# ==========================================

fpr, tpr, thresholds_roc = roc_curve(
    y_true,
    y_prob
)

plt.figure(figsize=(7, 6))

plt.plot(
    fpr,
    tpr,
    label=f"LYMPHODETECT AI (AUC = {auc:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Classification aléatoire"
)

plt.xlabel("Taux de faux positifs")
plt.ylabel("Sensibilité")
plt.title("Courbe ROC - LYMPHODETECT AI")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS / "courbe_ROC_test_finale.png",
    dpi=300
)

plt.close()


# ==========================================
# COURBE PRECISION-RAPPEL
# ==========================================

precision_values, recall_values, thresholds_pr = (
    precision_recall_curve(y_true, y_prob)
)

plt.figure(figsize=(7, 6))

plt.plot(
    recall_values,
    precision_values,
    label=f"Average Precision = {ap:.3f}"
)

plt.xlabel("Sensibilité (Recall)")
plt.ylabel("Précision")
plt.title("Courbe précision-rappel - LYMPHODETECT AI")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS / "courbe_precision_rappel_finale.png",
    dpi=300
)

plt.close()


# ==========================================
# MATRICES DE CONFUSION
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, threshold, title in [
    (axes[0], 0.50, "Seuil 0.50"),
    (axes[1], 0.29, "Seuil 0.29")
]:

    prediction = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(
        y_true,
        prediction,
        labels=[0, 1]
    )

    ax.imshow(cm, cmap="Blues")

    ax.set_title(title)
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Valeur réelle")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Non tumorale", "Tumorale"])
    ax.set_yticklabels(["Non tumorale", "Tumorale"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=13
            )

plt.suptitle("Comparaison des matrices de confusion")
plt.tight_layout()

plt.savefig(
    RESULTS / "comparaison_matrices_confusion.png",
    dpi=300
)

plt.close()


# ==========================================
# FIN
# ==========================================

print("\n" + "=" * 55)
print(" ANALYSE TERMINEE")
print("=" * 55)

print("\nFichiers générés :")
print("- comparaison_seuils.csv")
print("- erreurs_test_seuil_029.csv")
print("- courbe_ROC_test_finale.png")
print("- courbe_precision_rappel_finale.png")
print("- comparaison_matrices_confusion.png")

print("\nDossier :", RESULTS)
