
import os
import csv
import matplotlib.pyplot as plt

HISTORY_PATH = "results/historique_entrainement.csv"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)

epochs = []
train_loss = []
val_loss = []
train_accuracy = []
val_accuracy = []

with open(HISTORY_PATH, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        epochs.append(int(row["epoch"]))
        train_loss.append(float(row["train_loss"]))
        val_loss.append(float(row["val_loss"]))
        train_accuracy.append(float(row["train_accuracy"]) * 100)
        val_accuracy.append(float(row["val_accuracy"]) * 100)

# Courbe des pertes
plt.figure(figsize=(9, 5))

plt.plot(epochs, train_loss, marker="o", label="Train Loss")
plt.plot(epochs, val_loss, marker="o", label="Validation Loss")

plt.xlabel("Époques")
plt.ylabel("Loss")
plt.title("Évolution de la perte pendant l'entraînement")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(
    os.path.join(RESULTS_DIR, "courbe_loss.png"),
    dpi=300
)
plt.close()

# Courbe des accuracies
plt.figure(figsize=(9, 5))

plt.plot(
    epochs,
    train_accuracy,
    marker="o",
    label="Train Accuracy"
)

plt.plot(
    epochs,
    val_accuracy,
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Époques")
plt.ylabel("Accuracy (%)")
plt.title("Évolution de l'accuracy pendant l'entraînement")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(
    os.path.join(RESULTS_DIR, "courbe_accuracy.png"),
    dpi=300
)
plt.close()

print("Courbes générées avec succès.")
print("Fichiers :")
print(" - results/courbe_loss.png")
print(" - results/courbe_accuracy.png")
