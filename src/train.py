
import os
import csv
import copy
import random
import numpy as np
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from src.model import LymphoCNN


# ==================================================
# 1. CONFIGURATION
# ==================================================

SEED = 42
IMAGE_SIZE = 96
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 0.001

TRAIN_DIR = "dataset/mini_pcam/train"
VAL_DIR = "dataset/mini_pcam/validation"

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "lympho_cnn.pth")

HISTORY_PATH = "results/historique_entrainement.csv"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs("results", exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 55)
print(" LYMPHODETECT AI - REENTRAINEMENT")
print("=" * 55)

print("Appareil :", DEVICE)
print("Résolution :", IMAGE_SIZE)
print("Batch size :", BATCH_SIZE)
print("Nombre d'époques :", EPOCHS)


# ==================================================
# 2. CONVERSION DES LABELS
# ==================================================

def convert_label(value):

    value = str(value).strip().lower()

    if value in ("1", "true", "tumoral", "tumor"):
        return 1

    if value in ("0", "false", "non tumoral",
                 "non-tumoral", "normal"):
        return 0

    raise ValueError(f"Label inconnu : {value}")


# ==================================================
# 3. TRANSFORMATIONS
# ==================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# ==================================================
# 4. DATASET PERSONNALISE
# ==================================================

class LymphoDataset(Dataset):

    def __init__(self, folder, transform=None):

        self.folder = folder
        self.transform = transform
        self.samples = []

        csv_path = os.path.join(folder, "labels.csv")

        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"Fichier introuvable : {csv_path}"
            )

        with open(
            csv_path,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            if not reader.fieldnames:
                raise ValueError("CSV vide ou invalide.")

            if "filename" not in reader.fieldnames:
                raise ValueError(
                    "Colonne filename absente du CSV."
                )

            if "label" not in reader.fieldnames:
                raise ValueError(
                    "Colonne label absente du CSV."
                )

            for row in reader:

                filename = row["filename"].strip()
                label = convert_label(row["label"])

                image_path = os.path.join(
                    folder,
                    filename
                )

                if not os.path.isfile(image_path):
                    raise FileNotFoundError(
                        f"Image introuvable : {image_path}"
                    )

                self.samples.append(
                    (image_path, label)
                )

        if len(self.samples) == 0:
            raise ValueError(
                f"Aucune image trouvée dans {folder}"
            )

        self.labels = [
            label for _, label in self.samples
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# ==================================================
# 5. CHARGEMENT DES DONNEES
# ==================================================

print("\nChargement des datasets...")

train_dataset = LymphoDataset(
    TRAIN_DIR,
    transform
)

val_dataset = LymphoDataset(
    VAL_DIR,
    transform
)

print("Images TRAIN :", len(train_dataset))
print("Images VALIDATION :", len(val_dataset))


# Vérification des effectifs attendus

if len(train_dataset) != 998:
    raise ValueError(
        "Le TRAIN doit contenir 998 images."
    )

if len(val_dataset) != 200:
    raise ValueError(
        "La VALIDATION doit contenir 200 images."
    )


# Répartition des classes

train_counts = {
    0: train_dataset.labels.count(0),
    1: train_dataset.labels.count(1)
}

val_counts = {
    0: val_dataset.labels.count(0),
    1: val_dataset.labels.count(1)
}

print("\nREPARTITION TRAIN")
print("Non tumorales :", train_counts[0])
print("Tumorales :", train_counts[1])

print("\nREPARTITION VALIDATION")
print("Non tumorales :", val_counts[0])
print("Tumorales :", val_counts[1])

if train_counts[0] == 0 or train_counts[1] == 0:
    raise ValueError("Une classe est absente du TRAIN.")

if val_counts[0] == 0 or val_counts[1] == 0:
    raise ValueError("Une classe est absente de VALIDATION.")


# ==================================================
# 6. DATALOADERS
# ==================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==================================================
# 7. INITIALISATION DU MODELE
# ==================================================

model = LymphoCNN(num_classes=2).to(DEVICE)

# Pondération des classes selon leur fréquence

total_train = len(train_dataset)

class_weights = torch.tensor([
    total_train / (2 * train_counts[0]),
    total_train / (2 * train_counts[1])
], dtype=torch.float32).to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nPoids des classes :", class_weights.tolist())
print("Modèle initialisé.")


# ==================================================
# 8. FONCTION D'ENTRAINEMENT / EVALUATION
# ==================================================

def run_epoch(model, loader, criterion, optimizer=None):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(images)

            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size

        predictions = torch.argmax(outputs, dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += batch_size

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


# ==================================================
# 9. BOUCLE D'ENTRAINEMENT
# ==================================================

best_val_loss = float("inf")
best_epoch = 0

history = []

print("\nDEBUT DE L'ENTRAINEMENT")

for epoch in range(EPOCHS):

    train_loss, train_acc = run_epoch(
        model,
        train_loader,
        criterion,
        optimizer
    )

    val_loss, val_acc = run_epoch(
        model,
        val_loader,
        criterion
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "val_loss": val_loss,
        "val_accuracy": val_acc
    })

    print("\n" + "-" * 45)
    print(f"EPOQUE {epoch + 1}/{EPOCHS}")
    print("-" * 45)

    print(f"Train Loss      : {train_loss:.4f}")
    print(f"Train Accuracy  : {train_acc:.4f}")
    print(f"Val Loss        : {val_loss:.4f}")
    print(f"Val Accuracy    : {val_acc:.4f}")

    # Sauvegarder le meilleur modèle
    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_epoch = epoch + 1

        checkpoint = {
            "model_state_dict": copy.deepcopy(
                model.state_dict()
            ),
            "image_size": IMAGE_SIZE,
            "classes": {
                0: "Non tumorale",
                1: "Tumorale"
            },
            "epoch": best_epoch,
            "val_loss": best_val_loss,
            "class_to_idx": {
                "Non tumorale": 0,
                "Tumorale": 1
            }
        }

        torch.save(checkpoint, MODEL_PATH)

        print("Nouveau meilleur modèle sauvegardé !")


# ==================================================
# 10. SAUVEGARDE DE L'HISTORIQUE
# ==================================================

with open(
    HISTORY_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy"
        ]
    )

    writer.writeheader()
    writer.writerows(history)


# ==================================================
# 11. RESULTATS
# ==================================================

print("\n" + "=" * 55)
print(" ENTRAINEMENT TERMINE")
print("=" * 55)

print("Meilleure époque :", best_epoch)
print("Meilleure validation loss :", round(best_val_loss, 4))
print("Modèle :", MODEL_PATH)
print("Historique :", HISTORY_PATH)

print("\nLymphoDetect AI : entraînement réussi.")
