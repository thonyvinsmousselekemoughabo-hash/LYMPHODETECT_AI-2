
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

from src.model import LymphoCNN


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

TEST_DIR = ROOT / "dataset" / "mini_pcam" / "test"
MODEL_PATH = ROOT / "models" / "lympho_cnn.pth"
PREDICTIONS_PATH = ROOT / "results" / "predictions_test.csv"

OUTPUT_DIR = ROOT / "results" / "gradcam"

DEVICE = torch.device("cpu")
THRESHOLD = 0.29


# ==========================================
# PREPROCESSING
# ==========================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

image_size = checkpoint.get("image_size", 96)

transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# ==========================================
# CHARGEMENT DU MODELE
# ==========================================

model = LymphoCNN(num_classes=2)

model.load_state_dict(checkpoint["model_state_dict"])

model.to(DEVICE)
model.eval()

# Dernière couche convolutionnelle
target_layer = model.features[8]

activations = {}
gradients = {}


# ==========================================
# CAPTURE DES ACTIVATIONS
# ==========================================

def forward_hook(module, inputs, output):

    activations["value"] = output

    output.register_hook(
        lambda grad: gradients.update({"value": grad})
    )


hook_handle = target_layer.register_forward_hook(
    forward_hook
)


# ==========================================
# CALCUL GRAD-CAM
# ==========================================

def generate_gradcam(image_tensor, class_index):

    model.zero_grad()

    input_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    output = model(input_tensor)

    score = output[0, class_index]

    score.backward()

    feature_maps = activations["value"]
    grads = gradients["value"]

    # Moyenne des gradients sur les dimensions spatiales
    weights = grads.mean(dim=(2, 3), keepdim=True)

    # Combinaison pondérée des cartes d'activation
    cam = (weights * feature_maps).sum(dim=1)

    cam = F.relu(cam)

    # Normalisation entre 0 et 1
    cam = cam[0]

    cam_min = cam.min()
    cam_max = cam.max()

    cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

    # Agrandissement à la taille de l'image
    cam = F.interpolate(
        cam.unsqueeze(0).unsqueeze(0),
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False
    )

    return cam[0, 0].detach().cpu().numpy()


# ==========================================
# SELECTION DES EXEMPLES
# ==========================================

def select_examples(data):

    data = data.copy()

    data["label_reel"] = data["label_reel"].astype(int)
    data["prediction"] = data["prediction"].astype(int)

    examples = {}

    categories = {
        "TP": (1, 1),
        "TN": (0, 0),
        "FP": (0, 1),
        "FN": (1, 0)
    }

    for name, (real, predicted) in categories.items():

        subset = data[
            (data["label_reel"] == real) &
            (data["prediction"] == predicted)
        ].copy()

        if subset.empty:
            print(f"Aucun exemple disponible pour {name}")
            continue

        if name == "TP":
            selected = subset.sort_values(
                "probabilite_tumorale",
                ascending=False
            ).iloc[0]

        elif name == "TN":
            selected = subset.sort_values(
                "probabilite_tumorale",
                ascending=True
            ).iloc[0]

        elif name == "FP":
            selected = subset.sort_values(
                "probabilite_tumorale",
                ascending=False
            ).iloc[0]

        else:
            selected = subset.sort_values(
                "probabilite_tumorale",
                ascending=True
            ).iloc[0]

        examples[name] = selected

    return examples


# ==========================================
# GENERATION DES VISUALISATIONS
# ==========================================

def create_visualization(name, row):

    filename = row["filename"]

    real_label = int(row["label_reel"])
    predicted_label = int(row["prediction"])

    probability = float(row["probabilite_tumorale"])

    image_path = TEST_DIR / filename

    if not image_path.exists():
        print(f"Image introuvable : {image_path}")
        return

    original = Image.open(image_path).convert("RGB")

    resized = original.resize(
        (image_size, image_size)
    )

    image_tensor = transform(original)

    # Expliquer la classe prédite
    cam = generate_gradcam(
        image_tensor,
        predicted_label
    )

    original_array = np.array(resized)

    # Affichage
    fig, axes = plt.subplots(
        1, 3,
        figsize=(13, 4)
    )

    axes[0].imshow(original_array)
    axes[0].set_title("Image originale")
    axes[0].axis("off")

    axes[1].imshow(cam, cmap="jet", vmin=0, vmax=1)
    axes[1].set_title("Carte Grad-CAM")
    axes[1].axis("off")

    axes[2].imshow(original_array)
    axes[2].imshow(
        cam,
        cmap="jet",
        alpha=0.40,
        vmin=0,
        vmax=1
    )

    axes[2].set_title("Superposition Grad-CAM")
    axes[2].axis("off")

    real_text = (
        "Tumorale" if real_label == 1
        else "Non tumorale"
    )

    predicted_text = (
        "Tumorale" if predicted_label == 1
        else "Non tumorale"
    )

    fig.suptitle(
        f"{name} | Réel : {real_text} | "
        f"Prédit : {predicted_text} | "
        f"P(tumorale) : {probability:.3f}",
        fontsize=11
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / f"gradcam_{name}.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Image sauvegardée : {output_path}")


# ==========================================
# PROGRAMME PRINCIPAL
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            "Fichier predictions_test.csv introuvable."
        )

    data = pd.read_csv(PREDICTIONS_PATH)

    required = [
        "filename",
        "label_reel",
        "prediction",
        "probabilite_tumorale"
    ]

    for column in required:
        if column not in data.columns:
            raise ValueError(
                f"Colonne manquante : {column}"
            )

    print("\n" + "=" * 55)
    print(" LYMPHODETECT AI - ANALYSE GRAD-CAM")
    print("=" * 55)

    print(f"Nombre d'images : {len(data)}")
    print(f"Seuil utilisé : {THRESHOLD}")

    examples = select_examples(data)

    for name, row in examples.items():

        print(f"\nExemple : {name}")
        print(f"Image : {row['filename']}")
        print(
            f"Probabilité tumorale : "
            f"{row['probabilite_tumorale']:.4f}"
        )

        create_visualization(name, row)

    hook_handle.remove()

    print("\n" + "=" * 55)
    print(" ANALYSE GRAD-CAM TERMINEE")
    print("=" * 55)

    print("Dossier :", OUTPUT_DIR)


if __name__ == "__main__":
    main()
