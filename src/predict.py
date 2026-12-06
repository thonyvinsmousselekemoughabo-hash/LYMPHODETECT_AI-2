
from pathlib import Path
import argparse

import numpy as np
import torch
from PIL import Image

from src.model import LymphoCNN


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "lympho_cnn.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = LymphoCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    image_size = checkpoint.get("image_size", 96)

    return model, image_size


def preprocess_image(image_path, image_size):

    image = Image.open(image_path).convert("RGB")
    image = image.resize((image_size, image_size))

    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    array = np.transpose(array, (2, 0, 1))

    tensor = torch.from_numpy(
        np.ascontiguousarray(array)
    ).unsqueeze(0)

    return tensor


def predict(image_path):

    model, image_size = load_model()

    image_tensor = preprocess_image(
        image_path,
        image_size
    ).to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    predicted_class = int(torch.argmax(probabilities).item())

    classes = {
        0: "Non tumoral",
        1: "Tumoral"
    }

    result = {
        "classe": classes[predicted_class],
        "probabilite_non_tumorale": float(probabilities[0]),
        "probabilite_tumorale": float(probabilities[1]),
        "appareil": str(DEVICE)
    }

    return result


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Prédiction histologique LymphoDetect AI"
    )

    parser.add_argument(
        "image",
        help="Chemin de l'image histologique à analyser"
    )

    args = parser.parse_args()

    try:
        result = predict(args.image)

        print("\n===== LYMPHODETECT AI =====")
        print("Classe prédite :", result["classe"])
        print(
            "Probabilité non tumorale :",
            f'{result["probabilite_non_tumorale"] * 100:.2f}%'
        )
        print(
            "Probabilité tumorale :",
            f'{result["probabilite_tumorale"] * 100:.2f}%'
        )
        print("Appareil :", result["appareil"])

        print(
            "\nAttention : résultat expérimental, "
            "non destiné au diagnostic médical."
        )

    except Exception as error:
        print("Erreur :", error)
