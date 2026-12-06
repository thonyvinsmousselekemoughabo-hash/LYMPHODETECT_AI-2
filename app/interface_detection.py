
from pathlib import Path
import sys

import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import LymphoCNN


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = ROOT / "models" / "lympho_cnn.pth"
THRESHOLD_PATH = ROOT / "results" / "seuil_optimal.txt"

DEVICE = torch.device("cpu")


# ==========================================
# CHARGEMENT DU MODELE
# ==========================================

@st.cache_resource
def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    image_size = checkpoint.get("image_size", 96)

    model = LymphoCNN(num_classes=2)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model, image_size


def load_threshold():

    if THRESHOLD_PATH.exists():
        threshold = float(
            THRESHOLD_PATH.read_text().strip()
        )
    else:
        threshold = 0.29

    if not 0 <= threshold <= 1:
        raise ValueError("Seuil invalide.")

    return threshold


# ==========================================
# PREPROCESSING
# ==========================================

def preprocess_image(image, image_size):

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        )
    ])

    return transform(image).unsqueeze(0)


# ==========================================
# CLASSIFICATION
# ==========================================

def predict_image(model, image, image_size, threshold):

    tensor = preprocess_image(image, image_size)

    with torch.no_grad():

        outputs = model(tensor.to(DEVICE))

        probabilities = F.softmax(outputs, dim=1)

        probability_tumor = probabilities[0, 1].item()

    prediction = int(probability_tumor >= threshold)

    return prediction, probability_tumor


# ==========================================
# GENERATION GRAD-CAM
# ==========================================

def generate_gradcam(model, image, image_size, class_index):

    activations = {}
    gradients = {}

    target_layer = model.features[8]

    def forward_hook(module, inputs, output):

        activations["value"] = output

        output.register_hook(
            lambda grad: gradients.update({"value": grad})
        )

    hook = target_layer.register_forward_hook(forward_hook)

    try:

        tensor = preprocess_image(image, image_size).to(DEVICE)

        model.zero_grad()

        with torch.enable_grad():

            outputs = model(tensor)

            score = outputs[0, class_index]

            score.backward()

        feature_maps = activations["value"]
        grads = gradients["value"]

        weights = grads.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (weights * feature_maps).sum(dim=1)

        cam = F.relu(cam)[0]

        cam = (
            cam - cam.min()
        ) / (
            cam.max() - cam.min() + 1e-8
        )

        cam = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False
        )

        cam = cam[0, 0].detach().cpu().numpy()

        # Conversion de la carte en image couleur
        heatmap = plt.get_cmap("jet")(cam)[:, :, :3]

        original = image.resize(
            (image_size, image_size)
        )

        original_array = (
            np.asarray(original).astype(np.float32) / 255.0
        )

        overlay = (
            0.55 * original_array +
            0.45 * heatmap
        )

        overlay = np.clip(
            overlay * 255,
            0,
            255
        ).astype(np.uint8)

        return (
            Image.fromarray((heatmap * 255).astype(np.uint8)),
            Image.fromarray(overlay)
        )

    finally:
        hook.remove()
        model.zero_grad()


# ==========================================
# INTERFACE
# ==========================================

st.set_page_config(
    page_title="LYMPHODETECT AI",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 LYMPHODETECT AI")

st.subheader(
    "Classification expérimentale de patches histologiques par CNN"
)

st.info(
    "Prototype de recherche biomédicale. "
    "Ce système ne constitue pas un dispositif médical validé "
    "et ne remplace pas l'interprétation d'un anatomopathologiste."
)

st.divider()


# ==========================================
# CHARGEMENT DU MODELE
# ==========================================

try:

    model, image_size = load_model()
    threshold = load_threshold()

    st.success("Modèle CNN chargé avec succès.")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Résolution",
        f"{image_size} × {image_size}"
    )

    col2.metric(
        "Seuil",
        f"{threshold:.2f}"
    )

    col3.metric(
        "Appareil",
        "CPU"
    )

except Exception as error:

    st.error(f"Erreur de chargement : {error}")
    st.stop()


st.divider()


# ==========================================
# IMPORTATION IMAGE
# ==========================================

st.header("1. Importer un patch histologique")

uploaded_file = st.file_uploader(
    "Choisir une image PNG ou JPG",
    type=["png", "jpg", "jpeg"]
)


if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                image,
                caption="Image originale",
                use_container_width=True
            )

        with col2:

            st.image(
                image.resize((image_size, image_size)),
                caption="Image préparée pour le CNN",
                use_container_width=True
            )

        st.caption(
            f"Dimensions originales : {image.size[0]} × {image.size[1]}"
        )

        st.divider()

        # ==================================
        # ANALYSE
        # ==================================

        st.header("2. Analyse et explicabilité")

        if st.button(
            "Lancer la détection et Grad-CAM",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Classification en cours..."):

                prediction, probability = predict_image(
                    model,
                    image,
                    image_size,
                    threshold
                )

            st.header("3. Résultat de classification")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Probabilité tumorale",
                    f"{probability * 100:.2f} %"
                )

            with col2:

                if prediction == 1:

                    st.error("CLASSE PRÉDITE : TUMORALE")

                else:

                    st.success("CLASSE PRÉDITE : NON TUMORALE")

            st.progress(
                float(np.clip(probability, 0, 1))
            )

            st.caption(
                f"Seuil de décision : {threshold:.2f}"
            )

            # ==================================
            # GRAD-CAM
            # ==================================

            st.divider()

            st.header("4. Visualisation Grad-CAM")

            class_index = prediction

            with st.spinner("Génération de la carte thermique..."):

                heatmap, overlay = generate_gradcam(
                    model,
                    image,
                    image_size,
                    class_index
                )

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    heatmap,
                    caption="Carte thermique Grad-CAM",
                    use_container_width=True
                )

            with col2:

                st.image(
                    overlay,
                    caption="Superposition sur le patch histologique",
                    use_container_width=True
                )

            st.caption(
                "Les zones de forte activation indiquent les régions "
                "qui contribuent davantage à la classe expliquée. "
                "Elles ne représentent pas une segmentation tumorale."
            )

    except Exception as error:

        st.error(f"Erreur pendant l'analyse : {error}")

else:

    st.warning(
        "Importez une image histologique pour commencer."
    )


# ==========================================
# PIED DE PAGE
# ==========================================

st.divider()

st.caption(
    "LYMPHODETECT AI | Projet de fin d'études "
    "| Classification expérimentale par CNN"
)
