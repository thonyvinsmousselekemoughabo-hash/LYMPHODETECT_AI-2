
"""
Interface graphique LymphoDetect AI.
Classification expérimentale de patches histologiques.
"""

from pathlib import Path
import io
import csv

import streamlit as st
import numpy as np
import torch
from PIL import Image, ImageDraw
from src.model import LymphoCNN


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "lympho_cnn.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_SIZE = 96
BATCH_SIZE = 32
MAX_PATCHES = 5000

st.set_page_config(
    page_title="LymphoDetect AI",
    page_icon="🔬",
    layout="wide"
)


# ==========================================
# CHARGEMENT DU MODÈLE
# ==========================================

@st.cache_resource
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
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model


# ==========================================
# PRÉPARATION DES PATCHES
# ==========================================

def extract_image_patches(image):

    image = image.convert("RGB")

    width, height = image.size
    patches = []
    coordinates = []

    for y in range(0, height, IMAGE_SIZE):
        for x in range(0, width, IMAGE_SIZE):

            right = min(x + IMAGE_SIZE, width)
            bottom = min(y + IMAGE_SIZE, height)

            patch = image.crop(
                (x, y, right, bottom)
            )

            # Compléter les patches incomplets
            if patch.size != (IMAGE_SIZE, IMAGE_SIZE):
                completed = Image.new(
                    "RGB",
                    (IMAGE_SIZE, IMAGE_SIZE),
                    (255, 255, 255)
                )
                completed.paste(patch, (0, 0))
                patch = completed

            patches.append(patch)
            coordinates.append((x, y, right, bottom))

            if len(patches) >= MAX_PATCHES:
                return patches, coordinates, True

    return patches, coordinates, False


def prepare_tensor(patch):

    array = np.asarray(
        patch,
        dtype=np.float32
    ) / 255.0

    array = (array - 0.5) / 0.5
    array = np.transpose(array, (2, 0, 1))

    return torch.from_numpy(
        np.ascontiguousarray(array)
    )


# ==========================================
# PRÉDICTION
# ==========================================

def analyze_patches(model, patches):

    results = []

    for start in range(0, len(patches), BATCH_SIZE):

        batch_patches = patches[
            start:start + BATCH_SIZE
        ]

        tensors = torch.stack([
            prepare_tensor(patch)
            for patch in batch_patches
        ]).to(DEVICE)

        with torch.no_grad():

            outputs = model(tensors)
            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

        for i in range(len(batch_patches)):

            results.append({
                "classe": int(predictions[i].item()),
                "score_non_tumoral": float(
                    probabilities[i, 0].item()
                ),
                "score_tumoral": float(
                    probabilities[i, 1].item()
                )
            })

    return results


# ==========================================
# VISUALISATION DES RÉSULTATS
# ==========================================

def create_patch_map(image, coordinates, results):

    overlay = image.convert("RGBA")
    drawing = ImageDraw.Draw(overlay)

    for coords, result in zip(coordinates, results):

        color = (
            (220, 50, 50, 100)
            if result["classe"] == 1
            else (40, 120, 220, 100)
        )

        drawing.rectangle(
            coords,
            fill=color,
            outline=(255, 255, 255, 180),
            width=2
        )

    return overlay


# ==========================================
# INTERFACE
# ==========================================

st.title("🔬 LymphoDetect AI")

st.subheader(
    "Classification expérimentale des tissus ganglionnaires"
)

st.markdown(
    """
    Cette application utilise un réseau de neurones convolutif
    (CNN) pour classifier des patches d'images histologiques
    en deux catégories expérimentales.
    """
)

st.info(
    "Prototype de recherche biomédicale : "
    "cet outil ne constitue pas un dispositif médical "
    "et ne fournit aucun diagnostic."
)

with st.sidebar:

    st.header("Informations du système")

    st.write("**Modèle :** LymphoCNN")
    st.write("**Taille des patches :** 96 × 96 pixels")
    st.write("**Classes :** 2")
    st.write("**Appareil :**", DEVICE)

    st.divider()

    st.caption(
        "LymphoDetect AI — Projet expérimental de PFE"
    )


uploaded_file = st.file_uploader(
    "Importer une image histologique",
    type=["png", "jpg", "jpeg", "tif", "tiff"]
)


if uploaded_file:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.success("Image importée avec succès.")

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image,
                caption="Image histologique originale",
                use_container_width=True
            )

        with col2:
            st.metric("Largeur", f"{image.width} pixels")
            st.metric("Hauteur", f"{image.height} pixels")
            st.metric(
                "Taille du fichier",
                f"{len(uploaded_file.getvalue()) / 1024:.1f} Ko"
            )

        if st.button(
            "🔍 Lancer l'analyse expérimentale",
            type="primary",
            use_container_width=True
        ):

            if not MODEL_PATH.exists():

                st.error(
                    "Modèle CNN introuvable. "
                    "Vérifiez models/lympho_cnn.pth."
                )

            else:

                try:

                    with st.spinner(
                        "Analyse des patches en cours..."
                    ):

                        model = load_model()

                        patches, coordinates, truncated = (
                            extract_image_patches(image)
                        )

                        results = analyze_patches(
                            model,
                            patches
                        )

                    if truncated:
                        st.warning(
                            f"Analyse limitée aux {MAX_PATCHES} "
                            "premiers patches."
                        )

                    total = len(results)

                    tumor_count = sum(
                        r["classe"] == 1 for r in results
                    )

                    normal_count = total - tumor_count

                    tumor_percentage = (
                        100 * tumor_count / total
                        if total else 0
                    )

                    normal_percentage = (
                        100 * normal_count / total
                        if total else 0
                    )

                    st.divider()
                    st.header("Résultats de classification")

                    m1, m2, m3 = st.columns(3)

                    m1.metric(
                        "Patches analysés",
                        total
                    )

                    m2.metric(
                        "Patches classés tumoraux",
                        tumor_count
                    )

                    m3.metric(
                        "Patches classés non tumoraux",
                        normal_count
                    )

                    st.write("Répartition des classes")

                    st.progress(
                        int(tumor_percentage),
                        text=(
                            f"Classe tumorale : "
                            f"{tumor_percentage:.2f} %"
                        )
                    )

                    st.progress(
                        int(normal_percentage),
                        text=(
                            f"Classe non tumorale : "
                            f"{normal_percentage:.2f} %"
                        )
                    )

                    st.subheader(
                        "Carte de classification des patches"
                    )

                    patch_map = create_patch_map(
                        image,
                        coordinates,
                        results
                    )

                    st.image(
                        patch_map,
                        caption=(
                            "Rouge : patches classés tumoraux | "
                            "Bleu : patches classés non tumoraux"
                        ),
                        use_container_width=True
                    )

                    st.caption(
                        "Cette carte représente une classification "
                        "par patches et non une segmentation "
                        "des cellules ou des contours tumoraux."
                    )

                    st.subheader("Détail des patches")

                    table_data = []

                    for index, result in enumerate(results):

                        table_data.append({
                            "Patch": index + 1,
                            "Classe prédite": (
                                "Tumorale"
                                if result["classe"] == 1
                                else "Non tumorale"
                            ),
                            "Score non tumoral (%)": round(
                                result["score_non_tumoral"] * 100, 2
                            ),
                            "Score tumoral (%)": round(
                                result["score_tumoral"] * 100, 2
                            )
                        })

                    st.dataframe(
                        table_data,
                        use_container_width=True,
                        hide_index=True
                    )

                    csv_buffer = io.StringIO()

                    writer = csv.DictWriter(
                        csv_buffer,
                        fieldnames=table_data[0].keys()
                    )

                    writer.writeheader()
                    writer.writerows(table_data)

                    st.download_button(
                        "📥 Télécharger les résultats CSV",
                        data=csv_buffer.getvalue(),
                        file_name="resultats_lymphodetect.csv",
                        mime="text/csv"
                    )

                    st.warning(
                        "Résultats expérimentaux uniquement. "
                        "Les scores du CNN ne sont pas des "
                        "probabilités médicales calibrées. "
                        "Une validation indépendante est nécessaire."
                    )

                except Exception as error:

                    st.error(
                        f"Une erreur est survenue : {error}"
                    )

    except Exception as error:

        st.error(
            f"Impossible de lire cette image : {error}"
        )
