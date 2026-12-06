
import os
import csv
import hashlib
from collections import Counter

# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(
    PROJECT_DIR,
    "dataset",
    "mini_pcam"
)

SPLITS = ["train", "validation", "test"]


# =====================================================
# CALCUL DU HASH SHA256
# =====================================================

def calculate_hash(image_path):
    sha256 = hashlib.sha256()

    with open(image_path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# =====================================================
# LECTURE DES LABELS
# =====================================================

def load_labels(csv_path):

    labels = {}

    with open(csv_path, "r", newline="", encoding="utf-8-sig") as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("Le fichier CSV ne contient pas d'en-têtes.")

        # Recherche de la colonne contenant le nom de l'image
        filename_column = next(
            (
                col for col in reader.fieldnames
                if col.lower().strip() in
                ("filename", "file", "image", "image_name", "name")
            ),
            None
        )

        # Recherche de la colonne contenant le label
        label_column = next(
            (
                col for col in reader.fieldnames
                if col.lower().strip() in
                ("label", "class", "target", "tumor", "tumoral")
            ),
            None
        )

        if filename_column is None or label_column is None:
            raise ValueError(
                f"Colonnes CSV non reconnues : {reader.fieldnames}"
            )

        for row in reader:

            filename = row[filename_column].strip()
            label = row[label_column].strip().lower()

            if filename:
                labels[filename] = label

    return labels


# =====================================================
# CONVERSION DES LABELS
# =====================================================

def convert_label(value):

    value = str(value).strip().lower()

    if value in ("true", "1", "tumoral", "tumor"):
        return 1

    if value in ("false", "0", "non tumoral", "non-tumoral", "normal"):
        return 0

    return None


# =====================================================
# AUDIT D'UN ENSEMBLE
# =====================================================

def audit_split(split_name):

    print("\n" + "=" * 55)
    print(f" AUDIT DATASET : {split_name.upper()}")
    print("=" * 55)

    split_dir = os.path.join(DATASET_DIR, split_name)
    csv_path = os.path.join(split_dir, "labels.csv")

    if not os.path.isdir(split_dir):
        raise FileNotFoundError(
            f"Dossier introuvable : {split_dir}"
        )

    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"Fichier labels.csv introuvable : {csv_path}"
        )

    # Images PNG
    image_files = sorted(
        filename
        for filename in os.listdir(split_dir)
        if filename.lower().endswith(".png")
    )

    # Labels
    labels = load_labels(csv_path)

    image_names = set(image_files)
    label_names = set(labels.keys())

    # Vérification des fichiers
    missing_images = sorted(label_names - image_names)
    unlabelled_images = sorted(image_names - label_names)

    # Vérification des classes et des doublons
    class_counts = Counter()
    hashes = {}

    invalid_labels = []
    conflicting_labels = []
    duplicate_images = []

    for filename in image_files:

        if filename not in labels:
            continue

        raw_label = labels[filename]
        label = convert_label(raw_label)

        if label is None:
            invalid_labels.append({
                "filename": filename,
                "label": raw_label
            })
            continue

        class_counts[label] += 1

        image_path = os.path.join(split_dir, filename)

        image_hash = calculate_hash(image_path)

        # Détection des doublons exacts
        if image_hash in hashes:

            original = hashes[image_hash]

            duplicate_images.append({
                "original": original["filename"],
                "duplicate": filename
            })

            # Détection des conflits de labels
            if original["label"] != label:
                conflicting_labels.append(filename)

        else:

            hashes[image_hash] = {
                "filename": filename,
                "label": label
            }

    # =================================================
    # AFFICHAGE DES RESULTATS
    # =================================================

    print("\nNOMBRE DE FICHIERS")
    print("-" * 35)

    print("Images PNG :", len(image_files))
    print("Labels CSV :", len(labels))

    print("\nREPARTITION DES CLASSES")
    print("-" * 35)

    print("Non tumorales :", class_counts[0])
    print("Tumorales     :", class_counts[1])

    print("\nVERIFICATION DES FICHIERS")
    print("-" * 35)

    print("Images manquantes :", len(missing_images))
    print("Images sans label :", len(unlabelled_images))

    print("\nVERIFICATION DES LABELS")
    print("-" * 35)

    print("Labels invalides :", len(invalid_labels))
    print("Conflits de labels :", len(conflicting_labels))

    print("\nVERIFICATION DES DOUBLONS")
    print("-" * 35)

    print("Doublons exacts dans cet ensemble :", len(duplicate_images))

    # Afficher quelques anomalies si elles existent
    if missing_images:
        print("\nImages manquantes :", missing_images[:10])

    if unlabelled_images:
        print("\nImages sans label :", unlabelled_images[:10])

    if invalid_labels:
        print("\nLabels invalides :", invalid_labels[:10])

    if duplicate_images:
        print("\nExemples de doublons :", duplicate_images[:10])

    if conflicting_labels:
        print("\nExemples de conflits :", conflicting_labels[:10])

    return {
        "split": split_name,
        "image_count": len(image_files),
        "label_count": len(labels),
        "class_counts": class_counts,
        "missing_images": missing_images,
        "unlabelled_images": unlabelled_images,
        "invalid_labels": invalid_labels,
        "conflicting_labels": conflicting_labels,
        "duplicate_images": duplicate_images,
        "hashes": hashes
    }


# =====================================================
# COMPARAISON ENTRE LES ENSEMBLES
# =====================================================

def compare_splits(results):

    print("\n" + "=" * 55)
    print(" COMPARAISON ENTRE LES ENSEMBLES")
    print("=" * 55)

    has_cross_duplicates = False

    for i in range(len(results)):

        for j in range(i + 1, len(results)):

            first = results[i]
            second = results[j]

            common_hashes = (
                set(first["hashes"].keys())
                &
                set(second["hashes"].keys())
            )

            print(
                f"\n{first['split']} / {second['split']}"
            )

            print(
                "Doublons exacts entre les deux ensembles :",
                len(common_hashes)
            )

            if common_hashes:
                has_cross_duplicates = True

    return has_cross_duplicates


# =====================================================
# RESUME FINAL
# =====================================================

def final_summary(results, has_cross_duplicates):

    print("\n" + "=" * 55)
    print(" RESUME FINAL DE L'AUDIT")
    print("=" * 55)

    total_images = sum(
        result["image_count"] for result in results
    )

    total_labels = sum(
        result["label_count"] for result in results
    )

    total_duplicates = sum(
        len(result["duplicate_images"]) for result in results
    )

    total_missing = sum(
        len(result["missing_images"]) for result in results
    )

    total_unlabelled = sum(
        len(result["unlabelled_images"]) for result in results
    )

    total_invalid = sum(
        len(result["invalid_labels"]) for result in results
    )

    total_conflicts = sum(
        len(result["conflicting_labels"]) for result in results
    )

    print("\nImages totales :", total_images)
    print("Labels totaux  :", total_labels)

    print("\nDoublons internes :", total_duplicates)
    print("Doublons entre ensembles :", has_cross_duplicates)
    print("Images manquantes :", total_missing)
    print("Images sans label :", total_unlabelled)
    print("Labels invalides :", total_invalid)
    print("Conflits de labels :", total_conflicts)

    # Verdict technique
    if (
        total_duplicates == 0
        and not has_cross_duplicates
        and total_missing == 0
        and total_unlabelled == 0
        and total_invalid == 0
        and total_conflicts == 0
    ):

        print("\nRESULTAT : AUDIT REUSSI")
        print("Aucune anomalie detectee par ces controles.")

    else:

        print("\nRESULTAT : ANOMALIES DETECTEES")
        print("Consulte les details ci-dessus avant de poursuivre.")


# =====================================================
# PROGRAMME PRINCIPAL
# =====================================================

def main():

    results = []

    for split in SPLITS:

        result = audit_split(split)

        results.append(result)

    has_cross_duplicates = compare_splits(results)

    final_summary(results, has_cross_duplicates)


if __name__ == "__main__":
    main()
