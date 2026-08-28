from pathlib import Path
import csv
import json
import hashlib
import sys

import psycopg2


# ============================================================
# NIRMAN ML DATASET BUILDER
# ============================================================

PROJECT_ROOT = Path.cwd()

DB_CONFIG = {
    "dbname": "nirman",
    "user": "reddyamar",
    "host": "localhost",
    "port": 5432,
}

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
)

TRAIN_FILE = OUTPUT_DIR / "train.csv"
VAL_FILE = OUTPUT_DIR / "validation.csv"
TEST_FILE = OUTPUT_DIR / "test.csv"

LABELS_FILE = OUTPUT_DIR / "labels.json"
METADATA_FILE = OUTPUT_DIR / "metadata.json"


# ------------------------------------------------------------
# Dataset split
# ------------------------------------------------------------

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42


# ------------------------------------------------------------
# We require exactly 12 PNG views for a complete
# multimodal sample.
# ------------------------------------------------------------

EXPECTED_VIEWS = 12


# ============================================================
# DATABASE
# ============================================================

def get_connection():

    return psycopg2.connect(
        **DB_CONFIG
    )


# ============================================================
# DETERMINISTIC HASH
# ============================================================

def stable_hash(value):

    digest = hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()

    return int(digest[:16], 16)


# ============================================================
# NORMALIZE PATH
# ============================================================

def normalize_path(path):

    if path is None:
        return None

    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


# ============================================================
# FIND PLY
# ============================================================

def find_ply_for_group(
    object_hash,
    category
):

    root = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "bim"
        / "BIMObjectDataset"
        / "IFCNetCore"
    )

    matches = []

    for ply in root.rglob("*.ply"):

        if ply.stem == object_hash:
            matches.append(ply)

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:

        # Prefer category match
        for match in matches:

            if category in str(match):
                return match

        return matches[0]

    return None


# ============================================================
# FIND PNG VIEWS
# ============================================================

def find_png_views(
    object_hash,
    category
):

    root = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "bim"
        / "BIMObjectDataset"
        / "IFCNetCore"
    )

    matches = []

    for png in root.rglob(
        f"{object_hash}.*.png"
    ):

        matches.append(png)

    # Sort by camera/view index
    def view_index(path):

        try:
            return int(
                path.stem.split(".")[-1]
            )
        except Exception:
            return 999

    matches.sort(
        key=view_index
    )

    return matches


# ============================================================
# FETCH MULTIMODAL GROUPS
# ============================================================

def fetch_groups(conn):

    query = """
        SELECT
            group_id,
            object_hash,
            category
        FROM bim_multimodal_groups
        ORDER BY group_id
    """

    with conn.cursor() as cur:

        cur.execute(query)

        rows = cur.fetchall()

    return rows


# ============================================================
# FETCH SEMANTICS
# ============================================================

def fetch_semantics(conn):

    query = """
        SELECT
            semantic_id,
            asset_id,
            global_id,
            ifc_class,
            name,
            object_type,
            schema,
            building_name,
            storey_name,
            spatial_container_type,
            spatial_container_global_id
        FROM bim_semantics
    """

    with conn.cursor() as cur:

        cur.execute(query)

        rows = cur.fetchall()

    result = {}

    for row in rows:

        (
            semantic_id,
            asset_id,
            global_id,
            ifc_class,
            name,
            object_type,
            schema,
            building_name,
            storey_name,
            spatial_container_type,
            spatial_container_global_id,
        ) = row

        result[asset_id] = {
            "semantic_id": semantic_id,
            "asset_id": asset_id,
            "global_id": global_id,
            "ifc_class": ifc_class,
            "name": name,
            "object_type": object_type,
            "schema": schema,
            "building_name": building_name,
            "storey_name": storey_name,
            "spatial_container_type":
                spatial_container_type,
            "spatial_container_global_id":
                spatial_container_global_id,
        }

    return result


# ============================================================
# FETCH ASSET
# ============================================================

def fetch_assets(conn):

    query = """
        SELECT
            asset_id,
            file_path,
            file_type,
            modality,
            file_size,
            sha256,
            vertex_count,
            face_count,
            ifc_class,
            global_id,
            object_name,
            object_type
        FROM data_assets
    """

    with conn.cursor() as cur:

        cur.execute(query)

        rows = cur.fetchall()

    result = {}

    for row in rows:

        (
            asset_id,
            file_path,
            file_type,
            modality,
            file_size,
            sha256,
            vertex_count,
            face_count,
            ifc_class,
            global_id,
            object_name,
            object_type,
        ) = row

        result[asset_id] = {
            "asset_id": asset_id,
            "file_path": file_path,
            "file_type": file_type,
            "modality": modality,
            "file_size": file_size,
            "sha256": sha256,
            "vertex_count": vertex_count,
            "face_count": face_count,
            "ifc_class": ifc_class,
            "global_id": global_id,
            "object_name": object_name,
            "object_type": object_type,
        }

    return result


# ============================================================
# FIND IFC ASSET
# ============================================================

def match_ifc_asset(
    assets,
    category,
    object_hash
):

    # First try hash in path
    candidates = []

    for asset in assets.values():

        if asset["file_type"] != ".ifc":
            continue

        path = asset["file_path"] or ""

        if object_hash in path:
            candidates.append(asset)

    if len(candidates) == 1:
        return candidates[0]

    # Then category match
    for asset in candidates:

        if category.lower() in (
            asset["file_path"] or ""
        ).lower():

            return asset

    return None


# ============================================================
# FETCH PROPERTY COUNT
# ============================================================

def fetch_property_counts(conn):

    query = """
        SELECT
            semantic_id,
            COUNT(*) AS property_count
        FROM bim_properties
        GROUP BY semantic_id
    """

    with conn.cursor() as cur:

        cur.execute(query)

        rows = cur.fetchall()

    return {
        semantic_id: count
        for semantic_id, count in rows
    }


# ============================================================
# BUILD SAMPLE
# ============================================================

def build_sample(
    group,
    assets,
    semantics,
    property_counts
):

    group_id, object_hash, category = group

    ply_path = find_ply_for_group(
        object_hash,
        category
    )

    png_views = find_png_views(
        object_hash,
        category
    )

    ifc_asset = match_ifc_asset(
        assets,
        category,
        object_hash
    )

    semantic = None

    if ifc_asset:

        semantic = semantics.get(
            ifc_asset["asset_id"]
        )

    # --------------------------------------------------------
    # Determine IFC label
    # --------------------------------------------------------

    label = None

    if semantic:
        label = semantic["ifc_class"]

    if not label and ifc_asset:
        label = ifc_asset["ifc_class"]

    # --------------------------------------------------------
    # Build record
    # --------------------------------------------------------

    sample = {

        "group_id":
            group_id,

        "object_hash":
            object_hash,

        "category":
            category,

        "label":
            label,

        "ifc_asset_id":
            (
                ifc_asset["asset_id"]
                if ifc_asset
                else None
            ),

        "semantic_id":
            (
                semantic["semantic_id"]
                if semantic
                else None
            ),

        "global_id":
            (
                semantic["global_id"]
                if semantic
                else None
            ),

        "ifc_class":
            (
                semantic["ifc_class"]
                if semantic
                else label
            ),

        "object_name":
            (
                semantic["name"]
                if semantic
                else None
            ),

        "object_type":
            (
                semantic["object_type"]
                if semantic
                else None
            ),

        "ifc_schema":
            (
                semantic["schema"]
                if semantic
                else None
            ),

        "building_name":
            (
                semantic["building_name"]
                if semantic
                else None
            ),

        "storey_name":
            (
                semantic["storey_name"]
                if semantic
                else None
            ),

        "spatial_container_type":
            (
                semantic[
                    "spatial_container_type"
                ]
                if semantic
                else None
            ),

        "vertex_count":
            (
                ifc_asset["vertex_count"]
                if ifc_asset
                else None
            ),

        "face_count":
            (
                ifc_asset["face_count"]
                if ifc_asset
                else None
            ),

        "ply_path":
            (
                str(
                    ply_path.relative_to(
                        PROJECT_ROOT
                    )
                )
                if ply_path
                else None
            ),

        "png_view_count":
            len(png_views),

        "png_view_01":
            None,

        "png_view_02":
            None,

        "png_view_03":
            None,

        "png_view_04":
            None,

        "png_view_05":
            None,

        "png_view_06":
            None,

        "png_view_07":
            None,

        "png_view_08":
            None,

        "png_view_09":
            None,

        "png_view_10":
            None,

        "png_view_11":
            None,

        "png_view_12":
            None,

        "property_count":
            (
                property_counts.get(
                    semantic["semantic_id"],
                    0
                )
                if semantic
                else 0
            ),
    }

    # --------------------------------------------------------
    # Add PNG paths
    # --------------------------------------------------------

    for i, png in enumerate(
        png_views[:EXPECTED_VIEWS],
        start=1
    ):

        key = (
            f"png_view_{i:02d}"
        )

        sample[key] = str(
            png.relative_to(
                PROJECT_ROOT
            )
        )

    # --------------------------------------------------------
    # Validation flags
    # --------------------------------------------------------

    sample["has_ifc"] = (
        ifc_asset is not None
    )

    sample["has_semantics"] = (
        semantic is not None
    )

    sample["has_ply"] = (
        ply_path is not None
        and ply_path.exists()
    )

    sample["has_all_views"] = (
        len(png_views)
        == EXPECTED_VIEWS
    )

    sample["is_complete"] = all(
        [
            sample["has_ifc"],
            sample["has_semantics"],
            sample["has_ply"],
            sample["has_all_views"],
            sample["label"] is not None,
        ]
    )

    return sample


# ============================================================
# SPLIT DATASET
# ============================================================

def split_samples(samples):

    # --------------------------------------------------------
    # Deterministic shuffle
    # --------------------------------------------------------

    samples = sorted(
        samples,
        key=lambda x:
            stable_hash(
                str(x["group_id"])
                + str(RANDOM_SEED)
            )
    )

    total = len(samples)

    train_end = int(
        total * TRAIN_RATIO
    )

    val_end = train_end + int(
        total * VAL_RATIO
    )

    train = samples[:train_end]

    validation = samples[
        train_end:val_end
    ]

    test = samples[
        val_end:
    ]

    return train, validation, test


# ============================================================
# WRITE CSV
# ============================================================

def write_csv(
    path,
    samples
):

    if not samples:
        return

    fieldnames = list(
        samples[0].keys()
    )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            samples
        )


# ============================================================
# WRITE LABELS
# ============================================================

def write_labels(
    samples
):

    labels = sorted(
        {
            s["label"]
            for s in samples
            if s["label"]
        }
    )

    label_to_id = {
        label: index
        for index, label
        in enumerate(labels)
    }

    data = {
        "num_classes":
            len(labels),

        "labels":
            labels,

        "label_to_id":
            label_to_id,

        "id_to_label":
            {
                str(v): k
                for k, v
                in label_to_id.items()
            },
    }

    with open(
        LABELS_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=2
        )

    return data


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "NIRMAN ML DATASET BUILDER"
    )
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Connect
    # --------------------------------------------------------

    conn = get_connection()

    print(
        "PostgreSQL connection: OK"
    )

    # --------------------------------------------------------
    # Load database data
    # --------------------------------------------------------

    groups = fetch_groups(
        conn
    )

    assets = fetch_assets(
        conn
    )

    semantics = fetch_semantics(
        conn
    )

    property_counts = (
        fetch_property_counts(
            conn
        )
    )

    print(
        "Multimodal groups:",
        len(groups)
    )

    print(
        "Assets:",
        len(assets)
    )

    print(
        "Semantic records:",
        len(semantics)
    )

    print(
        "Semantic property groups:",
        len(property_counts)
    )

    print()

    # --------------------------------------------------------
    # Build samples
    # --------------------------------------------------------

    samples = []

    complete = 0
    missing_ifc = 0
    missing_semantics = 0
    missing_ply = 0
    missing_views = 0

    for index, group in enumerate(
        groups,
        start=1
    ):

        sample = build_sample(
            group,
            assets,
            semantics,
            property_counts
        )

        samples.append(
            sample
        )

        if sample["is_complete"]:
            complete += 1

        if not sample["has_ifc"]:
            missing_ifc += 1

        if not sample["has_semantics"]:
            missing_semantics += 1

        if not sample["has_ply"]:
            missing_ply += 1

        if not sample["has_all_views"]:
            missing_views += 1

        if index % 250 == 0:

            print(
                f"Processed {index}/{len(groups)}"
            )

    # --------------------------------------------------------
    # Close DB
    # --------------------------------------------------------

    conn.close()

    # --------------------------------------------------------
    # IMPORTANT:
    # Only complete multimodal samples enter training.
    # --------------------------------------------------------

    ml_samples = [
        s
        for s in samples
        if s["is_complete"]
    ]

    incomplete_samples = [
        s
        for s in samples
        if not s["is_complete"]
    ]

    print()
    print("=" * 70)
    print(
        "DATASET VALIDATION"
    )
    print("=" * 70)

    print(
        "Total groups:",
        len(samples)
    )

    print(
        "Complete ML samples:",
        len(ml_samples)
    )

    print(
        "Incomplete samples:",
        len(incomplete_samples)
    )

    print(
        "Missing IFC:",
        missing_ifc
    )

    print(
        "Missing semantics:",
        missing_semantics
    )

    print(
        "Missing PLY:",
        missing_ply
    )

    print(
        "Missing 12 PNG views:",
        missing_views
    )

    # --------------------------------------------------------
    # Label distribution
    # --------------------------------------------------------

    label_counts = {}

    for sample in ml_samples:

        label = sample["label"]

        label_counts[label] = (
            label_counts.get(
                label,
                0
            ) + 1
        )

    print()
    print(
        "Classes:",
        len(label_counts)
    )

    print()

    for label in sorted(
        label_counts
    ):

        print(
            f"{label:40} "
            f"{label_counts[label]}"
        )

    # --------------------------------------------------------
    # Split
    # --------------------------------------------------------

    train, validation, test = (
        split_samples(
            ml_samples
        )
    )

    print()
    print("=" * 70)
    print(
        "DATASET SPLIT"
    )
    print("=" * 70)

    print(
        "Train:",
        len(train)
    )

    print(
        "Validation:",
        len(validation)
    )

    print(
        "Test:",
        len(test)
    )

    # --------------------------------------------------------
    # Write files
    # --------------------------------------------------------

    write_csv(
        TRAIN_FILE,
        train
    )

    write_csv(
        VAL_FILE,
        validation
    )

    write_csv(
        TEST_FILE,
        test
    )

    labels = write_labels(
        ml_samples
    )

    metadata = {

        "dataset_name":
            "NIRMAN BIM Multimodal Dataset",

        "total_multimodal_groups":
            len(samples),

        "complete_ml_samples":
            len(ml_samples),

        "incomplete_samples":
            len(incomplete_samples),

        "train_samples":
            len(train),

        "validation_samples":
            len(validation),

        "test_samples":
            len(test),

        "num_classes":
            len(label_counts),

        "expected_views_per_object":
            EXPECTED_VIEWS,

        "modalities":
            [
                "IFC",
                "IFC semantic properties",
                "PLY",
                "PNG multi-view"
            ],

        "split":
            {
                "train":
                    TRAIN_RATIO,

                "validation":
                    VAL_RATIO,

                "test":
                    TEST_RATIO,
            },

        "random_seed":
            RANDOM_SEED,

        "label_distribution":
            label_counts,

        "validation":
            {
                "missing_ifc":
                    missing_ifc,

                "missing_semantics":
                    missing_semantics,

                "missing_ply":
                    missing_ply,

                "missing_views":
                    missing_views,
            },
    }

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=2
        )

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "NIRMAN ML DATASET BUILD COMPLETE"
    )
    print("=" * 70)

    print(
        "Train:",
        TRAIN_FILE
    )

    print(
        "Validation:",
        VAL_FILE
    )

    print(
        "Test:",
        TEST_FILE
    )

    print(
        "Labels:",
        LABELS_FILE
    )

    print(
        "Metadata:",
        METADATA_FILE
    )

    print("=" * 70)


if __name__ == "__main__":
    main()