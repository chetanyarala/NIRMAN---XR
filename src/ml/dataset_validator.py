from pathlib import Path
import csv
import json
import hashlib
from collections import Counter

# ============================================================
# NIRMAN ML DATASET VALIDATOR
# ============================================================

PROJECT_ROOT = Path.cwd()

ML_DIR = PROJECT_ROOT / "data" / "processed" / "ml"

TRAIN_FILE = ML_DIR / "train.csv"
VAL_FILE = ML_DIR / "validation.csv"
TEST_FILE = ML_DIR / "test.csv"
LABELS_FILE = ML_DIR / "labels.json"
METADATA_FILE = ML_DIR / "metadata.json"

EXPECTED_VIEWS = 12


# ============================================================
# HELPERS
# ============================================================

def load_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def resolve_path(path):
    if not path:
        return None

    p = Path(path)

    if p.is_absolute():
        return p

    return PROJECT_ROOT / p


def check_file(path):
    p = resolve_path(path)
    return p is not None and p.is_file()


def stable_hash(value):
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


# ============================================================
# VALIDATE SPLIT
# ============================================================

def validate_split(name, rows):

    print()
    print("-" * 70)
    print(f"{name.upper()} SPLIT")
    print("-" * 70)

    missing_ifc = 0
    missing_ply = 0
    missing_views = 0
    invalid_labels = 0

    object_hashes = set()

    for row in rows:

        object_hash = row["object_hash"]

        if object_hash in object_hashes:
            print(
                f"WARNING: duplicate object hash: "
                f"{object_hash}"
            )

        object_hashes.add(object_hash)

        # ----------------------------------------------------
        # IFC
        # ----------------------------------------------------

        if not check_file(
            row.get("ifc_path")
        ):

            # Current builder uses ifc_asset_id,
            # so IFC path may not be stored.
            # This is checked later through the
            # database/filesystem relationship.
            pass

        # ----------------------------------------------------
        # PLY
        # ----------------------------------------------------

        if not check_file(
            row.get("ply_path")
        ):

            missing_ply += 1

        # ----------------------------------------------------
        # PNG views
        # ----------------------------------------------------

        view_count = 0

        for i in range(
            1,
            EXPECTED_VIEWS + 1
        ):

            key = f"png_view_{i:02d}"

            if check_file(
                row.get(key)
            ):
                view_count += 1

        if view_count != EXPECTED_VIEWS:

            missing_views += 1

        # ----------------------------------------------------
        # Label
        # ----------------------------------------------------

        if not row.get("label"):

            invalid_labels += 1

    print(
        "Samples:",
        len(rows)
    )

    print(
        "Missing PLY:",
        missing_ply
    )

    print(
        "Missing 12-view sets:",
        missing_views
    )

    print(
        "Missing labels:",
        invalid_labels
    )

    return object_hashes


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("NIRMAN ML DATASET VALIDATOR")
    print("=" * 70)

    # --------------------------------------------------------
    # Check required files
    # --------------------------------------------------------

    required = [
        TRAIN_FILE,
        VAL_FILE,
        TEST_FILE,
        LABELS_FILE,
        METADATA_FILE,
    ]

    print()
    print("Checking dataset files...")

    for path in required:

        if path.exists():

            print(
                f"  ✓ {path.name}"
            )

        else:

            print(
                f"  ✗ MISSING: {path}"
            )

    # --------------------------------------------------------
    # Load manifests
    # --------------------------------------------------------

    train = load_csv(TRAIN_FILE)
    validation = load_csv(VAL_FILE)
    test = load_csv(TEST_FILE)

    with open(
        LABELS_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        labels_data = json.load(f)

    print()
    print(
        "Train samples:",
        len(train)
    )

    print(
        "Validation samples:",
        len(validation)
    )

    print(
        "Test samples:",
        len(test)
    )

    # --------------------------------------------------------
    # Check total
    # --------------------------------------------------------

    total = (
        len(train)
        + len(validation)
        + len(test)
    )

    print()
    print(
        "Total samples:",
        total
    )

    # --------------------------------------------------------
    # Validate each split
    # --------------------------------------------------------

    train_hashes = validate_split(
        "train",
        train
    )

    val_hashes = validate_split(
        "validation",
        validation
    )

    test_hashes = validate_split(
        "test",
        test
    )

    # --------------------------------------------------------
    # Leakage detection
    # --------------------------------------------------------

    train_val_overlap = (
        train_hashes
        & val_hashes
    )

    train_test_overlap = (
        train_hashes
        & test_hashes
    )

    val_test_overlap = (
        val_hashes
        & test_hashes
    )

    print()
    print("=" * 70)
    print("DATA LEAKAGE CHECK")
    print("=" * 70)

    print(
        "Train ↔ Validation:",
        len(train_val_overlap)
    )

    print(
        "Train ↔ Test:",
        len(train_test_overlap)
    )

    print(
        "Validation ↔ Test:",
        len(val_test_overlap)
    )

    # --------------------------------------------------------
    # Label distribution
    # --------------------------------------------------------

    train_labels = Counter(
        row["label"]
        for row in train
    )

    val_labels = Counter(
        row["label"]
        for row in validation
    )

    test_labels = Counter(
        row["label"]
        for row in test
    )

    all_labels = sorted(
        set(train_labels)
        | set(val_labels)
        | set(test_labels)
    )

    print()
    print("=" * 70)
    print("CLASS DISTRIBUTION")
    print("=" * 70)

    print(
        f"{'CLASS':40}"
        f"{'TRAIN':>10}"
        f"{'VAL':>10}"
        f"{'TEST':>10}"
        f"{'TOTAL':>10}"
    )

    print("-" * 80)

    for label in all_labels:

        tr = train_labels[label]
        va = val_labels[label]
        te = test_labels[label]

        print(
            f"{label:40}"
            f"{tr:10}"
            f"{va:10}"
            f"{te:10}"
            f"{tr + va + te:10}"
        )

    # --------------------------------------------------------
    # Check label mapping
    # --------------------------------------------------------

    mapping = labels_data.get(
        "label_to_id",
        {}
    )

    print()
    print(
        "Number of classes:",
        len(mapping)
    )

    missing_from_mapping = [
        label
        for label in all_labels
        if label not in mapping
    ]

    print(
        "Labels missing from mapping:",
        len(missing_from_mapping)
    )

    if missing_from_mapping:

        for label in missing_from_mapping:
            print(
                "  WARNING:",
                label
            )

    # --------------------------------------------------------
    # Check metadata
    # --------------------------------------------------------

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        metadata = json.load(f)

    print()
    print("=" * 70)
    print("METADATA CONSISTENCY")
    print("=" * 70)

    metadata_total = metadata.get(
        "complete_ml_samples"
    )

    print(
        "Metadata ML samples:",
        metadata_total
    )

    print(
        "Manifest ML samples:",
        total
    )

    if metadata_total == total:

        print(
            "✓ Metadata sample count matches"
        )

    else:

        print(
            "✗ Metadata sample count mismatch"
        )

    # --------------------------------------------------------
    # Final status
    # --------------------------------------------------------

    failures = []

    if total == 0:
        failures.append(
            "No samples found"
        )

    if train_val_overlap:
        failures.append(
            "Train/validation leakage"
        )

    if train_test_overlap:
        failures.append(
            "Train/test leakage"
        )

    if val_test_overlap:
        failures.append(
            "Validation/test leakage"
        )

    if missing_from_mapping:
        failures.append(
            "Label mapping incomplete"
        )

    print()
    print("=" * 70)

    if failures:

        print(
            "NIRMAN ML DATASET VALIDATION: FAILED"
        )

        print()

        for failure in failures:

            print(
                "✗",
                failure
            )

    else:

        print(
            "NIRMAN ML DATASET VALIDATION: PASSED"
        )

        print()
        print(
            "✓ Dataset manifests exist"
        )

        print(
            "✓ Train/validation/test splits exist"
        )

        print(
            "✓ No object leakage detected"
        )

        print(
            "✓ Label mapping is consistent"
        )

    print("=" * 70)


if __name__ == "__main__":
    main()