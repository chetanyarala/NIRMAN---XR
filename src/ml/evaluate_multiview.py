import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ============================================================
# NIRMAN IMPORTS
# ============================================================

from src.ml.multiview_dataset import NIRMANMultiViewDataset
from src.ml.multiview_model import NIRMANMultiViewResNet


# ============================================================
# PATHS
# ============================================================

ROOT = PROJECT_ROOT

ML_DIR = ROOT / "data" / "processed" / "ml"

MODEL_DIR = ROOT / "models"

TEST_CSV = ML_DIR / "balanced_test.csv"

LABELS_FILE = ML_DIR / "labels.json"

CHECKPOINT = (
    MODEL_DIR
    / "multiview_resnet_best.pt"
)

RESULTS_FILE = (
    MODEL_DIR
    / "multiview_resnet_test_results.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

NUM_CLASSES = 15

NUM_VIEWS = 12

IMAGE_SIZE = 224

BATCH_SIZE = 4


# ============================================================
# DEVICE
# ============================================================

def get_device():

    if torch.backends.mps.is_available():

        return torch.device("mps")

    if torch.cuda.is_available():

        return torch.device("cuda")

    return torch.device("cpu")


# ============================================================
# CSV
# ============================================================

def read_csv_rows(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        return list(
            csv.DictReader(f)
        )


# ============================================================
# BUILD ACTIVE MAPPING
# ============================================================

def build_active_mapping(
    test_rows,
    checkpoint
):

    # --------------------------------------------------------
    # The training checkpoint already contains the exact
    # 15-class mapping used by the trained network.
    # --------------------------------------------------------

    if "label_to_id" in checkpoint:

        mapping = {
            label: int(class_id)
            for label, class_id
            in checkpoint[
                "label_to_id"
            ].items()
        }

        if len(mapping) == NUM_CLASSES:

            return mapping

    # --------------------------------------------------------
    # Fallback: construct mapping from labels.json and
    # classes represented in the test set.
    # --------------------------------------------------------

    with open(
        LABELS_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        labels_data = json.load(f)

    original_mapping = {
        label: int(class_id)
        for label, class_id
        in labels_data[
            "label_to_id"
        ].items()
    }

    active_labels = sorted(
        {
            row["label"]
            for row in test_rows
        },
        key=lambda label:
            original_mapping[label]
    )

    if len(active_labels) != NUM_CLASSES:

        raise RuntimeError(
            f"Expected {NUM_CLASSES} "
            f"test classes but found "
            f"{len(active_labels)}."
        )

    return {
        label: class_id
        for class_id, label
        in enumerate(active_labels)
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("NIRMAN MULTIVIEW RESNET TEST EVALUATION")
    print("=" * 70)

    device = get_device()

    print(
        "Device:",
        device
    )

    # ========================================================
    # CHECK FILES
    # ========================================================

    print()
    print("Checking files...")

    required_files = [
        TEST_CSV,
        LABELS_FILE,
        CHECKPOINT,
    ]

    for path in required_files:

        if path.exists():

            print(
                "  ✓",
                path
            )

        else:

            raise FileNotFoundError(
                f"Missing:\n{path}"
            )

    # ========================================================
    # LOAD TEST ROWS
    # ========================================================

    test_rows = read_csv_rows(
        TEST_CSV
    )

    print()
    print(
        "Test samples:",
        len(test_rows)
    )

    # ========================================================
    # LOAD CHECKPOINT
    # ========================================================

    print()
    print("Loading checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu"
    )

    checkpoint_classes = checkpoint.get(
        "num_classes",
        NUM_CLASSES
    )

    print(
        "Checkpoint classes:",
        checkpoint_classes
    )

    if checkpoint_classes != NUM_CLASSES:

        raise RuntimeError(
            f"Checkpoint expects "
            f"{checkpoint_classes} classes, "
            f"but evaluator expects "
            f"{NUM_CLASSES}."
        )

    # ========================================================
    # LABEL MAPPING
    # ========================================================

    label_to_id = (
        build_active_mapping(
            test_rows,
            checkpoint
        )
    )

    id_to_label = {
        class_id: label
        for label, class_id
        in label_to_id.items()
    }

    print()
    print("=" * 70)
    print("MODEL LABEL MAPPING")
    print("=" * 70)

    for class_id in range(
        NUM_CLASSES
    ):

        print(
            f"  {class_id:2d} "
            f"{id_to_label[class_id]}"
        )

    # ========================================================
    # TEST CLASSES
    # ========================================================

    test_labels = sorted(
        {
            row["label"]
            for row in test_rows
        },
        key=lambda label:
            label_to_id[label]
    )

    print()
    print(
        "Classes represented in test:",
        len(test_labels)
    )

    # ========================================================
    # DATASET
    # ========================================================

    print()
    print("Loading test dataset...")

    dataset = (
        NIRMANMultiViewDataset(
            TEST_CSV,
            label_to_id,
            image_size=IMAGE_SIZE,
            training=False
        )
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    print(
        "Loaded:",
        len(dataset),
        "samples"
    )

    # ========================================================
    # MODEL
    # ========================================================

    print()
    print("Creating model...")

    model = (
        NIRMANMultiViewResNet(
            num_classes=NUM_CLASSES,
            pretrained=False,
            freeze_backbone=False
        )
        .to(device)
    )

    # ========================================================
    # LOAD WEIGHTS
    # ========================================================

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()

    print(
        "✓ Checkpoint loaded"
    )

    if "epoch" in checkpoint:

        print(
            "Best training epoch:",
            checkpoint["epoch"]
        )

    if "val_loss" in checkpoint:

        print(
            "Validation loss:",
            checkpoint["val_loss"]
        )

    if "val_accuracy" in checkpoint:

        print(
            "Validation accuracy:",
            checkpoint["val_accuracy"]
        )

    # ========================================================
    # PREDICTION
    # ========================================================

    print()
    print("=" * 70)
    print("RUNNING TEST PREDICTION")
    print("=" * 70)

    all_predictions = []

    all_labels = []

    all_probabilities = []

    all_objects = []

    with torch.no_grad():

        for batch_index, batch in enumerate(
            loader,
            start=1
        ):

            images = batch[
                "images"
            ].to(device)

            labels = batch[
                "label"
            ].to(device)

            logits = model(
                images
            )

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

            if "object_hash" in batch:

                objects = batch[
                    "object_hash"
                ]

                if isinstance(
                    objects,
                    (list, tuple)
                ):

                    all_objects.extend(
                        objects
                    )

                else:

                    all_objects.extend(
                        [
                            str(x)
                            for x in objects
                        ]
                    )

            if (
                batch_index % 40 == 0
                or batch_index == len(loader)
            ):

                processed = min(
                    batch_index * BATCH_SIZE,
                    len(dataset)
                )

                print(
                    f"Processed "
                    f"{processed}/"
                    f"{len(dataset)}"
                )

    # ========================================================
    # NUMPY
    # ========================================================

    y_true = np.asarray(
        all_labels
    )

    y_pred = np.asarray(
        all_predictions
    )

    probabilities = np.asarray(
        all_probabilities
    )

    # ========================================================
    # METRICS
    # ========================================================

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision_macro, recall_macro, f1_macro, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(
                range(NUM_CLASSES)
            ),
            average="macro",
            zero_division=0
        )
    )

    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(
                range(NUM_CLASSES)
            ),
            average="weighted",
            zero_division=0
        )
    )

    # ========================================================
    # RESULTS
    # ========================================================

    print()
    print("=" * 70)
    print("NIRMAN MULTIVIEW RESNET TEST RESULTS")
    print("=" * 70)

    print(
        f"Test samples:       {len(y_true)}"
    )

    print(
        f"Classes evaluated:  {len(test_labels)}"
    )

    print()

    print(
        f"Accuracy:           {accuracy:.4f}"
    )

    print(
        f"Macro Precision:    {precision_macro:.4f}"
    )

    print(
        f"Macro Recall:       {recall_macro:.4f}"
    )

    print(
        f"Macro F1:           {f1_macro:.4f}"
    )

    print(
        f"Weighted Precision: {precision_weighted:.4f}"
    )

    print(
        f"Weighted Recall:    {recall_weighted:.4f}"
    )

    print(
        f"Weighted F1:        {f1_weighted:.4f}"
    )

    # ========================================================
    # PER CLASS
    # ========================================================

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(
                range(NUM_CLASSES)
            ),
            zero_division=0
        )
    )

    print()
    print("=" * 70)
    print("PER-CLASS PERFORMANCE")
    print("=" * 70)

    print(
        f"{'CLASS':35}"
        f"{'PREC':>10}"
        f"{'RECALL':>10}"
        f"{'F1':>10}"
        f"{'SUPPORT':>10}"
    )

    print("-" * 75)

    per_class_results = {}

    for class_id in range(
        NUM_CLASSES
    ):

        label = id_to_label[
            class_id
        ]

        print(
            f"{label:35}"
            f"{precision[class_id]:10.4f}"
            f"{recall[class_id]:10.4f}"
            f"{f1[class_id]:10.4f}"
            f"{support[class_id]:10d}"
        )

        per_class_results[
            label
        ] = {

            "class_id":
                class_id,

            "precision":
                float(
                    precision[class_id]
                ),

            "recall":
                float(
                    recall[class_id]
                ),

            "f1":
                float(
                    f1[class_id]
                ),

            "support":
                int(
                    support[class_id]
                )
        }

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(
            range(NUM_CLASSES)
        )
    )

    print()
    print("=" * 70)
    print("CONFUSION MATRIX")
    print("=" * 70)

    print(
        "Rows = Actual"
    )

    print(
        "Columns = Predicted"
    )

    print()

    print(
        "      "
        + "".join(
            f"{i:6d}"
            for i in range(
                NUM_CLASSES
            )
        )
    )

    for i in range(
        NUM_CLASSES
    ):

        print(
            f"{i:3d} "
            + "".join(
                f"{value:6d}"
                for value in cm[i]
            )
        )

    # ========================================================
    # CLASSIFICATION REPORT
    # ========================================================

    print()
    print("=" * 70)
    print("CLASSIFICATION REPORT")
    print("=" * 70)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(
            range(NUM_CLASSES)
        ),
        target_names=[
            id_to_label[i]
            for i in range(
                NUM_CLASSES
            )
        ],
        zero_division=0
    )

    print(report)

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results = {

        "model":
            "NIRMAN MultiView ResNet",

        "checkpoint":
            str(CHECKPOINT),

        "test_csv":
            str(TEST_CSV),

        "device":
            str(device),

        "test_samples":
            int(len(y_true)),

        "num_classes":
            NUM_CLASSES,

        "num_views":
            NUM_VIEWS,

        "image_size":
            IMAGE_SIZE,

        "accuracy":
            float(accuracy),

        "macro_precision":
            float(precision_macro),

        "macro_recall":
            float(recall_macro),

        "macro_f1":
            float(f1_macro),

        "weighted_precision":
            float(
                precision_weighted
            ),

        "weighted_recall":
            float(
                recall_weighted
            ),

        "weighted_f1":
            float(
                f1_weighted
            ),

        "label_to_id":
            label_to_id,

        "per_class":
            per_class_results,

        "confusion_matrix":
            cm.tolist(),

        "classification_report":
            report,

        "checkpoint_epoch":
            checkpoint.get(
                "epoch"
            ),

        "checkpoint_val_loss":
            checkpoint.get(
                "val_loss"
            ),

        "checkpoint_val_accuracy":
            checkpoint.get(
                "val_accuracy"
            )
    }

    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=2
        )

    # ========================================================
    # COMPLETE
    # ========================================================

    print()
    print("=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)

    print(
        "Results saved:",
        RESULTS_FILE
    )

    print("=" * 70)


if __name__ == "__main__":

    main()