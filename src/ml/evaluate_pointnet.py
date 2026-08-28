import csv
import json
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

from pointcloud_dataset import NIRMANPointCloudDataset
from pointnet_model import PointNet


# ============================================================
# NIRMAN POINTNET TEST EVALUATOR
# ============================================================

ROOT = Path.cwd()

ML_DIR = ROOT / "data" / "processed" / "ml"
MODEL_DIR = ROOT / "models"

TEST_CSV = ML_DIR / "balanced_test.csv"
LABELS_FILE = ML_DIR / "labels.json"

CHECKPOINT = (
    MODEL_DIR
    / "pointnet_best.pt"
)

RESULTS_FILE = (
    MODEL_DIR
    / "pointnet_test_results.json"
)

NUM_POINTS = 1024
BATCH_SIZE = 16


# ============================================================
# DEVICE
# ============================================================

if torch.backends.mps.is_available():

    DEVICE = torch.device("mps")

elif torch.cuda.is_available():

    DEVICE = torch.device("cuda")

else:

    DEVICE = torch.device("cpu")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("NIRMAN POINTNET TEST EVALUATION")
    print("=" * 70)

    print(
        "Device:",
        DEVICE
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

            print(
                "  ✗ MISSING:",
                path
            )

            raise FileNotFoundError(
                path
            )

    # ========================================================
    # LOAD LABEL MAPPING
    # ========================================================

    with open(
        LABELS_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        labels_data = json.load(f)

    # IMPORTANT:
    #
    # The checkpoint was trained with the original
    # 16-class mapping.
    #
    # Therefore we MUST NOT create a new 15-class mapping.
    #
    # The model has 16 output neurons.

    label_to_id = {
        label: int(class_id)
        for label, class_id
        in labels_data["label_to_id"].items()
    }

    id_to_label = {
        class_id: label
        for label, class_id
        in label_to_id.items()
    }

    num_classes = len(
        label_to_id
    )

    print()
    print(
        "Model classes:",
        num_classes
    )

    # ========================================================
    # LOAD TEST CSV
    # ========================================================

    with open(
        TEST_CSV,
        "r",
        encoding="utf-8"
    ) as f:

        test_rows = list(
            csv.DictReader(f)
        )

    test_classes = sorted(
        set(
            row["label"]
            for row in test_rows
        )
    )

    test_class_ids = sorted(
        {
            label_to_id[label]
            for label in test_classes
        }
    )

    print(
        "Test samples:",
        len(test_rows)
    )

    print(
        "Classes represented in test:",
        len(test_classes)
    )

    print()
    print(
        "Test classes:"
    )

    for label in test_classes:

        print(
            f"  {label_to_id[label]:2d} "
            f"{label}"
        )

    # ========================================================
    # DATASET
    # ========================================================

    test_dataset = (
        NIRMANPointCloudDataset(
            TEST_CSV,
            label_to_id,
            num_points=NUM_POINTS
        )
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    print()
    print(
        "Loaded",
        len(test_dataset),
        "samples from",
        TEST_CSV.name
    )

    # ========================================================
    # MODEL
    # ========================================================

    model = PointNet(
        num_classes=num_classes
    ).to(DEVICE)

    print()
    print(
        "Loading checkpoint..."
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()

    print(
        "✓ Checkpoint loaded"
    )

    print(
        "Best training epoch:",
        checkpoint.get(
            "epoch",
            "unknown"
        )
    )

    print(
        "Validation loss:",
        checkpoint.get(
            "val_loss",
            "unknown"
        )
    )

    print(
        "Validation accuracy:",
        checkpoint.get(
            "val_accuracy",
            "unknown"
        )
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

    with torch.no_grad():

        for batch_index, batch in enumerate(
            test_loader,
            start=1
        ):

            points = batch[
                "points"
            ].to(DEVICE)

            labels = batch[
                "label"
            ].to(DEVICE)

            logits = model(
                points
            )

            predictions = torch.argmax(
                logits,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

            if batch_index % 10 == 0:

                print(
                    f"Processed "
                    f"{min(batch_index * BATCH_SIZE, len(test_dataset))}"
                    f"/{len(test_dataset)}"
                )

    y_true = np.array(
        all_labels
    )

    y_pred = np.array(
        all_predictions
    )

    # ========================================================
    # BASIC VALIDATION
    # ========================================================

    if len(y_true) != len(test_dataset):

        raise RuntimeError(
            "Prediction count does not match "
            "test dataset size."
        )

    # ========================================================
    # ACCURACY
    # ========================================================

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    # ========================================================
    # ONLY EVALUATE CLASSES PRESENT IN TEST
    #
    # IfcOutlet is absent from balanced_test.csv.
    # Therefore it should NOT contribute to Macro-F1.
    # ========================================================

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=test_class_ids,
            average=None,
            zero_division=0
        )
    )

    macro_precision = precision.mean()
    macro_recall = recall.mean()
    macro_f1 = f1.mean()

    (
        weighted_precision,
        weighted_recall,
        weighted_f1,
        _
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=test_class_ids,
        average="weighted",
        zero_division=0
    )

    # ========================================================
    # MAIN RESULTS
    # ========================================================

    print()
    print("=" * 70)
    print("NIRMAN POINTNET TEST RESULTS")
    print("=" * 70)

    print(
        f"Test samples:       {len(y_true)}"
    )

    print(
        f"Classes evaluated:  {len(test_class_ids)}"
    )

    print()

    print(
        f"Accuracy:           {accuracy:.4f}"
    )

    print(
        f"Macro Precision:    {macro_precision:.4f}"
    )

    print(
        f"Macro Recall:       {macro_recall:.4f}"
    )

    print(
        f"Macro F1:           {macro_f1:.4f}"
    )

    print(
        f"Weighted Precision: {weighted_precision:.4f}"
    )

    print(
        f"Weighted Recall:    {weighted_recall:.4f}"
    )

    print(
        f"Weighted F1:        {weighted_f1:.4f}"
    )

    # ========================================================
    # PER-CLASS RESULTS
    # ========================================================

    print()
    print("=" * 70)
    print("PER-CLASS PERFORMANCE")
    print("=" * 70)

    print(
        f"{'CLASS':40}"
        f"{'PREC':>10}"
        f"{'RECALL':>10}"
        f"{'F1':>10}"
        f"{'SUPPORT':>10}"
    )

    print("-" * 80)

    per_class_results = {}

    for metric_index, class_id in enumerate(
        test_class_ids
    ):

        class_name = id_to_label[
            class_id
        ]

        class_precision = float(
            precision[
                metric_index
            ]
        )

        class_recall = float(
            recall[
                metric_index
            ]
        )

        class_f1 = float(
            f1[
                metric_index
            ]
        )

        class_support = int(
            support[
                metric_index
            ]
        )

        print(
            f"{class_name:40}"
            f"{class_precision:10.4f}"
            f"{class_recall:10.4f}"
            f"{class_f1:10.4f}"
            f"{class_support:10}"
        )

        per_class_results[
            class_name
        ] = {

            "precision":
                class_precision,

            "recall":
                class_recall,

            "f1":
                class_f1,

            "support":
                class_support,
        }

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=test_class_ids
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

    # Header
    print(
        f"{'':32}",
        " ".join(
            f"{class_id:4d}"
            for class_id in test_class_ids
        )
    )

    for row_index, class_id in enumerate(
        test_class_ids
    ):

        row = cm[
            row_index
        ]

        print(
            f"{class_id:3d} "
            f"{id_to_label[class_id]:27}",
            " ".join(
                f"{value:4d}"
                for value in row
            )
        )

    # ========================================================
    # CLASSIFICATION REPORT
    # ========================================================

    print()
    print("=" * 70)
    print("CLASSIFICATION REPORT")
    print("=" * 70)

    print(
        classification_report(
            y_true,
            y_pred,
            labels=test_class_ids,
            target_names=[
                id_to_label[class_id]
                for class_id in test_class_ids
            ],
            zero_division=0
        )
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results = {

        "model":
            "PointNet",

        "checkpoint":
            str(CHECKPOINT),

        "best_training_epoch":
            checkpoint.get("epoch"),

        "validation_loss":
            checkpoint.get("val_loss"),

        "validation_accuracy":
            checkpoint.get("val_accuracy"),

        "test_samples":
            int(len(y_true)),

        "model_classes":
            int(num_classes),

        "evaluated_classes":
            int(len(test_class_ids)),

        "accuracy":
            float(accuracy),

        "macro_precision":
            float(macro_precision),

        "macro_recall":
            float(macro_recall),

        "macro_f1":
            float(macro_f1),

        "weighted_precision":
            float(weighted_precision),

        "weighted_recall":
            float(weighted_recall),

        "weighted_f1":
            float(weighted_f1),

        "class_names":
            test_classes,

        "label_to_id":
            label_to_id,

        "per_class":
            per_class_results,

        "confusion_matrix":
            cm.tolist(),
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