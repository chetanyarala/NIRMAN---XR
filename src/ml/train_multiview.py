import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader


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

ML_DIR = (
    ROOT
    / "data"
    / "processed"
    / "ml"
)

MODEL_DIR = (
    ROOT
    / "models"
)

TRAIN_CSV = (
    ML_DIR
    / "balanced_train.csv"
)

VAL_CSV = (
    ML_DIR
    / "balanced_validation.csv"
)

LABELS_FILE = (
    ML_DIR
    / "labels.json"
)

BEST_MODEL = (
    MODEL_DIR
    / "multiview_resnet_best.pt"
)

FINAL_MODEL = (
    MODEL_DIR
    / "multiview_resnet_final.pt"
)


# ============================================================
# CONFIGURATION
# ============================================================

NUM_CLASSES = 15

NUM_VIEWS = 12

IMAGE_SIZE = 224

BATCH_SIZE = 4

EPOCHS = 30

LEARNING_RATE = 1e-3

WEIGHT_DECAY = 1e-4

PATIENCE = 7

SEED = 42


# ============================================================
# SEED
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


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
# READ CSV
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
# BUILD ACTIVE 15-CLASS MAPPING
# ============================================================

def build_active_mapping(
    train_rows,
    original_mapping
):

    # --------------------------------------------------------
    # Find classes actually present in balanced training data
    # --------------------------------------------------------

    active_labels = sorted(
        {
            row["label"]
            for row in train_rows
        }
    )

    if len(active_labels) != NUM_CLASSES:

        raise RuntimeError(
            "\nExpected exactly "
            f"{NUM_CLASSES} active classes "
            "in balanced_train.csv.\n"
            f"Found: {len(active_labels)}\n"
            f"Classes: {active_labels}"
        )

    # --------------------------------------------------------
    # IMPORTANT
    #
    # We cannot directly use the original IDs because
    # IfcOutlet created a gap:
    #
    # 0 ... 11
    # 13 ... 15
    #
    # The CNN has exactly 15 output neurons:
    #
    # 0 ... 14
    #
    # Therefore create a compact mapping.
    # --------------------------------------------------------

    active_labels = sorted(
        active_labels,
        key=lambda label:
            original_mapping[label]
    )

    label_to_id = {
        label: new_id
        for new_id, label
        in enumerate(active_labels)
    }

    original_to_new = {
        original_mapping[label]:
            label_to_id[label]
        for label in active_labels
    }

    return (
        label_to_id,
        original_to_new
    )


# ============================================================
# REMAP CSV LABELS
# ============================================================

def validate_labels(
    rows,
    label_to_id,
    split_name
):

    errors = []

    for row in rows:

        label = row["label"]

        if label not in label_to_id:

            errors.append(
                label
            )

    if errors:

        unique_errors = sorted(
            set(errors)
        )

        raise RuntimeError(
            f"\nUnknown labels found in "
            f"{split_name}:\n"
            f"{unique_errors}"
        )


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(
    rows,
    label_to_id
):

    counts = np.zeros(
        NUM_CLASSES,
        dtype=np.float32
    )

    for row in rows:

        label = row["label"]

        class_id = label_to_id[
            label
        ]

        counts[class_id] += 1

    total = counts.sum()

    weights = np.zeros_like(
        counts
    )

    for class_id in range(
        NUM_CLASSES
    ):

        if counts[class_id] > 0:

            weights[class_id] = (
                total
                / (
                    NUM_CLASSES
                    * counts[class_id]
                )
            )

    return (
        torch.tensor(
            weights,
            dtype=torch.float32
        ),
        counts
    )


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device
):

    model.train()

    running_loss = 0.0

    correct = 0

    total = 0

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

        optimizer.zero_grad()

        logits = model(
            images
        )

        loss = criterion(
            logits,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item()
            * labels.size(0)
        )

        predictions = torch.argmax(
            logits,
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += (
            labels.size(0)
        )

        if batch_index % 50 == 0:

            print(
                f"    Train batch "
                f"{batch_index}/"
                f"{len(loader)}"
            )

    return (
        running_loss / total,
        correct / total
    )


# ============================================================
# VALIDATION
# ============================================================

def validate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    running_loss = 0.0

    correct = 0

    total = 0

    with torch.no_grad():

        for batch in loader:

            images = batch[
                "images"
            ].to(device)

            labels = batch[
                "label"
            ].to(device)

            logits = model(
                images
            )

            loss = criterion(
                logits,
                labels
            )

            running_loss += (
                loss.item()
                * labels.size(0)
            )

            predictions = torch.argmax(
                logits,
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += (
                labels.size(0)
            )

    return (
        running_loss / total,
        correct / total
    )


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(SEED)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("NIRMAN MULTIVIEW RESNET TRAINING")
    print("=" * 70)

    device = get_device()

    print(
        "Device:",
        device
    )

    print(
        "Project root:",
        ROOT
    )

    print(
        "Train:",
        TRAIN_CSV
    )

    print(
        "Validation:",
        VAL_CSV
    )

    # ========================================================
    # CHECK FILES
    # ========================================================

    print()
    print(
        "Checking required files..."
    )

    for path in [
        TRAIN_CSV,
        VAL_CSV,
        LABELS_FILE,
    ]:

        if path.exists():

            print(
                "  ✓",
                path
            )

        else:

            raise FileNotFoundError(
                path
            )

    # ========================================================
    # LOAD ORIGINAL LABEL MAPPING
    # ========================================================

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

    print()
    print(
        "Original label mapping:"
    )

    for label, class_id in sorted(
        original_mapping.items(),
        key=lambda x: x[1]
    ):

        print(
            f"  {class_id:2d} "
            f"{label}"
        )

    # ========================================================
    # LOAD CSVs
    # ========================================================

    train_rows = read_csv_rows(
        TRAIN_CSV
    )

    val_rows = read_csv_rows(
        VAL_CSV
    )

    # ========================================================
    # BUILD ACTIVE MAPPING
    # ========================================================

    (
        label_to_id,
        original_to_new
    ) = build_active_mapping(
        train_rows,
        original_mapping
    )

    # ========================================================
    # VALIDATE LABELS
    # ========================================================

    validate_labels(
        train_rows,
        label_to_id,
        "training"
    )

    validate_labels(
        val_rows,
        label_to_id,
        "validation"
    )

    # ========================================================
    # PRINT FINAL MAPPING
    # ========================================================

    print()
    print("=" * 70)
    print("ACTIVE 15-CLASS MAPPING")
    print("=" * 70)

    for label, class_id in sorted(
        label_to_id.items(),
        key=lambda x: x[1]
    ):

        print(
            f"  {class_id:2d} "
            f"{label}"
        )

    print()
    print(
        "Excluded original classes:"
    )

    excluded = [
        label
        for label in original_mapping
        if label not in label_to_id
    ]

    for label in excluded:

        print(
            f"  {label}"
        )

    # ========================================================
    # DATASETS
    # ========================================================

    print()
    print("=" * 70)
    print("LOADING DATASETS")
    print("=" * 70)

    train_dataset = (
        NIRMANMultiViewDataset(
            TRAIN_CSV,
            label_to_id,
            image_size=IMAGE_SIZE,
            training=True
        )
    )

    val_dataset = (
        NIRMANMultiViewDataset(
            VAL_CSV,
            label_to_id,
            image_size=IMAGE_SIZE,
            training=False
        )
    )

    # ========================================================
    # DATALOADERS
    # ========================================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    print()
    print(
        "Train samples:",
        len(train_dataset)
    )

    print(
        "Validation samples:",
        len(val_dataset)
    )

    print(
        "Batch size:",
        BATCH_SIZE
    )

    print(
        "Views per object:",
        NUM_VIEWS
    )

    # ========================================================
    # CLASS WEIGHTS
    # ========================================================

    class_weights, class_counts = (
        calculate_class_weights(
            train_rows,
            label_to_id
        )
    )

    class_weights = (
        class_weights.to(device)
    )

    print()
    print(
        "Training class distribution:"
    )

    id_to_label = {
        class_id: label
        for label, class_id
        in label_to_id.items()
    }

    for class_id in range(
        NUM_CLASSES
    ):

        print(
            f"  {class_id:2d} "
            f"{id_to_label[class_id]:35} "
            f"{int(class_counts[class_id])}"
        )

    # ========================================================
    # MODEL
    # ========================================================

    print()
    print("=" * 70)
    print("CREATING MODEL")
    print("=" * 70)

    model = (
        NIRMANMultiViewResNet(
            num_classes=NUM_CLASSES,
            pretrained=True,
            freeze_backbone=True
        )
        .to(device)
    )

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        "Total parameters:",
        f"{total_parameters:,}"
    )

    print(
        "Trainable parameters:",
        f"{trainable_parameters:,}"
    )

    print(
        "Backbone frozen: YES"
    )

    # ========================================================
    # LOSS
    # ========================================================

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=0.05
    )

    # ========================================================
    # OPTIMIZER
    # ========================================================

    optimizer = AdamW(
        filter(
            lambda p:
                p.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # ========================================================
    # SCHEDULER
    # ========================================================

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    # ========================================================
    # TRAINING STATE
    # ========================================================

    best_val_loss = float(
        "inf"
    )

    best_val_accuracy = 0.0

    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    # ========================================================
    # TRAIN
    # ========================================================

    print()
    print("=" * 70)
    print("TRAINING")
    print("=" * 70)

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        print()
        print(
            f"Epoch {epoch}/{EPOCHS}"
        )

        print("-" * 70)

        train_loss, train_accuracy = (
            train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device
            )
        )

        val_loss, val_accuracy = (
            validate(
                model,
                val_loader,
                criterion,
                device
            )
        )

        scheduler.step(
            val_loss
        )

        current_lr = (
            optimizer.param_groups[
                0
            ]["lr"]
        )

        history.append({

            "epoch":
                epoch,

            "train_loss":
                float(train_loss),

            "train_accuracy":
                float(train_accuracy),

            "val_loss":
                float(val_loss),

            "val_accuracy":
                float(val_accuracy),

            "learning_rate":
                float(current_lr)
        })

        print()
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: "
            f"{train_loss:.4f} | "
            f"Train Acc: "
            f"{train_accuracy:.4f} | "
            f"Val Loss: "
            f"{val_loss:.4f} | "
            f"Val Acc: "
            f"{val_accuracy:.4f} | "
            f"LR: "
            f"{current_lr:.6f}"
        )

        # ====================================================
        # BEST CHECKPOINT
        # ====================================================

        if val_loss < best_val_loss:

            best_val_loss = (
                val_loss
            )

            best_val_accuracy = (
                val_accuracy
            )

            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(

                {
                    "epoch":
                        epoch,

                    "model_state_dict":
                        model.state_dict(),

                    "optimizer_state_dict":
                        optimizer.state_dict(),

                    "val_loss":
                        val_loss,

                    "val_accuracy":
                        val_accuracy,

                    "num_classes":
                        NUM_CLASSES,

                    "num_views":
                        NUM_VIEWS,

                    "image_size":
                        IMAGE_SIZE,

                    "label_to_id":
                        label_to_id,

                    "original_label_to_id":
                        original_mapping,

                    "original_to_new":
                        original_to_new,

                    "history":
                        history,
                },

                BEST_MODEL
            )

            print(
                "  ✓ Best model saved"
            )

        else:

            epochs_without_improvement += 1

            print(
                f"  No improvement "
                f"({epochs_without_improvement}/"
                f"{PATIENCE})"
            )

        # ====================================================
        # EARLY STOPPING
        # ====================================================

        if (
            epochs_without_improvement
            >= PATIENCE
        ):

            print()
            print(
                "Early stopping triggered."
            )

            break

    # ========================================================
    # FINAL CHECKPOINT
    # ========================================================

    torch.save(

        {
            "epoch":
                epoch,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "val_loss":
                val_loss,

            "val_accuracy":
                val_accuracy,

            "num_classes":
                NUM_CLASSES,

            "num_views":
                NUM_VIEWS,

            "image_size":
                IMAGE_SIZE,

            "label_to_id":
                label_to_id,

            "original_label_to_id":
                original_mapping,

            "original_to_new":
                original_to_new,

            "history":
                history,
        },

        FINAL_MODEL
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print("NIRMAN MULTIVIEW TRAINING COMPLETE")
    print("=" * 70)

    print(
        "Best epoch:",
        best_epoch
    )

    print(
        "Best validation loss:",
        best_val_loss
    )

    print(
        "Best validation accuracy:",
        best_val_accuracy
    )

    print(
        "Best checkpoint:",
        BEST_MODEL
    )

    print(
        "Final checkpoint:",
        FINAL_MODEL
    )

    print(
        "Epochs completed:",
        epoch
    )

    print("=" * 70)


if __name__ == "__main__":

    main()