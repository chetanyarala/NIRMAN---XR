import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from pointcloud_dataset import NIRMANPointCloudDataset
from pointnet_model import PointNet


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.cwd()
ML_DIR = ROOT / "data" / "processed" / "ml"
MODEL_DIR = ROOT / "models"

TRAIN_CSV = ML_DIR / "balanced_train.csv"
VAL_CSV = ML_DIR / "balanced_validation.csv"
LABELS_FILE = ML_DIR / "labels.json"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BATCH_SIZE = 16
NUM_POINTS = 1024
EPOCHS = 30

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

NUM_WORKERS = 0

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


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
# DATASET
# ============================================================

def load_labels():

    with open(
        LABELS_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    return data["label_to_id"]


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(
    dataset,
    label_to_id
):

    counts = np.zeros(
        len(label_to_id),
        dtype=np.float32
    )

    for row in dataset.rows:

        label = row["label"]

        if label in label_to_id:

            class_id = label_to_id[label]

            counts[class_id] += 1

    # Inverse-frequency weighting
    weights = np.zeros_like(
        counts
    )

    total = counts.sum()

    num_classes = len(counts)

    for i, count in enumerate(counts):

        if count > 0:

            weights[i] = (
                total
                / (
                    num_classes
                    * count
                )
            )

        else:

            weights[i] = 0.0

    return torch.tensor(
        weights,
        dtype=torch.float32
    )


# ============================================================
# ACCURACY
# ============================================================

def calculate_accuracy(
    logits,
    labels
):

    predictions = torch.argmax(
        logits,
        dim=1
    )

    correct = (
        predictions == labels
    ).sum().item()

    total = labels.size(0)

    return correct, total


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_epoch(
    model,
    loader,
    optimizer,
    criterion
):

    model.train()

    running_loss = 0.0

    correct = 0
    total = 0

    for batch in loader:

        points = batch[
            "points"
        ].to(DEVICE)

        labels = batch[
            "label"
        ].to(DEVICE)

        optimizer.zero_grad()

        logits = model(
            points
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

        batch_correct, batch_total = (
            calculate_accuracy(
                logits,
                labels
            )
        )

        correct += batch_correct
        total += batch_total

    epoch_loss = (
        running_loss / total
    )

    epoch_accuracy = (
        correct / total
    )

    return (
        epoch_loss,
        epoch_accuracy
    )


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate(
    model,
    loader,
    criterion
):

    model.eval()

    running_loss = 0.0

    correct = 0
    total = 0

    for batch in loader:

        points = batch[
            "points"
        ].to(DEVICE)

        labels = batch[
            "label"
        ].to(DEVICE)

        logits = model(
            points
        )

        loss = criterion(
            logits,
            labels
        )

        running_loss += (
            loss.item()
            * labels.size(0)
        )

        batch_correct, batch_total = (
            calculate_accuracy(
                logits,
                labels
            )
        )

        correct += batch_correct
        total += batch_total

    epoch_loss = (
        running_loss / total
    )

    epoch_accuracy = (
        correct / total
    )

    return (
        epoch_loss,
        epoch_accuracy
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("NIRMAN POINTNET TRAINING")
    print("=" * 70)

    print(
        "Device:",
        DEVICE
    )

    print(
        "Batch size:",
        BATCH_SIZE
    )

    print(
        "Points per object:",
        NUM_POINTS
    )

    print(
        "Epochs:",
        EPOCHS
    )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    label_to_id = load_labels()

    num_classes = len(
        label_to_id
    )

    print(
        "Classes:",
        num_classes
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    train_dataset = (
        NIRMANPointCloudDataset(
            TRAIN_CSV,
            label_to_id,
            num_points=NUM_POINTS
        )
    )

    val_dataset = (
        NIRMANPointCloudDataset(
            VAL_CSV,
            label_to_id,
            num_points=NUM_POINTS
        )
    )

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    print()
    print(
        "Training samples:",
        len(train_dataset)
    )

    print(
        "Validation samples:",
        len(val_dataset)
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = PointNet(
        num_classes=num_classes
    ).to(DEVICE)

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        "Model parameters:",
        parameters
    )

    # --------------------------------------------------------
    # Class weights
    # --------------------------------------------------------

    weights = calculate_class_weights(
        train_dataset,
        label_to_id
    ).to(DEVICE)

    print()
    print(
        "Class-weighted loss: enabled"
    )

    criterion = nn.CrossEntropyLoss(
        weight=weights
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    best_val_loss = float(
        "inf"
    )

    best_epoch = 0

    checkpoint_path = (
        MODEL_DIR
        / "pointnet_best.pt"
    )

    print()
    print("=" * 70)
    print("TRAINING")
    print("=" * 70)

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        train_loss, train_acc = (
            train_epoch(
                model,
                train_loader,
                optimizer,
                criterion
            )
        )

        val_loss, val_acc = (
            validate(
                model,
                val_loader,
                criterion
            )
        )

        scheduler.step(
            val_loss
        )

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        # ----------------------------------------------------
        # Save best model
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_epoch = epoch

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict":
                        model.state_dict(),
                    "optimizer_state_dict":
                        optimizer.state_dict(),
                    "val_loss":
                        val_loss,
                    "val_accuracy":
                        val_acc,
                    "label_to_id":
                        label_to_id,
                },
                checkpoint_path
            )

            print(
                "  ✓ Best model saved"
            )

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("NIRMAN POINTNET TRAINING COMPLETE")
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
        "Checkpoint:",
        checkpoint_path
    )

    print("=" * 70)


if __name__ == "__main__":
    main()