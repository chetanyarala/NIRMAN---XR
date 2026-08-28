import sys
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORTS
# ============================================================

from src.ml.pointcloud_dataset import NIRMANPointCloudDataset
from src.ml.multiview_dataset import NIRMANMultiViewDataset
from src.ml.fusion_model import NIRMANFusionModel

# PointNet class is defined in train_pointnet.py
from src.ml.train_pointnet import PointNet

# Multiview model
from src.ml.multiview_model import NIRMANMultiViewResNet


# ============================================================
# PATHS
# ============================================================

ROOT = PROJECT_ROOT

ML_DIR = ROOT / "data" / "processed" / "ml"
MODEL_DIR = ROOT / "models"

TRAIN_CSV = ML_DIR / "balanced_train.csv"
VAL_CSV = ML_DIR / "balanced_validation.csv"
LABELS_FILE = ML_DIR / "labels.json"

POINTNET_CHECKPOINT = (
    MODEL_DIR / "pointnet_best.pt"
)

RESNET_CHECKPOINT = (
    MODEL_DIR / "multiview_resnet_best.pt"
)

FUSION_CHECKPOINT = (
    MODEL_DIR / "nirman_fusion_best.pt"
)

HISTORY_FILE = (
    MODEL_DIR / "nirman_fusion_history.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

NUM_CLASSES = 15
NUM_POINTS = 1024
NUM_VIEWS = 12
IMAGE_SIZE = 224

BATCH_SIZE = 8
EPOCHS = 30

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

PATIENCE = 7

SEED = 42


# ============================================================
# SEED
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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
# LABEL MAPPING
# ============================================================

def load_label_mapping():

    with open(
        LABELS_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    original = data["label_to_id"]

    # Balanced dataset excludes the single IfcOutlet sample
    labels = [
        label
        for label in original
        if label != "IfcOutlet"
    ]

    labels.sort(
        key=lambda label: int(
            original[label]
        )
    )

    if len(labels) != NUM_CLASSES:

        raise RuntimeError(
            f"Expected {NUM_CLASSES} classes, "
            f"found {len(labels)}"
        )

    return {
        label: index
        for index, label in enumerate(labels)
    }


# ============================================================
# LOAD CHECKPOINT
# ============================================================

def load_checkpoint(path):

    print()
    print("Loading checkpoint:")
    print(path)

    if not path.exists():

        raise FileNotFoundError(
            f"Checkpoint not found:\n{path}"
        )

    checkpoint = torch.load(
        path,
        map_location="cpu"
    )

    print("✓ Checkpoint loaded")

    if "epoch" in checkpoint:
        print(
            "  Epoch:",
            checkpoint["epoch"]
        )

    if "val_accuracy" in checkpoint:
        print(
            "  Validation accuracy:",
            checkpoint["val_accuracy"]
        )

    return checkpoint


# ============================================================
# POINTNET FEATURE EXTRACTOR
# ============================================================

class PointNetFeatureExtractor(nn.Module):

    def __init__(
        self,
        checkpoint
    ):

        super().__init__()

        # Original PointNet has 16 output classes.
        # We load the complete trained architecture and
        # extract features BEFORE the classifier.

        self.model = PointNet(
            num_classes=16
        )

        self.model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ]
        )

        # Freeze PointNet
        for parameter in self.model.parameters():
            parameter.requires_grad = False

        self.model.eval()

    def forward(self, points):

        """
        Input:
            [B, 3, 1024]

        Output:
            [B, 256]
        """

        x = self.model.conv1(points)
        x = self.model.bn1(x)
        x = torch.relu(x)

        x = self.model.conv2(x)
        x = self.model.bn2(x)
        x = torch.relu(x)

        x = self.model.conv3(x)
        x = self.model.bn3(x)
        x = torch.relu(x)

        # Global PointNet pooling
        x = torch.max(
            x,
            dim=2
        ).values

        if x.shape[1] != 256:

            raise RuntimeError(
                "PointNet feature dimension "
                f"is {x.shape[1]}, expected 256"
            )

        return x


# ============================================================
# MULTIVIEW FEATURE EXTRACTOR
# ============================================================

class MultiViewFeatureExtractor(nn.Module):

    def __init__(
        self,
        checkpoint
    ):

        super().__init__()

        self.model = NIRMANMultiViewResNet(
            num_classes=NUM_CLASSES,
            pretrained=False,
            freeze_backbone=False
        )

        self.model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ]
        )

        # Freeze ResNet
        for parameter in self.model.parameters():
            parameter.requires_grad = False

        self.model.eval()

    def forward(self, images):

        """
        Input:
            [B, 12, 3, 224, 224]

        Output:
            [B, 1024]
        """

        batch_size = images.shape[0]
        num_views = images.shape[1]

        # ----------------------------------------------------
        # Flatten views
        # ----------------------------------------------------

        x = images.reshape(
            batch_size * num_views,
            3,
            IMAGE_SIZE,
            IMAGE_SIZE
        )

        # ----------------------------------------------------
        # ResNet backbone
        # ----------------------------------------------------

        x = self.model.backbone(x)

        # ----------------------------------------------------
        # Some ResNet implementations return:
        #
        # [B*12, 512, H, W]
        #
        # while others may already return:
        #
        # [B*12, 512]
        # ----------------------------------------------------

        if x.dim() == 4:

            x = torch.nn.functional.adaptive_avg_pool2d(
                x,
                (1, 1)
            )

            x = torch.flatten(
                x,
                start_dim=1
            )

        elif x.dim() == 2:

            # Already pooled
            pass

        else:

            raise RuntimeError(
                "Unexpected ResNet output shape: "
                f"{tuple(x.shape)}"
            )

        # ----------------------------------------------------
        # Each view should produce 512 features
        # ----------------------------------------------------

        if x.shape[1] != 512:

            raise RuntimeError(
                "Expected 512 features per view, "
                f"got {x.shape[1]}"
            )

        # ----------------------------------------------------
        # Restore views
        #
        # [B*12, 512]
        #
        # ->
        #
        # [B, 12, 512]
        # ----------------------------------------------------

        x = x.reshape(
            batch_size,
            num_views,
            512
        )

        # ----------------------------------------------------
        # Multiview aggregation
        #
        # Mean = 512
        # Max  = 512
        #
        # Total = 1024
        # ----------------------------------------------------

        mean_features = x.mean(
            dim=1
        )

        max_features = x.max(
            dim=1
        ).values

        visual_features = torch.cat(
            [
                mean_features,
                max_features
            ],
            dim=1
        )

        if visual_features.shape[1] != 1024:

            raise RuntimeError(
                "Expected 1024 visual features, "
                f"got {visual_features.shape[1]}"
            )

        return visual_features


# ============================================================
# TRAINING
# ============================================================

def train_epoch(
    fusion_model,
    point_model,
    visual_model,
    point_loader,
    visual_loader,
    optimizer,
    criterion,
    device
):

    fusion_model.train()

    point_model.eval()
    visual_model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for point_batch, visual_batch in zip(
        point_loader,
        visual_loader
    ):

        points = point_batch[
            "points"
        ].to(device)

        labels = point_batch[
            "label"
        ].to(device)

        images = visual_batch[
            "images"
        ].to(device)

        visual_labels = visual_batch[
            "label"
        ]

        # ----------------------------------------------------
        # Ensure both modalities refer to the same objects
        # ----------------------------------------------------

        if not torch.equal(
            labels.cpu(),
            visual_labels
        ):

            raise RuntimeError(
                "Point-cloud and visual datasets "
                "are not aligned."
            )

        # ----------------------------------------------------
        # Feature extraction
        # ----------------------------------------------------

        with torch.no_grad():

            point_features = point_model(
                points
            )

            visual_features = visual_model(
                images
            )

        # ----------------------------------------------------
        # Fusion
        # ----------------------------------------------------

        logits = fusion_model(
            point_features,
            visual_features
        )

        loss = criterion(
            logits,
            labels
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()

        optimizer.step()

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        batch_size = labels.size(0)

        total_loss += (
            loss.item()
            * batch_size
        )

        predictions = torch.argmax(
            logits,
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += batch_size

    return (
        total_loss / total,
        correct / total
    )


# ============================================================
# VALIDATION
# ============================================================

def validate(
    fusion_model,
    point_model,
    visual_model,
    point_loader,
    visual_loader,
    criterion,
    device
):

    fusion_model.eval()

    point_model.eval()
    visual_model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for point_batch, visual_batch in zip(
            point_loader,
            visual_loader
        ):

            points = point_batch[
                "points"
            ].to(device)

            labels = point_batch[
                "label"
            ].to(device)

            images = visual_batch[
                "images"
            ].to(device)

            visual_labels = visual_batch[
                "label"
            ]

            if not torch.equal(
                labels.cpu(),
                visual_labels
            ):

                raise RuntimeError(
                    "Point-cloud and visual "
                    "validation datasets "
                    "are not aligned."
                )

            point_features = point_model(
                points
            )

            visual_features = visual_model(
                images
            )

            logits = fusion_model(
                point_features,
                visual_features
            )

            loss = criterion(
                logits,
                labels
            )

            batch_size = labels.size(0)

            total_loss += (
                loss.item()
                * batch_size
            )

            predictions = torch.argmax(
                logits,
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += batch_size

    return (
        total_loss / total,
        correct / total
    )


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(SEED)

    device = get_device()

    print("=" * 70)
    print("NIRMAN MULTIMODAL FUSION TRAINING")
    print("=" * 70)

    print(
        "Device:",
        device
    )

    print(
        "Project root:",
        ROOT
    )

    # ========================================================
    # FILE CHECK
    # ========================================================

    print()
    print("Checking required files...")

    required_files = [
        TRAIN_CSV,
        VAL_CSV,
        LABELS_FILE,
        POINTNET_CHECKPOINT,
        RESNET_CHECKPOINT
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
    # LABELS
    # ========================================================

    label_to_id = load_label_mapping()

    print()
    print(
        "Active classes:",
        len(label_to_id)
    )

    for label, class_id in (
        label_to_id.items()
    ):

        print(
            f"  {class_id:2d} {label}"
        )

    # ========================================================
    # CHECKPOINTS
    # ========================================================

    point_checkpoint = load_checkpoint(
        POINTNET_CHECKPOINT
    )

    visual_checkpoint = load_checkpoint(
        RESNET_CHECKPOINT
    )

    # ========================================================
    # DATASETS
    # ========================================================

    print()
    print("Loading training datasets...")

    point_train = NIRMANPointCloudDataset(
        TRAIN_CSV,
        label_to_id,
        num_points=NUM_POINTS
    )

    visual_train = NIRMANMultiViewDataset(
        TRAIN_CSV,
        label_to_id,
        image_size=IMAGE_SIZE,
        training=True
    )

    print()
    print("Loading validation datasets...")

    point_val = NIRMANPointCloudDataset(
        VAL_CSV,
        label_to_id,
        num_points=NUM_POINTS
    )

    visual_val = NIRMANMultiViewDataset(
        VAL_CSV,
        label_to_id,
        image_size=IMAGE_SIZE,
        training=False
    )

    if len(point_train) != len(
        visual_train
    ):

        raise RuntimeError(
            "Training dataset lengths do not match."
        )

    if len(point_val) != len(
        visual_val
    ):

        raise RuntimeError(
            "Validation dataset lengths do not match."
        )

    print()
    print(
        "Training samples:",
        len(point_train)
    )

    print(
        "Validation samples:",
        len(point_val)
    )

    # ========================================================
    # DATA LOADERS
    # ========================================================

    point_train_loader = DataLoader(
        point_train,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    visual_train_loader = DataLoader(
        visual_train,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    point_val_loader = DataLoader(
        point_val,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    visual_val_loader = DataLoader(
        visual_val,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # ========================================================
    # FEATURE EXTRACTORS
    # ========================================================

    print()
    print("Creating PointNet feature extractor...")

    point_model = PointNetFeatureExtractor(
        point_checkpoint
    ).to(device)

    print("✓ PointNet frozen")

    print()
    print(
        "Creating Multiview ResNet "
        "feature extractor..."
    )

    visual_model = MultiViewFeatureExtractor(
        visual_checkpoint
    ).to(device)

    print("✓ ResNet frozen")

    # ========================================================
    # FEATURE DIMENSION TEST
    # ========================================================

    print()
    print("Checking feature dimensions...")

    point_sample = point_train[0]
    visual_sample = visual_train[0]

    with torch.no_grad():

        point_feature_test = point_model(
            point_sample[
                "points"
            ].unsqueeze(0).to(device)
        )

        visual_feature_test = visual_model(
            visual_sample[
                "images"
            ].unsqueeze(0).to(device)
        )

    print(
        "Point feature:",
        tuple(point_feature_test.shape)
    )

    print(
        "Visual feature:",
        tuple(visual_feature_test.shape)
    )

    if point_feature_test.shape != (
        1,
        256
    ):

        raise RuntimeError(
            "PointNet feature shape is incorrect."
        )

    if visual_feature_test.shape != (
        1,
        1024
    ):

        raise RuntimeError(
            "Visual feature shape is incorrect."
        )

    print(
        "✓ Feature dimensions verified"
    )

    # ========================================================
    # FUSION MODEL
    # ========================================================

    print()
    print("Creating fusion model...")

    fusion_model = NIRMANFusionModel(
        point_feature_dim=256,
        visual_feature_dim=1024,
        num_classes=NUM_CLASSES
    ).to(device)

    trainable_parameters = sum(
        parameter.numel()
        for parameter in fusion_model.parameters()
        if parameter.requires_grad
    )

    print(
        "Trainable parameters:",
        f"{trainable_parameters:,}"
    )

    # ========================================================
    # CLASS WEIGHTS
    # ========================================================

    class_counts = np.zeros(
        NUM_CLASSES,
        dtype=np.float32
    )

    for index in range(
        len(point_train)
    ):

        label = int(
            point_train[index][
                "label"
            ]
        )

        class_counts[label] += 1

    class_weights = (
        class_counts.sum()
        / (
            NUM_CLASSES
            * np.maximum(
                class_counts,
                1
            )
        )
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    print(
        "✓ Class-weighted loss enabled"
    )

    # ========================================================
    # OPTIMIZER
    # ========================================================

    optimizer = torch.optim.AdamW(
        fusion_model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    print()
    print("=" * 70)
    print("STARTING FUSION TRAINING")
    print("=" * 70)

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        train_loss, train_accuracy = train_epoch(
            fusion_model,
            point_model,
            visual_model,
            point_train_loader,
            visual_train_loader,
            optimizer,
            criterion,
            device
        )

        val_loss, val_accuracy = validate(
            fusion_model,
            point_model,
            visual_model,
            point_val_loader,
            visual_val_loader,
            criterion,
            device
        )

        scheduler.step(
            val_loss
        )

        learning_rate = (
            optimizer.param_groups[0]["lr"]
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(
                    train_loss
                ),
                "train_accuracy": float(
                    train_accuracy
                ),
                "val_loss": float(
                    val_loss
                ),
                "val_accuracy": float(
                    val_accuracy
                ),
                "learning_rate": float(
                    learning_rate
                )
            }
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f} | "
            f"LR: {learning_rate:.6f}"
        )

        # ----------------------------------------------------
        # BEST CHECKPOINT
        # ----------------------------------------------------

        if (
            val_loss < best_val_loss
            or (
                abs(
                    val_loss
                    - best_val_loss
                ) < 1e-8
                and val_accuracy
                > best_val_accuracy
            )
        ):

            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict":
                        fusion_model.state_dict(),
                    "optimizer_state_dict":
                        optimizer.state_dict(),
                    "val_loss":
                        float(val_loss),
                    "val_accuracy":
                        float(val_accuracy),
                    "num_classes":
                        NUM_CLASSES,
                    "point_feature_dim":
                        256,
                    "visual_feature_dim":
                        1024,
                    "label_to_id":
                        label_to_id
                },
                FUSION_CHECKPOINT
            )

            print(
                "  ✓ Best fusion checkpoint saved"
            )

        else:

            epochs_without_improvement += 1

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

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
    # SAVE HISTORY
    # ========================================================

    with open(
        HISTORY_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            {
                "history": history,
                "best_epoch": best_epoch,
                "best_val_loss":
                    float(best_val_loss),
                "best_val_accuracy":
                    float(best_val_accuracy)
            },
            f,
            indent=2
        )

    # ========================================================
    # COMPLETE
    # ========================================================

    print()
    print("=" * 70)
    print("NIRMAN FUSION TRAINING COMPLETE")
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
        FUSION_CHECKPOINT
    )

    print(
        "Training history:",
        HISTORY_FILE
    )

    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()