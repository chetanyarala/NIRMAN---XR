import sys
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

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
from src.ml.train_pointnet import PointNet
from src.ml.multiview_model import NIRMANMultiViewResNet


# ============================================================
# PATHS
# ============================================================

ROOT = PROJECT_ROOT

ML_DIR = ROOT / "data" / "processed" / "ml"
MODEL_DIR = ROOT / "models"

TEST_CSV = ML_DIR / "balanced_test.csv"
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

RESULT_FILE = (
    MODEL_DIR / "nirman_fusion_test_results.json"
)


# ============================================================
# CONFIG
# ============================================================

NUM_CLASSES = 15
NUM_POINTS = 1024
IMAGE_SIZE = 224
NUM_VIEWS = 12
BATCH_SIZE = 8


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

    labels = [
        label
        for label in original
        if label != "IfcOutlet"
    ]

    labels.sort(
        key=lambda x: int(original[x])
    )

    label_to_id = {
        label: index
        for index, label in enumerate(labels)
    }

    id_to_label = {
        index: label
        for label, index
        in label_to_id.items()
    }

    return label_to_id, id_to_label


# ============================================================
# POINTNET FEATURE EXTRACTOR
# ============================================================

class PointNetFeatureExtractor(torch.nn.Module):

    def __init__(self, checkpoint):

        super().__init__()

        self.model = PointNet(
            num_classes=16
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        for p in self.model.parameters():
            p.requires_grad = False

        self.model.eval()

    def forward(self, points):

        x = self.model.conv1(points)
        x = self.model.bn1(x)
        x = torch.relu(x)

        x = self.model.conv2(x)
        x = self.model.bn2(x)
        x = torch.relu(x)

        x = self.model.conv3(x)
        x = self.model.bn3(x)
        x = torch.relu(x)

        x = torch.max(
            x,
            dim=2
        ).values

        return x


# ============================================================
# MULTIVIEW FEATURE EXTRACTOR
# ============================================================

class MultiViewFeatureExtractor(torch.nn.Module):

    def __init__(self, checkpoint):

        super().__init__()

        self.model = NIRMANMultiViewResNet(
            num_classes=NUM_CLASSES,
            pretrained=False,
            freeze_backbone=False
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        for p in self.model.parameters():
            p.requires_grad = False

        self.model.eval()

    def forward(self, images):

        batch_size = images.shape[0]
        num_views = images.shape[1]

        x = images.reshape(
            batch_size * num_views,
            3,
            IMAGE_SIZE,
            IMAGE_SIZE
        )

        x = self.model.backbone(x)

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

            pass

        else:

            raise RuntimeError(
                "Unexpected backbone output: "
                f"{tuple(x.shape)}"
            )

        if x.shape[1] != 512:

            raise RuntimeError(
                "Expected 512-D feature per view, "
                f"got {x.shape[1]}"
            )

        x = x.reshape(
            batch_size,
            num_views,
            512
        )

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

        return visual_features


# ============================================================
# MAIN
# ============================================================

def main():

    device = get_device()

    print("=" * 70)
    print("NIRMAN MULTIMODAL FUSION TEST EVALUATION")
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
    # CHECK FILES
    # ========================================================

    print()
    print("Checking files...")

    required = [
        TEST_CSV,
        LABELS_FILE,
        POINTNET_CHECKPOINT,
        RESNET_CHECKPOINT,
        FUSION_CHECKPOINT
    ]

    for path in required:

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

    label_to_id, id_to_label = (
        load_label_mapping()
    )

    print()
    print(
        "Classes:",
        len(label_to_id)
    )

    for index in range(NUM_CLASSES):

        print(
            f"  {index:2d} "
            f"{id_to_label[index]}"
        )

    # ========================================================
    # CHECKPOINTS
    # ========================================================

    print()
    print("Loading checkpoints...")

    point_checkpoint = torch.load(
        POINTNET_CHECKPOINT,
        map_location="cpu"
    )

    visual_checkpoint = torch.load(
        RESNET_CHECKPOINT,
        map_location="cpu"
    )

    fusion_checkpoint = torch.load(
        FUSION_CHECKPOINT,
        map_location="cpu"
    )

    print("✓ PointNet checkpoint loaded")
    print("✓ ResNet checkpoint loaded")
    print("✓ Fusion checkpoint loaded")

    print()
    print(
        "Fusion best epoch:",
        fusion_checkpoint.get(
            "epoch",
            "unknown"
        )
    )

    print(
        "Fusion validation accuracy:",
        fusion_checkpoint.get(
            "val_accuracy",
            "unknown"
        )
    )

    # ========================================================
    # DATASETS
    # ========================================================

    print()
    print("Loading test datasets...")

    point_dataset = NIRMANPointCloudDataset(
        TEST_CSV,
        label_to_id,
        num_points=NUM_POINTS
    )

    visual_dataset = NIRMANMultiViewDataset(
        TEST_CSV,
        label_to_id,
        image_size=IMAGE_SIZE,
        training=False
    )

    if len(point_dataset) != len(
        visual_dataset
    ):

        raise RuntimeError(
            "Point-cloud and visual "
            "test datasets have different sizes."
        )

    print(
        "Test samples:",
        len(point_dataset)
    )

    # ========================================================
    # DATA LOADERS
    # ========================================================

    point_loader = DataLoader(
        point_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    visual_loader = DataLoader(
        visual_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # ========================================================
    # MODELS
    # ========================================================

    print()
    print("Creating feature extractors...")

    point_model = (
        PointNetFeatureExtractor(
            point_checkpoint
        )
        .to(device)
    )

    visual_model = (
        MultiViewFeatureExtractor(
            visual_checkpoint
        )
        .to(device)
    )

    fusion_model = NIRMANFusionModel(
        point_feature_dim=256,
        visual_feature_dim=1024,
        num_classes=NUM_CLASSES
    ).to(device)

    fusion_model.load_state_dict(
        fusion_checkpoint[
            "model_state_dict"
        ]
    )

    fusion_model.eval()

    print("✓ All models loaded")

    # ========================================================
    # FEATURE CHECK
    # ========================================================

    print()
    print("Checking feature extraction...")

    with torch.no_grad():

        sample_point = point_dataset[0]
        sample_visual = visual_dataset[0]

        pf = point_model(
            sample_point[
                "points"
            ].unsqueeze(0).to(device)
        )

        vf = visual_model(
            sample_visual[
                "images"
            ].unsqueeze(0).to(device)
        )

    print(
        "Point feature:",
        tuple(pf.shape)
    )

    print(
        "Visual feature:",
        tuple(vf.shape)
    )

    # ========================================================
    # PREDICTION
    # ========================================================

    print()
    print("=" * 70)
    print("RUNNING FUSION TEST PREDICTION")
    print("=" * 70)

    y_true = []
    y_pred = []

    processed = 0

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

            # ------------------------------------------------
            # Critical alignment check
            # ------------------------------------------------

            if not torch.equal(
                labels.cpu(),
                visual_labels
            ):

                raise RuntimeError(
                    "Test modalities are not aligned."
                )

            # ------------------------------------------------
            # Extract features
            # ------------------------------------------------

            point_features = point_model(
                points
            )

            visual_features = visual_model(
                images
            )

            # ------------------------------------------------
            # Fusion prediction
            # ------------------------------------------------

            logits = fusion_model(
                point_features,
                visual_features
            )

            predictions = torch.argmax(
                logits,
                dim=1
            )

            y_true.extend(
                labels.cpu().numpy().tolist()
            )

            y_pred.extend(
                predictions.cpu().numpy().tolist()
            )

            processed += labels.size(0)

            if (
                processed % 160 == 0
                or processed == len(
                    point_dataset
                )
            ):

                print(
                    f"Processed "
                    f"{processed}/"
                    f"{len(point_dataset)}"
                )

    # ========================================================
    # METRICS
    # ========================================================

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    macro_precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    weighted_precision = precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    weighted_recall = recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    # ========================================================
    # RESULTS
    # ========================================================

    print()
    print("=" * 70)
    print("NIRMAN MULTIMODAL FUSION TEST RESULTS")
    print("=" * 70)

    print(
        f"Test samples:       {len(y_true)}"
    )

    print(
        f"Classes evaluated:  {NUM_CLASSES}"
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
    # PER-CLASS
    # ========================================================

    print()
    print("=" * 70)
    print("PER-CLASS PERFORMANCE")
    print("=" * 70)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(
            range(NUM_CLASSES)
        ),
        target_names=[
            id_to_label[i]
            for i in range(NUM_CLASSES)
        ],
        output_dict=True,
        zero_division=0
    )

    print(
        f"{'CLASS':35}"
        f"{'PREC':>9}"
        f"{'RECALL':>10}"
        f"{'F1':>10}"
        f"{'SUPPORT':>10}"
    )

    print("-" * 70)

    for i in range(NUM_CLASSES):

        name = id_to_label[i]

        metrics = report[name]

        print(
            f"{name:35}"
            f"{metrics['precision']:9.4f}"
            f"{metrics['recall']:10.4f}"
            f"{metrics['f1-score']:10.4f}"
            f"{int(metrics['support']):10d}"
        )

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
            for i in range(NUM_CLASSES)
        )
    )

    for i, row in enumerate(cm):

        print(
            f"{i:3d} "
            + "".join(
                f"{value:6d}"
                for value in row
            )
            + f"   {id_to_label[i]}"
        )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results = {

        "model": "NIRMAN multimodal fusion",

        "test_samples": len(y_true),

        "num_classes": NUM_CLASSES,

        "accuracy": float(
            accuracy
        ),

        "macro_precision": float(
            macro_precision
        ),

        "macro_recall": float(
            macro_recall
        ),

        "macro_f1": float(
            macro_f1
        ),

        "weighted_precision": float(
            weighted_precision
        ),

        "weighted_recall": float(
            weighted_recall
        ),

        "weighted_f1": float(
            weighted_f1
        ),

        "fusion_best_epoch":
            fusion_checkpoint.get(
                "epoch"
            ),

        "validation_accuracy":
            fusion_checkpoint.get(
                "val_accuracy"
            ),

        "classification_report":
            report,

        "confusion_matrix":
            cm.tolist(),

        "label_to_id":
            label_to_id
    }

    with open(
        RESULT_FILE,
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
        RESULT_FILE
    )

    print("=" * 70)


if __name__ == "__main__":

    main()