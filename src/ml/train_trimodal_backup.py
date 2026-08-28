"""
NIRMAN TRI-MODAL FUSION TRAINING

Combines three pretrained modalities:

1. PointNet
   - 3D geometry / point-cloud features
   - 256-dimensional feature

2. Multi-view ResNet
   - 12 rendered PNG views
   - 1024-dimensional feature

3. Semantic Encoder
   - IFC metadata / properties
   - 256-dimensional feature

The three frozen encoders feed a trainable fusion classifier.

IMPORTANT:
The SemanticEncoder architecture below exactly matches the
architecture used to create semantic_best.pt.

Expected semantic checkpoint:

embedding.weight                 (143, 128)
encoder.*                        2-layer bidirectional LSTM
attention                        256 -> 128 -> 1
projection                       256 -> 256

Final semantic feature = 256
"""


# ============================================================
# IMPORTS
# ============================================================

import os
import sys
import json
import csv
import random
from pathlib import Path

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# PATHS
# ============================================================

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "ml"
MODEL_DIR = PROJECT_ROOT / "models"

TRAIN_CSV = DATA_DIR / "balanced_train.csv"
VAL_CSV = DATA_DIR / "balanced_validation.csv"
LABELS_JSON = DATA_DIR / "labels.json"

POINTNET_CHECKPOINT = MODEL_DIR / "pointnet_best.pt"
MULTIVIEW_CHECKPOINT = MODEL_DIR / "multiview_resnet_best.pt"
SEMANTIC_CHECKPOINT = MODEL_DIR / "semantic_best.pt"

BEST_CHECKPOINT = MODEL_DIR / "nirman_trimodal_best.pt"
FINAL_CHECKPOINT = MODEL_DIR / "nirman_trimodal_final.pt"
HISTORY_FILE = MODEL_DIR / "nirman_trimodal_history.json"


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

BATCH_SIZE = 8
NUM_EPOCHS = 30

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

PATIENCE = 7

NUM_CLASSES = 15

POINT_FEATURE_DIM = 256
VISUAL_FEATURE_DIM = 1024
SEMANTIC_FEATURE_DIM = 256

FUSION_FEATURE_DIM = 512

MAX_TEXT_LENGTH = 2048

NUM_VIEWS = 12
IMAGE_SIZE = 224

NUM_WORKERS = 0


# ============================================================
# ACTIVE LABELS
# ============================================================

ACTIVE_LABELS = [
    "IfcAirTerminal",
    "IfcBuildingElementProxy",
    "IfcCableCarrierFitting",
    "IfcCableCarrierSegment",
    "IfcDuctFitting",
    "IfcDuctSegment",
    "IfcFlowController",
    "IfcFlowFitting",
    "IfcFlowSegment",
    "IfcFlowTerminal",
    "IfcFurnishingElement",
    "IfcFurniture",
    "IfcPipeFitting",
    "IfcSpaceHeater",
    "IfcValve",
]


LABEL_TO_ID = {
    name: idx
    for idx, name in enumerate(ACTIVE_LABELS)
}


ID_TO_LABEL = {
    idx: name
    for idx, name in enumerate(ACTIVE_LABELS)
}


# ============================================================
# RANDOM SEED
# ============================================================

def set_seed(seed=SEED):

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
# LABEL LOADER
# ============================================================

def load_labels():

    with open(
        LABELS_JSON,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    if isinstance(data, dict):

        if "label_to_id" in data:

            original = data["label_to_id"]

        elif "id_to_label" in data:

            raw = data["id_to_label"]

            original = {
                str(v): int(k)
                for k, v in raw.items()
            }

        else:

            original = data

    else:

        original = {}

    print(
        f"Original labels.json classes: "
        f"{len(original)}"
    )

    excluded = []

    for label in original:

        if label not in ACTIVE_LABELS:

            excluded.append(label)

    if excluded:

        print("Excluded classes:")

        for label in excluded:

            print(" ", label)

    print()

    print("Active classes: 15")

    for idx, label in ID_TO_LABEL.items():

        print(
            f"{idx:3d} {label}"
        )

    return LABEL_TO_ID


# ============================================================
# CHECK FILES
# ============================================================

def check_files():

    print("Checking required files...")

    required = [
        TRAIN_CSV,
        VAL_CSV,
        LABELS_JSON,
        POINTNET_CHECKPOINT,
        MULTIVIEW_CHECKPOINT,
        SEMANTIC_CHECKPOINT,
    ]

    for path in required:

        if not path.exists():

            raise FileNotFoundError(
                f"Missing required file:\n{path}"
            )

        print(f"  ✓ {path}")

    print()


# ============================================================
# CHECKPOINT UTILITIES
# ============================================================

def load_checkpoint(path):

    print()
    print(
        f"Loading checkpoint:\n{path}"
    )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    if not isinstance(checkpoint, dict):

        raise RuntimeError(
            f"Unexpected checkpoint format: {path}"
        )

    state = checkpoint.get(
        "model_state_dict"
    )

    if state is None:

        state = checkpoint.get(
            "state_dict"
        )

    if state is None:

        state = checkpoint

    return checkpoint, state


# ============================================================
# POINTNET
# ============================================================

def create_pointnet(device):

    print("Creating PointNet...")

    from src.ml.pointnet_model import PointNet

    checkpoint, state = load_checkpoint(
        POINTNET_CHECKPOINT
    )

    checkpoint_classes = checkpoint.get(
        "num_classes",
        16
    )

    print(
        f"Checkpoint classes: "
        f"{checkpoint_classes}"
    )

    model = PointNet(
        num_classes=checkpoint_classes
    )

    model.load_state_dict(
        state,
        strict=True
    )

    model.to(device)

    model.eval()

    for param in model.parameters():

        param.requires_grad = False

    print("✓ PointNet loaded and frozen")

    if "epoch" in checkpoint:

        print(
            f"  Epoch: "
            f"{checkpoint['epoch']}"
        )

    if "val_accuracy" in checkpoint:

        print(
            f"  Validation accuracy: "
            f"{checkpoint['val_accuracy']}"
        )

    return model


# ============================================================
# POINTNET FEATURE EXTRACTION
# ============================================================

def pointnet_features(model, points):

    """
    Supports:

        [B, N, 3]

    or

        [B, 3, N]
    """

    with torch.no_grad():

        output = model(points)

    # If PointNet returns a tuple,
    # inspect the feature representation.

    if isinstance(output, tuple):

        for item in output:

            if torch.is_tensor(item):

                if item.ndim == 2:

                    if item.shape[1] == POINT_FEATURE_DIM:

                        return item

        # Fallback to first tensor.

        for item in output:

            if torch.is_tensor(item):

                if item.ndim == 2:

                    return item

    if torch.is_tensor(output):

        if output.ndim == 2:

            if output.shape[1] == POINT_FEATURE_DIM:

                return output

    raise RuntimeError(
        "Unable to obtain 256-D PointNet feature."
    )


# ============================================================
# MULTI-VIEW RESNET
# ============================================================

def create_multiview(device):

    print()
    print("Creating Multi-view ResNet...")

    from src.ml.multiview_model import (
        NIRMANMultiViewResNet
    )

    checkpoint, state = load_checkpoint(
        MULTIVIEW_CHECKPOINT
    )

    model = NIRMANMultiViewResNet(
        num_classes=15
    )

    model.load_state_dict(
        state,
        strict=True
    )

    model.to(device)

    model.eval()

    for param in model.parameters():

        param.requires_grad = False

    print(
        "✓ Multi-view ResNet loaded and frozen"
    )

    if "epoch" in checkpoint:

        print(
            f"  Epoch: "
            f"{checkpoint['epoch']}"
        )

    if "val_accuracy" in checkpoint:

        print(
            f"  Validation accuracy: "
            f"{checkpoint['val_accuracy']}"
        )

    return model


# ============================================================
# MULTI-VIEW FEATURE EXTRACTION
# ============================================================

def multiview_features(model, images):

    """
    Expected input:

        [B, 12, 3, 224, 224]

    We deliberately use the model's own forward
    implementation because it already knows how
    to aggregate the 12 views.
    """

    with torch.no_grad():

        output = model(
            images,
            return_features=True
        )

    if isinstance(output, tuple):

        for item in output:

            if torch.is_tensor(item):

                if item.ndim == 2:

                    if item.shape[1] == VISUAL_FEATURE_DIM:

                        return item

    if torch.is_tensor(output):

        if output.ndim == 2:

            if output.shape[1] == VISUAL_FEATURE_DIM:

                return output

    raise RuntimeError(
        "Unable to obtain 1024-D visual feature."
    )


# ============================================================
# EXACT SEMANTIC ENCODER
# ============================================================

class SemanticEncoder(nn.Module):

    """
    EXACT architecture reconstructed from
    semantic_best.pt.

    Checkpoint:

        embedding:
            [143, 128]

        LSTM:
            input_size=128
            hidden_size=128
            layers=2
            bidirectional=True

        output:
            256

        attention:
            256 -> 128 -> 1

        projection:
            256 -> 256
    """

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_size=128,
        num_layers=2,
        output_dim=256,
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.encoder = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.0
        )

        recurrent_dim = hidden_size * 2

        self.attention = nn.Sequential(

            nn.Linear(
                recurrent_dim,
                128
            ),

            nn.Tanh(),

            nn.Linear(
                128,
                1
            )
        )

        self.projection = nn.Sequential(

            nn.Linear(
                recurrent_dim,
                output_dim
            ),

            nn.BatchNorm1d(
                output_dim
            ),

            nn.ReLU()
        )

    def forward(self, tokens):

        embedded = self.embedding(
            tokens
        )

        encoded, _ = self.encoder(
            embedded
        )

        scores = self.attention(
            encoded
        )

        weights = torch.softmax(
            scores,
            dim=1
        )

        pooled = torch.sum(
            encoded * weights,
            dim=1
        )

        features = self.projection(
            pooled
        )

        return features


# ============================================================
# LOAD SEMANTIC ENCODER
# ============================================================

def create_semantic(device):

    print()
    print("Creating Semantic Encoder...")

    checkpoint, state = load_checkpoint(
        SEMANTIC_CHECKPOINT
    )

    vocab = checkpoint.get(
        "vocab"
    )

    if vocab is None:

        raise RuntimeError(
            "semantic_best.pt does not contain vocab."
        )

    vocab_size = checkpoint.get(
        "vocab_size",
        len(vocab)
    )

    embedding_dim = 128

    hidden_size = 128

    print(
        f"Checkpoint vocabulary size: "
        f"{vocab_size}"
    )

    print(
        "Detected semantic architecture:"
    )

    print(
        f"  Vocabulary size: {vocab_size}"
    )

    print(
        "  Embedding dimension: 128"
    )

    print(
        "  Recurrent type: LSTM"
    )

    print(
        "  Hidden size: 128"
    )

    print(
        "  Bidirectional: True"
    )

    print(
        "  Expected recurrent feature: 256"
    )

    encoder = SemanticEncoder(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_size=hidden_size,
        num_layers=2,
        output_dim=256
    )

    # --------------------------------------------------------
    # CRITICAL:
    #
    # Checkpoint keys are:
    #
    # encoder.embedding.*
    # encoder.encoder.*
    # encoder.attention.*
    # encoder.projection.*
    #
    # Therefore extract the nested encoder state.
    # --------------------------------------------------------

    semantic_state = {}

    prefix = "encoder."

    for key, value in state.items():

        if key.startswith(prefix):

            new_key = key[len(prefix):]

            semantic_state[new_key] = value

    if not semantic_state:

        raise RuntimeError(
            "Could not find encoder.* parameters "
            "inside semantic checkpoint."
        )

    print(
        f"Semantic encoder parameters found: "
        f"{len(semantic_state)}"
    )

    encoder.load_state_dict(
        semantic_state,
        strict=True
    )

    encoder.to(device)

    encoder.eval()

    for param in encoder.parameters():

        param.requires_grad = False

    print(
        "✓ Semantic Encoder loaded and frozen"
    )

    if "epoch" in checkpoint:

        print(
            f"  Epoch: {checkpoint['epoch']}"
        )

    if "val_accuracy" in checkpoint:

        print(
            f"  Validation accuracy: "
            f"{checkpoint['val_accuracy']}"
        )

    return encoder, vocab


# ============================================================
# SIMPLE TOKENIZER
# ============================================================

def tokenize_text(
    text,
    vocab,
    max_length=MAX_TEXT_LENGTH
):

    tokens = str(text).split()

    ids = []

    unk_id = vocab.get(
        "<UNK>",
        vocab.get(
            "<unk>",
            1
        )
    )

    pad_id = vocab.get(
        "<PAD>",
        vocab.get(
            "<pad>",
            0
        )
    )

    for token in tokens[:max_length]:

        ids.append(
            vocab.get(
                token,
                unk_id
            )
        )

    if len(ids) < max_length:

        ids.extend(
            [pad_id] *
            (
                max_length -
                len(ids)
            )
        )

    return ids


# ============================================================
# SEMANTIC DATASET
# ============================================================

class SemanticTextDataset(Dataset):

    def __init__(
        self,
        csv_file,
        vocab
    ):

        self.vocab = vocab

        self.samples = []

        with open(
            csv_file,
            "r",
            encoding="utf-8"
        ) as f:

            reader = csv.DictReader(f)

            for row in reader:

                label = row.get(
                    "label"
                )

                if label not in LABEL_TO_ID:

                    continue

                semantic_text = (
                    row.get(
                        "semantic_text"
                    )
                    or
                    row.get(
                        "semantic"
                    )
                    or
                    ""
                )

                self.samples.append(
                    {
                        "text":
                            semantic_text,

                        "label":
                            LABEL_TO_ID[label]
                    }
                )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        sample = self.samples[index]

        ids = tokenize_text(
            sample["text"],
            self.vocab
        )

        return {
            "tokens":
                torch.tensor(
                    ids,
                    dtype=torch.long
                ),

            "label":
                torch.tensor(
                    sample["label"],
                    dtype=torch.long
                )
        }


# ============================================================
# TRIMODAL DATASET
# ============================================================

class TriModalDataset(Dataset):

    """
    Dataset combines:

        Point cloud
        Multi-view images
        Semantic text

    IMPORTANT:
    This class intentionally delegates the actual
    geometry/image loading to the already-tested
    NIRMAN datasets.
    """

    def __init__(
        self,
        csv_file,
        vocab,
        point_dataset_class,
        multiview_dataset_class
    ):

        self.csv_file = Path(csv_file)

        self.vocab = vocab

        self.point_dataset = point_dataset_class(
            str(csv_file),
            LABEL_TO_ID
        )

        self.visual_dataset = multiview_dataset_class(
            str(csv_file),
            LABEL_TO_ID
        )

        if len(self.point_dataset) != len(
            self.visual_dataset
        ):

            raise RuntimeError(
                "Point and visual datasets have "
                "different lengths."
            )

        self.samples = []

        with open(
            csv_file,
            "r",
            encoding="utf-8"
        ) as f:

            reader = csv.DictReader(f)

            for row in reader:

                label = row.get("label")

                if label not in LABEL_TO_ID:

                    continue

                semantic_text = (
                    row.get(
                        "semantic_text"
                    )
                    or
                    row.get(
                        "semantic"
                    )
                    or
                    ""
                )

                self.samples.append(
                    {
                        "text":
                            semantic_text,

                        "label":
                            LABEL_TO_ID[label]
                    }
                )

        if len(self.samples) != len(
            self.point_dataset
        ):

            raise RuntimeError(
                "Semantic dataset alignment failed."
            )

    def __len__(self):

        return len(self.point_dataset)

    def __getitem__(self, index):

        point_sample = self.point_dataset[index]

        visual_sample = self.visual_dataset[index]

        semantic = self.samples[index]

        tokens = tokenize_text(
            semantic["text"],
            self.vocab
        )

        return {

            "points":
                point_sample["points"],

            "images":
                visual_sample["images"],

            "tokens":
                torch.tensor(
                    tokens,
                    dtype=torch.long
                ),

            "label":
                torch.tensor(
                    semantic["label"],
                    dtype=torch.long
                )
        }


# ============================================================
# TRIMODAL FUSION MODEL
# ============================================================

class NIRMANTriModalFusion(nn.Module):

    def __init__(
        self,
        point_dim=256,
        visual_dim=1024,
        semantic_dim=256,
        num_classes=15
    ):

        super().__init__()

        total_dim = (
            point_dim +
            visual_dim +
            semantic_dim
        )

        self.fusion = nn.Sequential(

            nn.Linear(
                total_dim,
                1024
            ),

            nn.BatchNorm1d(
                1024
            ),

            nn.ReLU(),

            nn.Dropout(
                0.30
            ),

            nn.Linear(
                1024,
                512
            ),

            nn.BatchNorm1d(
                512
            ),

            nn.ReLU(),

            nn.Dropout(
                0.25
            )
        )

        self.classifier = nn.Sequential(

            nn.Linear(
                512,
                256
            ),

            nn.ReLU(),

            nn.Dropout(
                0.20
            ),

            nn.Linear(
                256,
                num_classes
            )
        )

    def forward(
        self,
        point_features,
        visual_features,
        semantic_features
    ):

        fused = torch.cat(
            [
                point_features,
                visual_features,
                semantic_features
            ],
            dim=1
        )

        fused = self.fusion(
            fused
        )

        logits = self.classifier(
            fused
        )

        return logits


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(csv_file):

    counts = np.zeros(
        NUM_CLASSES,
        dtype=np.float64
    )

    with open(
        csv_file,
        "r",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            label = row.get("label")

            if label in LABEL_TO_ID:

                idx = LABEL_TO_ID[label]

                counts[idx] += 1

    counts[
        counts == 0
    ] = 1

    weights = (
        counts.sum() /
        (
            NUM_CLASSES *
            counts
        )
    )

    return torch.tensor(
        weights,
        dtype=torch.float32
    )


# ============================================================
# FREEZE MODEL
# ============================================================

def freeze(model):

    model.eval()

    for parameter in model.parameters():

        parameter.requires_grad = False


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(
    batch,
    point_model,
    visual_model,
    semantic_model,
    device
):

    points = batch["points"].to(
        device
    )

    images = batch["images"].to(
        device
    )

    tokens = batch["tokens"].to(
        device
    )

    # --------------------------------------------------------
    # PointNet
    # --------------------------------------------------------

    point_features = pointnet_features(
        point_model,
        points
    )

    # --------------------------------------------------------
    # Multi-view
    # --------------------------------------------------------

    visual_features = multiview_features(
        visual_model,
        images
    )

    # --------------------------------------------------------
    # Semantic
    # --------------------------------------------------------

    with torch.no_grad():

        semantic_features = semantic_model(
            tokens
        )

    return (
        point_features,
        visual_features,
        semantic_features
    )


# ============================================================
# COLLATE FUNCTION
# ============================================================

def trimodal_collate(batch):

    points = torch.stack(
        [
            item["points"]
            for item in batch
        ]
    )

    images = torch.stack(
        [
            item["images"]
            for item in batch
        ]
    )

    tokens = torch.stack(
        [
            item["tokens"]
            for item in batch
        ]
    )

    labels = torch.stack(
        [
            item["label"]
            for item in batch
        ]
    )

    return {

        "points":
            points,

        "images":
            images,

        "tokens":
            tokens,

        "label":
            labels
    }


# ============================================================
# TRAINING
# ============================================================

def train_epoch(
    fusion_model,
    loader,
    point_model,
    visual_model,
    semantic_model,
    criterion,
    optimizer,
    device
):

    fusion_model.train()

    total_loss = 0.0

    correct = 0

    total = 0

    for batch in loader:

        labels = batch["label"].to(
            device
        )

        (
            point_features,
            visual_features,
            semantic_features
        ) = extract_features(
            batch,
            point_model,
            visual_model,
            semantic_model,
            device
        )

        optimizer.zero_grad()

        logits = fusion_model(
            point_features,
            visual_features,
            semantic_features
        )

        loss = criterion(
            logits,
            labels
        )

        loss.backward()

        optimizer.step()

        total_loss += (
            loss.item() *
            labels.size(0)
        )

        predictions = logits.argmax(
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    return (
        total_loss / max(total, 1),
        correct / max(total, 1)
    )


# ============================================================
# VALIDATION
# ============================================================

def validate(
    fusion_model,
    loader,
    point_model,
    visual_model,
    semantic_model,
    criterion,
    device
):

    fusion_model.eval()

    total_loss = 0.0

    correct = 0

    total = 0

    all_predictions = []

    all_labels = []

    with torch.no_grad():

        for batch in loader:

            labels = batch["label"].to(
                device
            )

            (
                point_features,
                visual_features,
                semantic_features
            ) = extract_features(
                batch,
                point_model,
                visual_model,
                semantic_model,
                device
            )

            logits = fusion_model(
                point_features,
                visual_features,
                semantic_features
            )

            loss = criterion(
                logits,
                labels
            )

            total_loss += (
                loss.item() *
                labels.size(0)
            )

            predictions = logits.argmax(
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

    accuracy = (
        correct /
        max(total, 1)
    )

    return (
        total_loss / max(total, 1),
        accuracy,
        all_labels,
        all_predictions
    )


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed()

    print("=" * 70)

    print(
        "NIRMAN TRI-MODAL FUSION TRAINING"
    )

    print("=" * 70)

    device = get_device()

    print(
        f"Device: {device}"
    )

    print(
        f"Project root: {PROJECT_ROOT}"
    )

    print()

    # --------------------------------------------------------
    # FILES
    # --------------------------------------------------------

    check_files()

    # --------------------------------------------------------
    # LABELS
    # --------------------------------------------------------

    load_labels()

    print()

    # --------------------------------------------------------
    # IMPORT DATASETS
    # --------------------------------------------------------

    from src.ml.point_dataset import (
        NIRMANPointCloudDataset
    )

    from src.ml.multiview_dataset import (
        NIRMANMultiViewDataset
    )

    # --------------------------------------------------------
    # MODELS
    # --------------------------------------------------------

    point_model = create_pointnet(
        device
    )

    visual_model = create_multiview(
        device
    )

    semantic_model, vocab = create_semantic(
        device
    )

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    print()
    print(
        "Loading training datasets..."
    )

    train_dataset = TriModalDataset(
        TRAIN_CSV,
        vocab,
        NIRMANPointCloudDataset,
        NIRMANMultiViewDataset
    )

    print(
        f"Training samples: "
        f"{len(train_dataset)}"
    )

    print()
    print(
        "Loading validation datasets..."
    )

    val_dataset = TriModalDataset(
        VAL_CSV,
        vocab,
        NIRMANPointCloudDataset,
        NIRMANMultiViewDataset
    )

    print(
        f"Validation samples: "
        f"{len(val_dataset)}"
    )

    # --------------------------------------------------------
    # DATALOADERS
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=trimodal_collate,
        pin_memory=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=trimodal_collate,
        pin_memory=False
    )

    # --------------------------------------------------------
    # FEATURE DIMENSION TEST
    # --------------------------------------------------------

    print()
    print(
        "Checking feature dimensions..."
    )

    sample_batch = next(
        iter(train_loader)
    )

    (
        point_features,
        visual_features,
        semantic_features
    ) = extract_features(
        sample_batch,
        point_model,
        visual_model,
        semantic_model,
        device
    )

    print(
        f"Point feature: "
        f"{tuple(point_features.shape)}"
    )

    print(
        f"Visual feature: "
        f"{tuple(visual_features.shape)}"
    )

    print(
        f"Semantic feature: "
        f"{tuple(semantic_features.shape)}"
    )

    if point_features.shape[1] != 256:

        raise RuntimeError(
            "PointNet feature dimension is not 256."
        )

    if visual_features.shape[1] != 1024:

        raise RuntimeError(
            "Visual feature dimension is not 1024."
        )

    if semantic_features.shape[1] != 256:

        raise RuntimeError(
            "Semantic feature dimension is not 256."
        )

    print(
        "✓ All feature dimensions verified"
    )

    # --------------------------------------------------------
    # FUSION MODEL
    # --------------------------------------------------------

    print()
    print(
        "Creating tri-modal fusion model..."
    )

    fusion_model = NIRMANTriModalFusion(
        point_dim=256,
        visual_dim=1024,
        semantic_dim=256,
        num_classes=15
    )

    fusion_model.to(device)

    trainable_parameters = sum(
        p.numel()
        for p in fusion_model.parameters()
        if p.requires_grad
    )

    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )

    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    class_weights = calculate_class_weights(
        TRAIN_CSV
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    print(
        "✓ Class-weighted loss enabled"
    )

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        fusion_model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    print()
    print("=" * 70)

    print(
        "STARTING TRI-MODAL TRAINING"
    )

    print("=" * 70)

    best_accuracy = -1.0

    best_loss = float("inf")

    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    for epoch in range(
        1,
        NUM_EPOCHS + 1
    ):

        train_loss, train_acc = train_epoch(
            fusion_model,
            train_loader,
            point_model,
            visual_model,
            semantic_model,
            criterion,
            optimizer,
            device
        )

        val_loss, val_acc, _, _ = validate(
            fusion_model,
            val_loader,
            point_model,
            visual_model,
            semantic_model,
            criterion,
            device
        )

        current_lr = optimizer.param_groups[0][
            "lr"
        ]

        print(
            f"Epoch {epoch:02d}/{NUM_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "learning_rate": current_lr
            }
        )

        scheduler.step(
            val_acc
        )

        # ----------------------------------------------------
        # BEST CHECKPOINT
        # ----------------------------------------------------

        if val_acc > best_accuracy:

            best_accuracy = val_acc

            best_loss = val_loss

            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict":
                        fusion_model.state_dict(),

                    "num_classes":
                        NUM_CLASSES,

                    "point_feature_dim":
                        POINT_FEATURE_DIM,

                    "visual_feature_dim":
                        VISUAL_FEATURE_DIM,

                    "semantic_feature_dim":
                        SEMANTIC_FEATURE_DIM,

                    "fusion_feature_dim":
                        FUSION_FEATURE_DIM,

                    "epoch":
                        epoch,

                    "val_loss":
                        val_loss,

                    "val_accuracy":
                        val_acc,

                    "active_labels":
                        ACTIVE_LABELS
                },
                BEST_CHECKPOINT
            )

            print(
                "  ✓ Best tri-modal checkpoint saved"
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

    # --------------------------------------------------------
    # FINAL CHECKPOINT
    # --------------------------------------------------------

    torch.save(
        {
            "model_state_dict":
                fusion_model.state_dict(),

            "num_classes":
                NUM_CLASSES,

            "point_feature_dim":
                POINT_FEATURE_DIM,

            "visual_feature_dim":
                VISUAL_FEATURE_DIM,

            "semantic_feature_dim":
                SEMANTIC_FEATURE_DIM,

            "fusion_feature_dim":
                FUSION_FEATURE_DIM,

            "epoch":
                epoch,

            "best_epoch":
                best_epoch,

            "best_val_loss":
                best_loss,

            "best_val_accuracy":
                best_accuracy,

            "active_labels":
                ACTIVE_LABELS
        },
        FINAL_CHECKPOINT
    )

    # --------------------------------------------------------
    # HISTORY
    # --------------------------------------------------------

    with open(
        HISTORY_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            history,
            f,
            indent=2
        )

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    print()
    print("=" * 70)

    print(
        "NIRMAN TRI-MODAL TRAINING COMPLETE"
    )

    print("=" * 70)

    print(
        f"Best epoch: "
        f"{best_epoch}"
    )

    print(
        f"Best validation loss: "
        f"{best_loss}"
    )

    print(
        f"Best validation accuracy: "
        f"{best_accuracy}"
    )

    print(
        f"Best checkpoint: "
        f"{BEST_CHECKPOINT}"
    )

    print(
        f"Final checkpoint: "
        f"{FINAL_CHECKPOINT}"
    )

    print(
        f"Training history: "
        f"{HISTORY_FILE}"
    )

    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()