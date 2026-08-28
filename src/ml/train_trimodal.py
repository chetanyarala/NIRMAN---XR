"""
======================================================================
NIRMAN TRI-MODAL FUSION TRAINING
======================================================================

Three modalities:

1. Point cloud
       PLY -> PointNet -> 256-D

2. 12 RGB views
       PNGs -> MultiView ResNet -> 1024-D

3. BIM / IFC semantics
       PostgreSQL semantic data
       -> character vocabulary encoding
       -> SemanticEncoder -> 256-D

Fusion:

    256 + 1024 + 256
            |
            v
      Gated Fusion
            |
            v
       15 IFC classes

Run from project root:

    python -m src.ml.train_trimodal

or:

    /Users/reddyamar/NIRMAN-XR/.venv/bin/python \
        /Users/reddyamar/NIRMAN-XR/src/ml/train_trimodal.py

======================================================================
IMPORTANT FIXES
======================================================================

This version fixes:

1. "No module named src"
2. Wrong PointNet import
3. Wrong MultiViewResNet class name
4. Wrong SemanticEncoder class name
5. Semantic checkpoint architecture mismatch
6. labels.json containing 16 classes while active dataset has 15
7. NIRMANSemanticDataset(csv_path=...) mismatch
8. Semantic dataset returning no token_ids
9. torch.ones_like(None)
10. Binary PLY loading through plyfile
11. Feature dimension verification
12. Object-hash based tri-modal alignment

The semantic text is encoded HERE using the vocabulary saved in
semantic_best.pt. We do NOT modify semantic_model.py or retrain the
semantic encoder.
======================================================================
"""

# ======================================================================
# STANDARD LIBRARIES
# ======================================================================

import os
import sys
import csv
import json
import random
from pathlib import Path


# ======================================================================
# PROJECT ROOT / IMPORT FIX
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Make both of these import styles work:
#
#     python -m src.ml.train_trimodal
#
# and:
#
#     python src/ml/train_trimodal.py
#
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

ML_DIR = PROJECT_ROOT / "src" / "ml"

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))


# ======================================================================
# THIRD-PARTY
# ======================================================================

import numpy as np

from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

from torchvision import transforms


# ======================================================================
# NIRMAN DATASETS / MODELS
# ======================================================================

from src.ml.pointcloud_dataset import (
    NIRMANPointCloudDataset
)

from src.ml.multiview_dataset import (
    NIRMANMultiViewDataset
)

from src.ml.semantic_dataset import (
    NIRMANSemanticDataset
)

from src.ml.pointnet_model import (
    PointNet
)

from src.ml.multiview_model import (
    NIRMANMultiViewResNet
)

from src.ml.semantic_model import (
    SemanticEncoder
)


# ======================================================================
# PATHS
# ======================================================================

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
)

TRAIN_CSV = (
    DATA_DIR
    / "balanced_train.csv"
)

VAL_CSV = (
    DATA_DIR
    / "balanced_validation.csv"
)

LABEL_FILE = (
    DATA_DIR
    / "labels.json"
)

POINTNET_CHECKPOINT = (
    MODEL_DIR
    / "pointnet_best.pt"
)

MULTIVIEW_CHECKPOINT = (
    MODEL_DIR
    / "multiview_resnet_best.pt"
)

SEMANTIC_CHECKPOINT = (
    MODEL_DIR
    / "semantic_best.pt"
)

TRIMODAL_BEST = (
    MODEL_DIR
    / "nirman_trimodal_best.pt"
)

TRIMODAL_FINAL = (
    MODEL_DIR
    / "nirman_trimodal_final.pt"
)

TRIMODAL_HISTORY = (
    MODEL_DIR
    / "nirman_trimodal_history.json"
)


# ======================================================================
# CONFIGURATION
# ======================================================================

NUM_CLASSES = 15

NUM_VIEWS = 12

IMAGE_SIZE = 224

NUM_POINTS = 2048

MAX_TEXT_LENGTH = 2048

BATCH_SIZE = 4

NUM_WORKERS = 0

EPOCHS = 30

LEARNING_RATE = 1e-3

WEIGHT_DECAY = 1e-4

PATIENCE = 7

SEED = 42


# ======================================================================
# DEVICE
# ======================================================================

if torch.backends.mps.is_available():

    DEVICE = torch.device("mps")

elif torch.cuda.is_available():

    DEVICE = torch.device("cuda")

else:

    DEVICE = torch.device("cpu")


# ======================================================================
# REPRODUCIBILITY
# ======================================================================

def seed_everything(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ======================================================================
# FILE VALIDATION
# ======================================================================

def require_file(path):

    path = Path(path)

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )


# ======================================================================
# LABEL LOADING
# ======================================================================

def load_labels():

    with open(
        LABEL_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    # --------------------------------------------------------------
    # Extract label mapping.
    # --------------------------------------------------------------

    if isinstance(data, dict):

        if "label_to_id" in data:

            raw = data["label_to_id"]

            label_to_id = {
                str(k): int(v)
                for k, v in raw.items()
            }

        elif "id_to_label" in data:

            raw = data["id_to_label"]

            label_to_id = {
                str(v): int(k)
                for k, v in raw.items()
            }

        elif "classes" in data:

            classes = data["classes"]

            if isinstance(classes, dict):

                label_to_id = {
                    str(k): int(v)
                    for k, v in classes.items()
                }

            else:

                label_to_id = {
                    str(name): i
                    for i, name in enumerate(classes)
                }

        else:

            label_to_id = {}

            for key, value in data.items():

                try:

                    label_to_id[
                        str(key)
                    ] = int(value)

                except Exception:

                    pass

    elif isinstance(data, list):

        label_to_id = {
            str(name): i
            for i, name in enumerate(data)
        }

    else:

        raise RuntimeError(
            "Unsupported labels.json format."
        )

    if not label_to_id:

        raise RuntimeError(
            "Could not extract labels from labels.json."
        )

    # --------------------------------------------------------------
    # IMPORTANT:
    #
    # labels.json currently contains:
    #
    #   16 classes
    #
    # but the trained models use:
    #
    #   15 active classes
    #
    # IfcOutlet is excluded.
    # --------------------------------------------------------------

    excluded = {
        "IfcOutlet"
    }

    preferred_order = [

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

    active_names = [

        name
        for name in label_to_id
        if name not in excluded
    ]

    if all(
        name in active_names
        for name in preferred_order
    ):

        classes = preferred_order

    else:

        classes = sorted(
            active_names,
            key=lambda name: label_to_id[name]
        )

    if len(classes) != NUM_CLASSES:

        raise RuntimeError(
            f"Expected {NUM_CLASSES} active classes, "
            f"found {len(classes)}.\n"
            f"Classes: {classes}"
        )

    new_label_to_id = {
        name: index
        for index, name in enumerate(classes)
    }

    print()

    print(
        f"Original labels.json classes: "
        f"{len(label_to_id)}"
    )

    print(
        "Excluded classes:"
    )

    for name in sorted(
        set(label_to_id)
        - set(classes)
    ):

        print(
            f"  {name}"
        )

    print()

    print(
        f"Active classes: {len(classes)}"
    )

    for index, name in enumerate(classes):

        print(
            f"  {index:2d} {name}"
        )

    return (
        new_label_to_id,
        classes
    )


# ======================================================================
# CHECKPOINT LOADER
# ======================================================================

def load_checkpoint(path):

    path = Path(path)

    require_file(path)

    print()

    print(
        "Loading checkpoint:"
    )

    print(path)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    if not isinstance(
        checkpoint,
        dict
    ):

        raise RuntimeError(
            f"Unexpected checkpoint type: "
            f"{type(checkpoint)}"
        )

    if "model_state_dict" in checkpoint:

        state = checkpoint[
            "model_state_dict"
        ]

    elif "state_dict" in checkpoint:

        state = checkpoint[
            "state_dict"
        ]

    else:

        state = checkpoint

    print(
        "✓ Checkpoint loaded"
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

    return (
        checkpoint,
        state
    )


# ======================================================================
# SAFE WEIGHT LOADING
# ======================================================================

def load_matching_weights(
    model,
    checkpoint_state,
    prefixes=()
):

    model_state = (
        model.state_dict()
    )

    compatible = {}

    for checkpoint_key, value in (
        checkpoint_state.items()
    ):

        if not torch.is_tensor(value):

            continue

        candidates = [
            checkpoint_key
        ]

        for prefix in prefixes:

            if checkpoint_key.startswith(
                prefix
            ):

                candidates.append(
                    checkpoint_key[
                        len(prefix):
                    ]
                )

        for candidate in candidates:

            if candidate not in model_state:

                continue

            if (
                model_state[candidate].shape
                != value.shape
            ):

                continue

            compatible[
                candidate
            ] = value

            break

    if not compatible:

        raise RuntimeError(
            "No compatible parameters found "
            "for model checkpoint."
        )

    model_state.update(
        compatible
    )

    model.load_state_dict(
        model_state,
        strict=True
    )

    return len(
        compatible
    )


# ======================================================================
# PLY LOADER
# ======================================================================

def load_ply_points(
    path,
    num_points=NUM_POINTS
):

    path = Path(path)

    if not path.exists():

        raise FileNotFoundError(
            f"PLY file not found:\n{path}"
        )

    # --------------------------------------------------------------
    # plyfile is required for binary PLY.
    # --------------------------------------------------------------

    try:

        from plyfile import (
            PlyData
        )

    except ImportError as exc:

        raise RuntimeError(
            "\nThe 'plyfile' package is required "
            "to read NIRMAN binary PLY files.\n\n"
            "Install it with:\n"
            "python -m pip install plyfile\n"
        ) from exc

    # --------------------------------------------------------------
    # Read PLY.
    # --------------------------------------------------------------

    try:

        ply = PlyData.read(
            str(path)
        )

    except Exception as exc:

        raise RuntimeError(
            f"Failed to read PLY:\n{path}\n\n"
            f"Error: {exc}"
        ) from exc

    if "vertex" not in ply:

        raise RuntimeError(
            f"PLY has no vertex element:\n{path}"
        )

    vertex = ply["vertex"]

    required_fields = [
        "x",
        "y",
        "z"
    ]

    for field in required_fields:

        if field not in vertex.data.dtype.names:

            raise RuntimeError(
                f"PLY is missing vertex field "
                f"'{field}':\n{path}"
            )

    xyz = np.column_stack(
        [
            vertex["x"],
            vertex["y"],
            vertex["z"]
        ]
    ).astype(
        np.float32
    )

    if xyz.ndim != 2:

        raise RuntimeError(
            f"Invalid point cloud shape: "
            f"{xyz.shape}"
        )

    if xyz.shape[0] == 0:

        raise RuntimeError(
            f"PLY contains zero vertices:\n{path}"
        )

    # --------------------------------------------------------------
    # Remove NaN / Inf.
    # --------------------------------------------------------------

    xyz = xyz[
        np.isfinite(xyz).all(
            axis=1
        )
    ]

    if len(xyz) == 0:

        raise RuntimeError(
            f"No finite points in:\n{path}"
        )

    # --------------------------------------------------------------
    # Center.
    # --------------------------------------------------------------

    xyz = (
        xyz
        - xyz.mean(
            axis=0,
            keepdims=True
        )
    )

    # --------------------------------------------------------------
    # Scale.
    # --------------------------------------------------------------

    scale = np.max(
        np.linalg.norm(
            xyz,
            axis=1
        )
    )

    if scale > 1e-8:

        xyz = xyz / scale

    # --------------------------------------------------------------
    # Sample / pad.
    # --------------------------------------------------------------

    n = len(xyz)

    if n >= num_points:

        indices = np.random.choice(
            n,
            num_points,
            replace=False
        )

    else:

        indices = np.random.choice(
            n,
            num_points,
            replace=True
        )

    xyz = xyz[
        indices
    ]

    # --------------------------------------------------------------
    # [N, 3] -> [3, N]
    # --------------------------------------------------------------

    xyz = xyz.T

    return torch.from_numpy(
        xyz.astype(
            np.float32
        )
    )


# ======================================================================
# IMAGE TRANSFORMS
# ======================================================================

def create_transform(
    training=False
):

    if training:

        return transforms.Compose(
            [

                transforms.Resize(
                    (
                        IMAGE_SIZE,
                        IMAGE_SIZE
                    )
                ),

                transforms.RandomHorizontalFlip(
                    p=0.5
                ),

                transforms.RandomRotation(
                    degrees=10
                ),

                transforms.ColorJitter(
                    brightness=0.15,
                    contrast=0.15
                ),

                transforms.ToTensor(),

                transforms.Normalize(
                    mean=[
                        0.485,
                        0.456,
                        0.406
                    ],
                    std=[
                        0.229,
                        0.224,
                        0.225
                    ]
                ),
            ]
        )

    return transforms.Compose(
        [

            transforms.Resize(
                (
                    IMAGE_SIZE,
                    IMAGE_SIZE
                )
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=[
                    0.485,
                    0.456,
                    0.406
                ],
                std=[
                    0.229,
                    0.224,
                    0.225
                ]
            ),
        ]
    )


# ======================================================================
# TRI-MODAL DATASET
# ======================================================================

class TriModalDataset(
    Dataset
):

    """
    Complete tri-modal dataset.

    IMPORTANT:

    We do NOT call:

        semantic_dataset[index]

    for token IDs.

    NIRMANSemanticDataset stores the actual semantic records in:

        semantic_dataset.samples

    and creates the exact text using:

        semantic_dataset._build_text(sample)

    We then encode that text using the vocabulary saved inside
    semantic_best.pt.

    This completely eliminates the previous:

        torch.ones_like(None)

    error.
    """

    def __init__(
        self,
        csv_file,
        label_to_id,
        semantic_vocab,
        training=False
    ):

        self.csv_file = Path(
            csv_file
        )

        self.label_to_id = (
            label_to_id
        )

        self.semantic_vocab = (
            semantic_vocab
        )

        self.training = training

        # ----------------------------------------------------------
        # Load CSV.
        # ----------------------------------------------------------

        with open(
            self.csv_file,
            "r",
            encoding="utf-8"
        ) as f:

            reader = csv.DictReader(
                f
            )

            self.rows = [

                row

                for row in reader

                if row.get("label")
                in self.label_to_id

            ]

        if not self.rows:

            raise RuntimeError(
                f"No valid samples found in:\n"
                f"{self.csv_file}"
            )

        # ----------------------------------------------------------
        # Image transform.
        # ----------------------------------------------------------

        self.transform = (
            create_transform(
                training
            )
        )

        # ----------------------------------------------------------
        # Load semantic database records.
        # ----------------------------------------------------------

        print(
            "Loading semantic database records..."
        )

        self.semantic_dataset = (
            NIRMANSemanticDataset(
                csv_file=self.csv_file,
                label_to_id=self.label_to_id,
                max_text_length=MAX_TEXT_LENGTH
            )
        )

        # ----------------------------------------------------------
        # Map object_hash -> semantic sample.
        # ----------------------------------------------------------

        self.semantic_by_hash = {}

        for sample in (
            self.semantic_dataset.samples
        ):

            object_hash = sample.get(
                "object_hash"
            )

            if object_hash:

                self.semantic_by_hash[
                    object_hash
                ] = sample

        # ----------------------------------------------------------
        # Keep only rows with semantic data.
        # ----------------------------------------------------------

        valid_rows = []

        for row in self.rows:

            object_hash = row.get(
                "object_hash"
            )

            if (
                object_hash
                in self.semantic_by_hash
            ):

                valid_rows.append(
                    row
                )

        self.rows = valid_rows

        if not self.rows:

            raise RuntimeError(
                "No CSV rows could be matched "
                "with semantic records."
            )

        print(
            f"TriModalDataset loaded: "
            f"{len(self.rows)} samples"
        )

    # ==================================================================
    # LENGTH
    # ==================================================================

    def __len__(self):

        return len(
            self.rows
        )

    # ==================================================================
    # PATH RESOLUTION
    # ==================================================================

    def resolve_path(
        self,
        raw_path
    ):

        if raw_path is None:

            raise FileNotFoundError(
                "Path is None."
            )

        path = Path(
            str(raw_path).strip()
        )

        if path.is_absolute():

            return path

        return (
            PROJECT_ROOT
            / path
        )

    # ==================================================================
    # IMAGE LOADING
    # ==================================================================

    def load_images(
        self,
        row
    ):

        images = []

        for view_index in range(
            1,
            NUM_VIEWS + 1
        ):

            column = (
                f"png_view_{view_index:02d}"
            )

            raw_path = row.get(
                column
            )

            if not raw_path:

                raise FileNotFoundError(
                    f"Missing {column} "
                    f"for object "
                    f"{row.get('object_hash')}"
                )

            path = self.resolve_path(
                raw_path
            )

            if not path.exists():

                raise FileNotFoundError(
                    f"Image not found:\n"
                    f"{path}"
                )

            try:

                image = (
                    Image.open(
                        path
                    )
                    .convert("RGB")
                )

            except Exception as exc:

                raise RuntimeError(
                    f"Could not open image:\n"
                    f"{path}\n"
                    f"Error: {exc}"
                ) from exc

            image = self.transform(
                image
            )

            images.append(
                image
            )

        images = torch.stack(
            images,
            dim=0
        )

        if images.shape[0] != NUM_VIEWS:

            raise RuntimeError(
                f"Expected {NUM_VIEWS} "
                f"views, got "
                f"{images.shape[0]}"
            )

        return images

    # ==================================================================
    # SEMANTIC TOKENIZATION
    # ==================================================================

    def encode_semantic_text(
        self,
        semantic_sample
    ):

        # --------------------------------------------------------------
        # Build exactly the same semantic text representation used
        # by NIRMANSemanticDataset.
        # --------------------------------------------------------------

        text = (
            self.semantic_dataset
            ._build_text(
                semantic_sample
            )
        )

        if text is None:

            raise RuntimeError(
                "Semantic text is None."
            )

        text = str(
            text
        )

        # --------------------------------------------------------------
        # Truncate to training sequence length.
        # --------------------------------------------------------------

        text = text[
            :MAX_TEXT_LENGTH
        ]

        pad_id = int(
            self.semantic_vocab.get(
                "<PAD>",
                0
            )
        )

        unk_id = int(
            self.semantic_vocab.get(
                "<UNK>",
                1
            )
        )

        # --------------------------------------------------------------
        # Character-level encoding.
        #
        # This matches the vocabulary construction in
        # semantic_dataset.py, where each character becomes one token.
        # --------------------------------------------------------------

        ids = [

            int(
                self.semantic_vocab.get(
                    character,
                    unk_id
                )
            )

            for character in text

        ]

        # --------------------------------------------------------------
        # Pad.
        # --------------------------------------------------------------

        if len(ids) < MAX_TEXT_LENGTH:

            ids.extend(
                [
                    pad_id
                ]
                * (
                    MAX_TEXT_LENGTH
                    - len(ids)
                )
            )

        else:

            ids = ids[
                :MAX_TEXT_LENGTH
            ]

        # --------------------------------------------------------------
        # Attention mask.
        #
        # Real characters = 1
        # Padding = 0
        # --------------------------------------------------------------

        token_ids = torch.tensor(
            ids,
            dtype=torch.long
        )

        attention_mask = (
            token_ids != pad_id
        ).long()

        # --------------------------------------------------------------
        # Safety validation.
        # --------------------------------------------------------------

        if token_ids.shape != (
            MAX_TEXT_LENGTH,
        ):

            raise RuntimeError(
                f"Invalid token shape: "
                f"{tuple(token_ids.shape)}"
            )

        if attention_mask.shape != (
            MAX_TEXT_LENGTH,
        ):

            raise RuntimeError(
                f"Invalid attention mask shape: "
                f"{tuple(attention_mask.shape)}"
            )

        return (
            token_ids,
            attention_mask
        )

    # ==================================================================
    # GET ITEM
    # ==================================================================

    def __getitem__(
        self,
        index
    ):

        row = self.rows[
            index
        ]

        object_hash = row.get(
            "object_hash"
        )

        # --------------------------------------------------------------
        # POINT CLOUD
        # --------------------------------------------------------------

        ply_path = row.get(
            "ply_path"
        )

        if not ply_path:

            raise RuntimeError(
                f"No ply_path for "
                f"{object_hash}"
            )

        points = load_ply_points(
            self.resolve_path(
                ply_path
            ),
            NUM_POINTS
        )

        # --------------------------------------------------------------
        # IMAGES
        # --------------------------------------------------------------

        images = self.load_images(
            row
        )

        # --------------------------------------------------------------
        # SEMANTICS
        # --------------------------------------------------------------

        if object_hash not in (
            self.semantic_by_hash
        ):

            raise RuntimeError(
                f"Semantic data missing for "
                f"object_hash={object_hash}"
            )

        semantic_sample = (
            self.semantic_by_hash[
                object_hash
            ]
        )

        token_ids, attention_mask = (
            self.encode_semantic_text(
                semantic_sample
            )
        )

        # --------------------------------------------------------------
        # LABEL
        # --------------------------------------------------------------

        label_name = row.get(
            "label"
        )

        if label_name not in (
            self.label_to_id
        ):

            raise RuntimeError(
                f"Unknown label: "
                f"{label_name}"
            )

        label = self.label_to_id[
            label_name
        ]

        # --------------------------------------------------------------
        # Final sample.
        # --------------------------------------------------------------

        return {

            "points":
                points,

            "images":
                images,

            "token_ids":
                token_ids,

            "attention_mask":
                attention_mask,

            "label":
                torch.tensor(
                    label,
                    dtype=torch.long
                ),

            "object_hash":
                object_hash,

            "label_name":
                label_name
        }


# ======================================================================
# COLLATE
# ======================================================================

def trimodal_collate(
    batch
):

    return {

        "points":
            torch.stack(
                [
                    item["points"]
                    for item in batch
                ]
            ),

        "images":
            torch.stack(
                [
                    item["images"]
                    for item in batch
                ]
            ),

        "token_ids":
            torch.stack(
                [
                    item["token_ids"]
                    for item in batch
                ]
            ),

        "attention_mask":
            torch.stack(
                [
                    item["attention_mask"]
                    for item in batch
                ]
            ),

        "labels":
            torch.stack(
                [
                    item["label"]
                    for item in batch
                ]
            )
    }


# ======================================================================
# POINTNET FEATURE EXTRACTOR
# ======================================================================

class PointNetFeatureExtractor(
    nn.Module
):

    """
    Original PointNet:

        input
          |
        Conv1
          |
        Conv2
          |
        Conv3
          |
      MaxPool
          |
        256-D
    """

    def __init__(
        self,
        checkpoint_path
    ):

        super().__init__()

        print()

        print(
            "Creating PointNet..."
        )

        self.model = PointNet(
            num_classes=16
        )

        checkpoint, state = (
            load_checkpoint(
                checkpoint_path
            )
        )

        loaded = load_matching_weights(
            self.model,
            state,
            prefixes=(
                "module.",
            )
        )

        print(
            f"✓ PointNet: loaded "
            f"{loaded} compatible tensors"
        )

        self.model.to(
            DEVICE
        )

        self.model.eval()

        for parameter in (
            self.model.parameters()
        ):

            parameter.requires_grad = False

    @torch.no_grad()
    def forward(
        self,
        points
    ):

        x = self.model.conv1(
            points
        )

        x = self.model.bn1(
            x
        )

        x = F.relu(
            x
        )

        x = self.model.conv2(
            x
        )

        x = self.model.bn2(
            x
        )

        x = F.relu(
            x
        )

        x = self.model.conv3(
            x
        )

        x = self.model.bn3(
            x
        )

        x = F.relu(
            x
        )

        x = torch.max(
            x,
            dim=2
        ).values

        if x.shape[1] != 256:

            raise RuntimeError(
                f"PointNet feature dimension "
                f"is {x.shape[1]}, expected 256."
            )

        return x


# ======================================================================
# MULTI-VIEW FEATURE EXTRACTOR
# ======================================================================

class MultiViewFeatureExtractor(
    nn.Module
):

    """
    Original Multi-view model:

        12 images
           |
       shared CNN
           |
        12 x 512
           |
       mean + max
           |
         1024
    """

    def __init__(
        self,
        checkpoint_path
    ):

        super().__init__()

        print()

        print(
            "Creating Multi-view ResNet..."
        )

        self.model = (
            NIRMANMultiViewResNet(
                num_classes=NUM_CLASSES,
                pretrained=False,
                freeze_backbone=False
            )
        )

        checkpoint, state = (
            load_checkpoint(
                checkpoint_path
            )
        )

        loaded = load_matching_weights(
            self.model,
            state,
            prefixes=(
                "module.",
            )
        )

        print(
            f"✓ Multi-view ResNet: "
            f"loaded {loaded} "
            f"compatible tensors"
        )

        self.model.to(
            DEVICE
        )

        self.model.eval()

        for parameter in (
            self.model.parameters()
        ):

            parameter.requires_grad = False

    @torch.no_grad()
    def forward(
        self,
        images
    ):

        if images.ndim != 5:

            raise RuntimeError(
                f"Expected image tensor "
                f"[B,12,3,H,W], got "
                f"{tuple(images.shape)}"
            )

        batch_size = (
            images.shape[0]
        )

        num_views = (
            images.shape[1]
        )

        channels = (
            images.shape[2]
        )

        if num_views != NUM_VIEWS:

            raise RuntimeError(
                f"Expected {NUM_VIEWS} "
                f"views, got {num_views}"
            )

        if channels != 3:

            raise RuntimeError(
                f"Expected 3 image channels, "
                f"got {channels}"
            )

        # --------------------------------------------------------------
        # [B,12,3,H,W]
        #
        # ->
        #
        # [B*12,3,H,W]
        # --------------------------------------------------------------

        merged = images.reshape(
            batch_size * num_views,
            images.shape[2],
            images.shape[3],
            images.shape[4]
        )

        features = self.model.backbone(
            merged
        )

        # --------------------------------------------------------------
        # Expected:
        #
        # [B*12,512]
        # --------------------------------------------------------------

        if features.ndim != 2:

            raise RuntimeError(
                f"Unexpected visual backbone "
                f"shape: {tuple(features.shape)}"
            )

        feature_dim = (
            features.shape[1]
        )

        features = features.reshape(
            batch_size,
            num_views,
            feature_dim
        )

        mean_features = (
            features.mean(
                dim=1
            )
        )

        max_features = (
            features.max(
                dim=1
            ).values
        )

        fused = torch.cat(
            [
                mean_features,
                max_features
            ],
            dim=1
        )

        if fused.shape[1] != 1024:

            raise RuntimeError(
                f"Multi-view feature dimension "
                f"is {fused.shape[1]}, "
                f"expected 1024."
            )

        return fused


# ======================================================================
# SEMANTIC FEATURE EXTRACTOR
# ======================================================================

class SemanticFeatureExtractor(
    nn.Module
):

    """
    Loads the EXACT architecture used by semantic_best.pt.

    Checkpoint inspection established:

        vocabulary = 143
        embedding  = 128
        LSTM       = 128 hidden
        layers     = 2
        bidirectional = True
        output     = 256

    The checkpoint contains:

        encoder.embedding.*
        encoder.encoder.*
        encoder.attention.*
        encoder.projection.*

        classifier.*

    We load only the encoder.
    """

    def __init__(
        self,
        checkpoint_path
    ):

        super().__init__()

        print()

        print(
            "Creating Semantic Encoder..."
        )

        checkpoint, state = (
            load_checkpoint(
                checkpoint_path
            )
        )

        vocab = checkpoint.get(
            "vocab"
        )

        if vocab is None:

            raise RuntimeError(
                "semantic_best.pt does not contain "
                "the required vocabulary."
            )

        vocab_size = int(
            checkpoint.get(
                "vocab_size",
                len(vocab)
            )
        )

        if vocab_size != len(vocab):

            print(
                "WARNING: checkpoint vocab_size "
                f"({vocab_size}) != "
                f"len(vocab) ({len(vocab)})"
            )

        print(
            f"  Vocabulary size: "
            f"{len(vocab)}"
        )

        print(
            "  Embedding dimension: 128"
        )

        print(
            "  LSTM hidden size: 128"
        )

        print(
            "  Bidirectional: True"
        )

        print(
            "  Output dimension: 256"
        )

        # --------------------------------------------------------------
        # EXACT SemanticEncoder architecture.
        # --------------------------------------------------------------

        self.model = SemanticEncoder(

            vocab_size=vocab_size,

            embedding_dim=128,

            hidden_dim=128,

            output_dim=256,

            num_layers=2,

            dropout=0.25,

            pad_idx=0
        )

        # --------------------------------------------------------------
        # semantic_best.pt is a SemanticClassifier checkpoint.
        #
        # Therefore:
        #
        # encoder.embedding.weight
        #
        # must become:
        #
        # embedding.weight
        # --------------------------------------------------------------

        encoder_state = {}

        for key, value in (
            state.items()
        ):

            if not key.startswith(
                "encoder."
            ):

                continue

            new_key = key[
                len("encoder.") :
            ]

            encoder_state[
                new_key
            ] = value

        if not encoder_state:

            raise RuntimeError(
                "No encoder parameters found "
                "inside semantic checkpoint."
            )

        model_state = (
            self.model.state_dict()
        )

        compatible = {}

        for key, value in (
            encoder_state.items()
        ):

            if key not in model_state:

                continue

            if (
                model_state[key].shape
                != value.shape
            ):

                print(
                    "Semantic shape mismatch:"
                )

                print(
                    f"  {key}"
                )

                print(
                    f"  checkpoint: "
                    f"{tuple(value.shape)}"
                )

                print(
                    f"  model: "
                    f"{tuple(model_state[key].shape)}"
                )

                continue

            compatible[
                key
            ] = value

        missing = [

            key

            for key in model_state

            if key not in compatible

        ]

        if missing:

            print()

            print(
                "Missing semantic encoder "
                "parameters:"
            )

            for key in missing:

                print(
                    f"  {key}"
                )

            raise RuntimeError(
                "Semantic checkpoint does not match "
                "the current SemanticEncoder architecture."
            )

        self.model.load_state_dict(
            compatible,
            strict=True
        )

        self.model.to(
            DEVICE
        )

        self.model.eval()

        for parameter in (
            self.model.parameters()
        ):

            parameter.requires_grad = False

        self.vocab = vocab

        print(
            "✓ Semantic Encoder loaded "
            "and frozen"
        )

        print(
            f"  Compatible tensors: "
            f"{len(compatible)}"
        )

        print(
            "  Feature dimension: 256"
        )

    @torch.no_grad()
    def forward(
        self,
        token_ids,
        attention_mask
    ):

        if token_ids is None:

            raise RuntimeError(
                "Semantic token_ids is None. "
                "This should never happen."
            )

        if attention_mask is None:

            raise RuntimeError(
                "Semantic attention_mask is None. "
                "This should never happen."
            )

        features = self.model(
            token_ids,
            attention_mask
        )

        if features.shape[1] != 256:

            raise RuntimeError(
                f"Semantic feature dimension "
                f"is {features.shape[1]}, "
                f"expected 256."
            )

        return features


# ======================================================================
# GATED TRI-MODAL FUSION
# ======================================================================

class GatedTriModalFusion(
    nn.Module
):

    """
    Point:
        256 -> 256

    Visual:
        1024 -> 256

    Semantic:
        256 -> 256

    Three learned gates determine the contribution of:

        point
        visual
        semantic

    Final:
        256 -> 256 -> 128 -> 15
    """

    def __init__(
        self,
        point_dim=256,
        visual_dim=1024,
        semantic_dim=256,
        num_classes=15
    ):

        super().__init__()

        # --------------------------------------------------------------
        # Point projection.
        # --------------------------------------------------------------

        self.point_projection = nn.Sequential(

            nn.Linear(
                point_dim,
                256
            ),

            nn.BatchNorm1d(
                256
            ),

            nn.ReLU(),

            nn.Dropout(
                0.10
            )
        )

        # --------------------------------------------------------------
        # Visual projection.
        # --------------------------------------------------------------

        self.visual_projection = nn.Sequential(

            nn.Linear(
                visual_dim,
                256
            ),

            nn.BatchNorm1d(
                256
            ),

            nn.ReLU(),

            nn.Dropout(
                0.10
            )
        )

        # --------------------------------------------------------------
        # Semantic projection.
        # --------------------------------------------------------------

        self.semantic_projection = nn.Sequential(

            nn.Linear(
                semantic_dim,
                256
            ),

            nn.BatchNorm1d(
                256
            ),

            nn.ReLU(),

            nn.Dropout(
                0.10
            )
        )

        # --------------------------------------------------------------
        # Gate.
        # --------------------------------------------------------------

        self.gate = nn.Sequential(

            nn.Linear(
                256 * 3,
                256
            ),

            nn.ReLU(),

            nn.Dropout(
                0.20
            ),

            nn.Linear(
                256,
                3
            )
        )

        # --------------------------------------------------------------
        # Classifier.
        # --------------------------------------------------------------

        self.classifier = nn.Sequential(

            nn.Linear(
                256,
                256
            ),

            nn.BatchNorm1d(
                256
            ),

            nn.ReLU(),

            nn.Dropout(
                0.35
            ),

            nn.Linear(
                256,
                128
            ),

            nn.ReLU(),

            nn.Dropout(
                0.20
            ),

            nn.Linear(
                128,
                num_classes
            )
        )

    def forward(
        self,
        point_features,
        visual_features,
        semantic_features
    ):

        p = self.point_projection(
            point_features
        )

        v = self.visual_projection(
            visual_features
        )

        s = self.semantic_projection(
            semantic_features
        )

        combined = torch.cat(
            [
                p,
                v,
                s
            ],
            dim=1
        )

        gate_logits = self.gate(
            combined
        )

        gates = torch.softmax(
            gate_logits,
            dim=1
        )

        fused = (

            p
            * gates[:, 0:1]

            +

            v
            * gates[:, 1:2]

            +

            s
            * gates[:, 2:3]

        )

        logits = self.classifier(
            fused
        )

        return (
            logits,
            gates
        )


# ======================================================================
# CLASS WEIGHTS
# ======================================================================

def calculate_class_weights(
    dataset,
    num_classes
):

    counts = np.zeros(
        num_classes,
        dtype=np.float32
    )

    for row in dataset.rows:

        label_name = row.get(
            "label"
        )

        if label_name not in (
            dataset.label_to_id
        ):

            continue

        label_id = dataset.label_to_id[
            label_name
        ]

        counts[
            label_id
        ] += 1

    counts = np.maximum(
        counts,
        1.0
    )

    weights = (
        counts.sum()
        /
        (
            num_classes
            * counts
        )
    )

    return torch.tensor(
        weights,
        dtype=torch.float32
    )


# ======================================================================
# ACCURACY
# ======================================================================

def accuracy_from_logits(
    logits,
    labels
):

    predictions = (
        logits.argmax(
            dim=1
        )
    )

    correct = (
        predictions == labels
    ).sum().item()

    total = labels.numel()

    return (
        correct,
        total
    )


# ======================================================================
# FEATURE VERIFICATION
# ======================================================================

def verify_features(
    dataset,
    point_model,
    visual_model,
    semantic_model
):

    print()

    print(
        "=" * 70
    )

    print(
        "CHECKING FEATURE DIMENSIONS"
    )

    print(
        "=" * 70
    )

    sample = dataset[0]

    # --------------------------------------------------------------
    # Point.
    # --------------------------------------------------------------

    points = (
        sample["points"]
        .unsqueeze(0)
        .to(DEVICE)
    )

    # --------------------------------------------------------------
    # Images.
    # --------------------------------------------------------------

    images = (
        sample["images"]
        .unsqueeze(0)
        .to(DEVICE)
    )

    # --------------------------------------------------------------
    # Semantic.
    # --------------------------------------------------------------

    token_ids = (
        sample["token_ids"]
        .unsqueeze(0)
        .to(DEVICE)
    )

    attention_mask = (
        sample["attention_mask"]
        .unsqueeze(0)
        .to(DEVICE)
    )

    # --------------------------------------------------------------
    # Verify raw shapes first.
    # --------------------------------------------------------------

    print(
        f"Point input: "
        f"{tuple(points.shape)}"
    )

    print(
        f"Image input: "
        f"{tuple(images.shape)}"
    )

    print(
        f"Token input: "
        f"{tuple(token_ids.shape)}"
    )

    print(
        f"Mask input: "
        f"{tuple(attention_mask.shape)}"
    )

    if token_ids is None:

        raise RuntimeError(
            "token_ids is None."
        )

    if attention_mask is None:

        raise RuntimeError(
            "attention_mask is None."
        )

    # --------------------------------------------------------------
    # Feature extraction.
    # --------------------------------------------------------------

    with torch.no_grad():

        point_features = (
            point_model(
                points
            )
        )

        visual_features = (
            visual_model(
                images
            )
        )

        semantic_features = (
            semantic_model(
                token_ids,
                attention_mask
            )
        )

    print()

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

    # --------------------------------------------------------------
    # Expected dimensions.
    # --------------------------------------------------------------

    if point_features.shape[1] != 256:

        raise RuntimeError(
            "PointNet must produce "
            "256-D features."
        )

    if visual_features.shape[1] != 1024:

        raise RuntimeError(
            "Multi-view model must produce "
            "1024-D features."
        )

    if semantic_features.shape[1] != 256:

        raise RuntimeError(
            "Semantic model must produce "
            "256-D features."
        )

    print()

    print(
        "✓ ALL FEATURE DIMENSIONS VERIFIED"
    )


# ======================================================================
# TRAIN ONE EPOCH
# ======================================================================

def train_one_epoch(
    loader,
    point_model,
    visual_model,
    semantic_model,
    fusion_model,
    optimizer,
    criterion
):

    fusion_model.train()

    total_loss = 0.0

    total_correct = 0

    total_samples = 0

    gate_sum = torch.zeros(
        3,
        dtype=torch.float64
    )

    for batch_index, batch in enumerate(
        loader,
        start=1
    ):

        points = batch[
            "points"
        ].to(
            DEVICE
        )

        images = batch[
            "images"
        ].to(
            DEVICE
        )

        token_ids = batch[
            "token_ids"
        ].to(
            DEVICE
        )

        attention_mask = batch[
            "attention_mask"
        ].to(
            DEVICE
        )

        labels = batch[
            "labels"
        ].to(
            DEVICE
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        # ----------------------------------------------------------
        # Frozen feature extraction.
        # ----------------------------------------------------------

        with torch.no_grad():

            point_features = (
                point_model(
                    points
                )
            )

            visual_features = (
                visual_model(
                    images
                )
            )

            semantic_features = (
                semantic_model(
                    token_ids,
                    attention_mask
                )
            )

        # ----------------------------------------------------------
        # Train fusion only.
        # ----------------------------------------------------------

        logits, gates = fusion_model(
            point_features,
            visual_features,
            semantic_features
        )

        loss = criterion(
            logits,
            labels
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            fusion_model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        # ----------------------------------------------------------
        # Statistics.
        # ----------------------------------------------------------

        total_loss += (
            loss.item()
            * labels.size(0)
        )

        correct, count = (
            accuracy_from_logits(
                logits,
                labels
            )
        )

        total_correct += correct

        total_samples += count

        gate_sum += (
            gates.detach()
            .mean(dim=0)
            .cpu()
            .double()
        )

        if (
            batch_index % 50 == 0
            or
            batch_index == len(loader)
        ):

            print(
                f"  Train batch "
                f"{batch_index}/{len(loader)}",
                end="\r"
            )

    print()

    return (

        total_loss
        / max(total_samples, 1),

        total_correct
        / max(total_samples, 1),

        gate_sum
        / max(len(loader), 1)

    )


# ======================================================================
# VALIDATION
# ======================================================================

@torch.no_grad()
def validate(
    loader,
    point_model,
    visual_model,
    semantic_model,
    fusion_model,
    criterion
):

    fusion_model.eval()

    total_loss = 0.0

    total_correct = 0

    total_samples = 0

    gate_sum = torch.zeros(
        3,
        dtype=torch.float64
    )

    for batch in loader:

        points = batch[
            "points"
        ].to(
            DEVICE
        )

        images = batch[
            "images"
        ].to(
            DEVICE
        )

        token_ids = batch[
            "token_ids"
        ].to(
            DEVICE
        )

        attention_mask = batch[
            "attention_mask"
        ].to(
            DEVICE
        )

        labels = batch[
            "labels"
        ].to(
            DEVICE
        )

        point_features = (
            point_model(
                points
            )
        )

        visual_features = (
            visual_model(
                images
            )
        )

        semantic_features = (
            semantic_model(
                token_ids,
                attention_mask
            )
        )

        logits, gates = fusion_model(
            point_features,
            visual_features,
            semantic_features
        )

        loss = criterion(
            logits,
            labels
        )

        total_loss += (
            loss.item()
            * labels.size(0)
        )

        correct, count = (
            accuracy_from_logits(
                logits,
                labels
            )
        )

        total_correct += correct

        total_samples += count

        gate_sum += (
            gates.mean(dim=0)
            .cpu()
            .double()
        )

    return (

        total_loss
        / max(total_samples, 1),

        total_correct
        / max(total_samples, 1),

        gate_sum
        / max(len(loader), 1)

    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    seed_everything(
        SEED
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        "=" * 70
    )

    print(
        "NIRMAN TRI-MODAL FUSION TRAINING"
    )

    print(
        "=" * 70
    )

    print(
        f"Device: {DEVICE}"
    )

    print(
        f"Project root: {PROJECT_ROOT}"
    )

    # ==================================================================
    # REQUIRED FILES
    # ==================================================================

    print()

    print(
        "Checking required files..."
    )

    required_files = [

        TRAIN_CSV,

        VAL_CSV,

        LABEL_FILE,

        POINTNET_CHECKPOINT,

        MULTIVIEW_CHECKPOINT,

        SEMANTIC_CHECKPOINT

    ]

    for path in required_files:

        require_file(
            path
        )

        print(
            f"  ✓ {path}"
        )

    # ==================================================================
    # LABELS
    # ==================================================================

    label_to_id, classes = (
        load_labels()
    )

    # ==================================================================
    # LOAD SEMANTIC CHECKPOINT FIRST
    # ==================================================================

    print()

    print(
        "Reading semantic checkpoint "
        "vocabulary..."
    )

    semantic_checkpoint, _ = (
        load_checkpoint(
            SEMANTIC_CHECKPOINT
        )
    )

    semantic_vocab = (
        semantic_checkpoint.get(
            "vocab"
        )
    )

    if semantic_vocab is None:

        raise RuntimeError(
            "semantic_best.pt does not contain "
            "a vocabulary."
        )

    print(
        f"✓ Semantic vocabulary loaded: "
        f"{len(semantic_vocab)} tokens"
    )

    # ==================================================================
    # DATASETS
    # ==================================================================

    print()

    print(
        "Loading training datasets..."
    )

    train_dataset = TriModalDataset(

        csv_file=TRAIN_CSV,

        label_to_id=label_to_id,

        semantic_vocab=semantic_vocab,

        training=True

    )

    print()

    print(
        "Loading validation datasets..."
    )

    val_dataset = TriModalDataset(

        csv_file=VAL_CSV,

        label_to_id=label_to_id,

        semantic_vocab=semantic_vocab,

        training=False

    )

    print()

    print(
        f"Training samples: "
        f"{len(train_dataset)}"
    )

    print(
        f"Validation samples: "
        f"{len(val_dataset)}"
    )

    # ==================================================================
    # DATA LOADERS
    # ==================================================================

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

    # ==================================================================
    # POINTNET
    # ==================================================================

    point_model = (
        PointNetFeatureExtractor(
            POINTNET_CHECKPOINT
        )
    )

    # ==================================================================
    # MULTI-VIEW
    # ==================================================================

    visual_model = (
        MultiViewFeatureExtractor(
            MULTIVIEW_CHECKPOINT
        )
    )

    # ==================================================================
    # SEMANTIC
    # ==================================================================

    semantic_model = (
        SemanticFeatureExtractor(
            SEMANTIC_CHECKPOINT
        )
    )

    # ==================================================================
    # VERIFY FEATURE PIPELINE
    # ==================================================================

    verify_features(

        train_dataset,

        point_model,

        visual_model,

        semantic_model

    )

    # ==================================================================
    # FUSION MODEL
    # ==================================================================

    print()

    print(
        "Creating gated tri-modal "
        "fusion model..."
    )

    fusion_model = (
        GatedTriModalFusion(

            point_dim=256,

            visual_dim=1024,

            semantic_dim=256,

            num_classes=NUM_CLASSES

        )
        .to(DEVICE)
    )

    trainable_parameters = sum(

        parameter.numel()

        for parameter
        in fusion_model.parameters()

        if parameter.requires_grad

    )

    print(
        f"Trainable fusion parameters: "
        f"{trainable_parameters:,}"
    )

    # ==================================================================
    # CLASS WEIGHTS
    # ==================================================================

    class_weights = (
        calculate_class_weights(
            train_dataset,
            NUM_CLASSES
        )
        .to(DEVICE)
    )

    print()

    print(
        "Class weights:"
    )

    for index, weight in enumerate(
        class_weights.detach()
        .cpu()
        .tolist()
    ):

        print(
            f"  {index:2d} "
            f"{classes[index]:35s} "
            f"{weight:.4f}"
        )

    criterion = nn.CrossEntropyLoss(

        weight=class_weights,

        label_smoothing=0.05

    )

    print()

    print(
        "✓ Class-weighted loss enabled"
    )

    # ==================================================================
    # OPTIMIZER
    # ==================================================================

    optimizer = torch.optim.AdamW(

        fusion_model.parameters(),

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY

    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(

            optimizer,

            mode="min",

            factor=0.5,

            patience=2

        )
    )

    # ==================================================================
    # TRAINING
    # ==================================================================

    print()

    print(
        "=" * 70
    )

    print(
        "STARTING TRI-MODAL TRAINING"
    )

    print(
        "=" * 70
    )

    history = []

    best_val_loss = float(
        "inf"
    )

    best_val_accuracy = 0.0

    best_epoch = 0

    patience_counter = 0

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        print()

        print(
            f"Epoch {epoch:02d}/{EPOCHS}"
        )

        # --------------------------------------------------------------
        # Training.
        # --------------------------------------------------------------

        train_loss, train_acc, train_gates = (
            train_one_epoch(

                train_loader,

                point_model,

                visual_model,

                semantic_model,

                fusion_model,

                optimizer,

                criterion

            )
        )

        # --------------------------------------------------------------
        # Validation.
        # --------------------------------------------------------------

        val_loss, val_acc, val_gates = (
            validate(

                val_loader,

                point_model,

                visual_model,

                semantic_model,

                fusion_model,

                criterion

            )
        )

        # --------------------------------------------------------------
        # Scheduler.
        # --------------------------------------------------------------

        scheduler.step(
            val_loss
        )

        current_lr = (
            optimizer
            .param_groups[0]["lr"]
        )

        # --------------------------------------------------------------
        # Print.
        # --------------------------------------------------------------

        print()

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        print(
            "  Validation gates: "
            f"Point={val_gates[0]:.3f} "
            f"Visual={val_gates[1]:.3f} "
            f"Semantic={val_gates[2]:.3f}"
        )

        # --------------------------------------------------------------
        # History.
        # --------------------------------------------------------------

        history.append(

            {

                "epoch":
                    epoch,

                "train_loss":
                    float(train_loss),

                "train_accuracy":
                    float(train_acc),

                "validation_loss":
                    float(val_loss),

                "validation_accuracy":
                    float(val_acc),

                "learning_rate":
                    float(current_lr),

                "train_gate_point":
                    float(train_gates[0]),

                "train_gate_visual":
                    float(train_gates[1]),

                "train_gate_semantic":
                    float(train_gates[2]),

                "validation_gate_point":
                    float(val_gates[0]),

                "validation_gate_visual":
                    float(val_gates[1]),

                "validation_gate_semantic":
                    float(val_gates[2])

            }
        )

        # --------------------------------------------------------------
        # Best checkpoint.
        # --------------------------------------------------------------

        improved = (
            val_loss
            < best_val_loss
        )

        if improved:

            best_val_loss = (
                val_loss
            )

            best_val_accuracy = (
                val_acc
            )

            best_epoch = (
                epoch
            )

            patience_counter = 0

            torch.save(

                {

                    "model_state_dict":
                        fusion_model.state_dict(),

                    "classes":
                        classes,

                    "label_to_id":
                        label_to_id,

                    "num_classes":
                        NUM_CLASSES,

                    "point_feature_dim":
                        256,

                    "visual_feature_dim":
                        1024,

                    "semantic_feature_dim":
                        256,

                    "semantic_vocab":
                        semantic_vocab,

                    "max_text_length":
                        MAX_TEXT_LENGTH,

                    "fusion_type":
                        "gated",

                    "epoch":
                        epoch,

                    "val_loss":
                        float(val_loss),

                    "val_accuracy":
                        float(val_acc),

                    "optimizer_state_dict":
                        optimizer.state_dict()

                },

                TRIMODAL_BEST

            )

            print(
                "  ✓ Best tri-modal "
                "checkpoint saved"
            )

        else:

            patience_counter += 1

            print(
                f"  No improvement "
                f"({patience_counter}/"
                f"{PATIENCE})"
            )

        # --------------------------------------------------------------
        # Early stopping.
        # --------------------------------------------------------------

        if patience_counter >= PATIENCE:

            print()

            print(
                "Early stopping triggered."
            )

            break

    # ==================================================================
    # FINAL CHECKPOINT
    # ==================================================================

    final_epoch = (
        history[-1]["epoch"]
        if history
        else 0
    )

    torch.save(

        {

            "model_state_dict":
                fusion_model.state_dict(),

            "classes":
                classes,

            "label_to_id":
                label_to_id,

            "num_classes":
                NUM_CLASSES,

            "point_feature_dim":
                256,

            "visual_feature_dim":
                1024,

            "semantic_feature_dim":
                256,

            "semantic_vocab":
                semantic_vocab,

            "max_text_length":
                MAX_TEXT_LENGTH,

            "fusion_type":
                "gated",

            "epoch":
                final_epoch,

            "best_epoch":
                best_epoch,

            "best_val_loss":
                float(best_val_loss),

            "best_val_accuracy":
                float(best_val_accuracy)

        },

        TRIMODAL_FINAL

    )

    # ==================================================================
    # HISTORY
    # ==================================================================

    with open(

        TRIMODAL_HISTORY,

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            history,

            f,

            indent=2

        )

    # ==================================================================
    # FINAL SUMMARY
    # ==================================================================

    print()

    print(
        "=" * 70
    )

    print(
        "NIRMAN TRI-MODAL TRAINING COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        f"Best epoch: "
        f"{best_epoch}"
    )

    print(
        f"Best validation loss: "
        f"{best_val_loss}"
    )

    print(
        f"Best validation accuracy: "
        f"{best_val_accuracy}"
    )

    print()

    print(
        f"Best checkpoint:\n"
        f"{TRIMODAL_BEST}"
    )

    print()

    print(
        f"Final checkpoint:\n"
        f"{TRIMODAL_FINAL}"
    )

    print()

    print(
        f"Training history:\n"
        f"{TRIMODAL_HISTORY}"
    )

    print(
        "=" * 70
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    main()