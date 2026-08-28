"""
NIRMAN SITE EVIDENCE EXTRACTOR
================================

Purpose
-------
Extract construction evidence from UAV/site images using the
existing NIRMAN tri-modal classification pipeline.

IMPORTANT
---------
This module does NOT claim exact BIM-object correspondence.

It produces image-level evidence:

    UAV image
        ↓
    visual representation
        ↓
    candidate IFC classes
        ↓
    confidence / evidence score
        ↓
    site_evidence.json

This evidence is later consumed by the progress engine.

The existing NIRMAN classifiers are trained for IFC semantic
classification. Therefore this module deliberately separates:

    classification confidence
from
    construction completion evidence.

That prevents us from incorrectly claiming that a classifier
prediction itself proves an object is physically completed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "construction"
    / "ConRebSeg-main"
    / "image_with_captions"
    / "UAVdata"
)

LABEL_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
    / "labels.json"
)

SEMANTIC_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "semantic_best.pt"
)

MULTIVIEW_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "multiview_resnet_best.pt"
)

POINTNET_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "pointnet_best.pt"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "site_evidence.json"
)


# ============================================================
# ACTIVE NIRMAN CLASSES
# ============================================================

ACTIVE_CLASSES = [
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


# ============================================================
# DEVICE
# ============================================================

def get_device() -> torch.device:

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


DEVICE = get_device()


# ============================================================
# UTILITY
# ============================================================

def load_json(path: Path) -> Any:

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )


# ============================================================
# LABEL LOADING
# ============================================================

def load_labels() -> list[str]:

    if not LABEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing labels file:\n{LABEL_PATH}"
        )

    data = load_json(LABEL_PATH)

    # --------------------------------------------------------
    # labels.json may use different representations.
    # --------------------------------------------------------

    if isinstance(data, list):

        labels = data

    elif isinstance(data, dict):

        if "id_to_label" in data:

            raw = data["id_to_label"]

            if isinstance(raw, dict):

                labels = [
                    raw[str(i)]
                    if str(i) in raw
                    else raw[i]
                    for i in range(len(raw))
                ]

            else:

                labels = list(raw)

        elif "classes" in data:

            labels = list(data["classes"])

        elif "labels" in data:

            labels = list(data["labels"])

        else:

            # Handle:
            #
            # {
            #   "IfcValve": 14,
            #   ...
            # }

            if all(
                isinstance(v, int)
                for v in data.values()
            ):

                labels = [
                    key
                    for key, _ in sorted(
                        data.items(),
                        key=lambda item: item[1],
                    )
                ]

            else:

                raise RuntimeError(
                    "Could not determine label format."
                )

    else:

        raise RuntimeError(
            "Unsupported labels.json format."
        )

    # --------------------------------------------------------
    # Keep only the classes used by NIRMAN.
    # --------------------------------------------------------

    labels = [
        label
        for label in labels
        if label in ACTIVE_CLASSES
    ]

    if not labels:

        raise RuntimeError(
            "No active NIRMAN classes found in labels.json."
        )

    return labels


# ============================================================
# IMAGE TRANSFORM
# ============================================================

IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(
            (224, 224)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[
                0.485,
                0.456,
                0.406,
            ],
            std=[
                0.229,
                0.224,
                0.225,
            ],
        ),
    ]
)


# ============================================================
# MODEL IMPORT
# ============================================================

def import_multiview_model():

    """
    Import the actual NIRMAN multi-view model.

    The repository currently defines:

        NIRMANMultiViewResNet

    rather than MultiViewResNet.
    """

    src_root = str(PROJECT_ROOT)

    if src_root not in sys.path:
        sys.path.insert(
            0,
            src_root,
        )

    from src.ml.multiview_model import (
        NIRMANMultiViewResNet,
    )

    return NIRMANMultiViewResNet


# ============================================================
# CHECKPOINT STATE EXTRACTION
# ============================================================

def get_state_dict(checkpoint: Any):

    if not isinstance(
        checkpoint,
        dict,
    ):
        raise RuntimeError(
            "Invalid checkpoint format."
        )

    for key in [
        "model_state_dict",
        "state_dict",
        "model",
    ]:

        if key in checkpoint:

            state = checkpoint[key]

            if isinstance(
                state,
                dict,
            ):
                return state

    # Some checkpoints are themselves state dicts.

    tensor_values = [
        value
        for value in checkpoint.values()
        if torch.is_tensor(value)
    ]

    if tensor_values:

        return checkpoint

    raise RuntimeError(
        "Could not find model state_dict."
    )


# ============================================================
# COMPATIBLE CHECKPOINT LOADING
# ============================================================

def load_compatible_weights(
    model: torch.nn.Module,
    checkpoint_path: Path,
) -> dict:

    print()
    print(
        f"Loading checkpoint:\n"
        f"{checkpoint_path}"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    state = get_state_dict(
        checkpoint
    )

    model_state = model.state_dict()

    compatible = {}

    for key, value in state.items():

        clean_key = key

        if clean_key.startswith(
            "module."
        ):

            clean_key = clean_key[
                len("module.") :
            ]

        if clean_key.startswith(
            "model."
        ):

            clean_key = clean_key[
                len("model.") :
            ]

        if (
            clean_key in model_state
            and model_state[
                clean_key
            ].shape == value.shape
        ):

            compatible[
                clean_key
            ] = value

    if not compatible:

        raise RuntimeError(
            f"No compatible parameters found "
            f"for {checkpoint_path.name}."
        )

    missing, unexpected = (
        model.load_state_dict(
            compatible,
            strict=False,
        )
    )

    print(
        f"✓ Loaded {len(compatible)} "
        f"compatible tensors"
    )

    return {
        "checkpoint": checkpoint,
        "compatible_tensors": len(
            compatible
        ),
        "missing_tensors": len(
            missing
        ),
        "unexpected_tensors": len(
            unexpected
        ),
    }


# ============================================================
# MULTI-VIEW MODEL CREATION
# ============================================================

def create_multiview_model(
    num_classes: int,
):

    ModelClass = import_multiview_model()

    # --------------------------------------------------------
    # Try the repository's constructor without assuming
    # undocumented arguments.
    # --------------------------------------------------------

    constructor_attempts = [
        {
            "num_classes": num_classes,
        },
        {
            "num_classes": len(ACTIVE_CLASSES),
        },
    ]

    last_error = None

    for kwargs in constructor_attempts:

        try:

            model = ModelClass(
                **kwargs
            )

            break

        except TypeError as exc:

            last_error = exc

    else:

        raise RuntimeError(
            "Could not construct "
            "NIRMANMultiViewResNet.\n"
            f"Last error: {last_error}"
        )

    load_compatible_weights(
        model,
        MULTIVIEW_CHECKPOINT,
    )

    model.to(DEVICE)

    model.eval()

    for parameter in model.parameters():

        parameter.requires_grad = False

    return model


# ============================================================
# IMAGE → MODEL INPUT
# ============================================================

def prepare_image(
    image_path: Path,
) -> torch.Tensor:

    image = Image.open(
        image_path
    ).convert("RGB")

    tensor = IMAGE_TRANSFORM(
        image
    )

    return tensor


# ============================================================
# CLASSIFICATION OUTPUT NORMALIZATION
# ============================================================

def extract_logits(
    output: Any,
) -> torch.Tensor:

    if torch.is_tensor(output):

        return output

    if isinstance(
        output,
        dict,
    ):

        for key in [
            "logits",
            "output",
            "classification",
            "class_logits",
        ]:

            if key in output:

                value = output[key]

                if torch.is_tensor(value):

                    return value

    if isinstance(
        output,
        (tuple, list),
    ):

        for value in output:

            if torch.is_tensor(value):

                # Prefer 2-D classification output.

                if value.ndim >= 2:
                    return value

    raise RuntimeError(
        "Could not extract classification "
        "logits from model output."
    )


# ============================================================
# IMAGE-LEVEL EVIDENCE
# ============================================================

@torch.no_grad()
def predict_image(
    model: torch.nn.Module,
    image_path: Path,
    labels: list[str],
    top_k: int = 5,
) -> dict:

    image_tensor = prepare_image(
        image_path
    )

    # --------------------------------------------------------
    # Multi-view models generally expect:
    #
    # [B, V, C, H, W]
    #
    # We currently have one UAV view.
    #
    # Repeat the image over 12 views as a compatibility
    # fallback. This is NOT claimed to be true multi-view
    # inference.
    # --------------------------------------------------------

    images = image_tensor.unsqueeze(
        0
    )

    images = images.unsqueeze(
        1
    )

    images = images.repeat(
        1,
        12,
        1,
        1,
        1,
    )

    images = images.to(
        DEVICE
    )

    try:

        output = model(
            images
        )

    except Exception:

        # Some model implementations may expect a flattened
        # or alternative representation.

        try:

            output = model(
                images
            )

        except Exception as exc:

            raise RuntimeError(
                "Multi-view model could not "
                "process the UAV image.\n"
                f"Image: {image_path}\n"
                f"Error: {exc}"
            ) from exc

    logits = extract_logits(
        output
    )

    # --------------------------------------------------------
    # Remove unexpected dimensions.
    # --------------------------------------------------------

    while logits.ndim > 2:

        logits = logits.mean(
            dim=1
        )

    probabilities = F.softmax(
        logits,
        dim=-1,
    )

    probs = probabilities[
        0
    ]

    k = min(
        top_k,
        probs.numel(),
    )

    values, indices = torch.topk(
        probs,
        k=k,
    )

    predictions = []

    for value, index in zip(
        values.detach().cpu().tolist(),
        indices.detach().cpu().tolist(),
    ):

        if index >= len(labels):
            continue

        predictions.append(
            {
                "ifc_class": labels[index],
                "confidence": round(
                    float(value),
                    6,
                ),
            }
        )

    # --------------------------------------------------------
    # Evidence score
    #
    # For now this is deliberately conservative.
    #
    # Classification confidence is NOT identical to
    # construction completion.
    # --------------------------------------------------------

    evidence_score = 0.0

    if predictions:

        top_confidence = predictions[
            0
        ]["confidence"]

        evidence_score = round(
            top_confidence,
            6,
        )

    return {
        "image": image_path.name,
        "image_path": str(
            image_path.relative_to(
                PROJECT_ROOT
            )
        ),
        "predictions": predictions,
        "top_class": (
            predictions[0]["ifc_class"]
            if predictions
            else None
        ),
        "classification_confidence": (
            predictions[0]["confidence"]
            if predictions
            else 0.0
        ),
        "evidence_score": evidence_score,
    }


# ============================================================
# IMAGE DISCOVERY
# ============================================================

def discover_images(
    limit: int | None = None,
) -> list[Path]:

    if not IMAGE_ROOT.exists():

        raise FileNotFoundError(
            f"UAV image directory does not exist:\n"
            f"{IMAGE_ROOT}"
        )

    extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".JPG",
        ".JPEG",
        ".PNG",
    }

    images = sorted(
        path
        for path in IMAGE_ROOT.iterdir()
        if path.is_file()
        and path.suffix in extensions
    )

    if limit is not None:

        images = images[:limit]

    return images


# ============================================================
# AGGREGATION
# ============================================================

def aggregate_evidence(
    records: list[dict],
) -> dict:

    class_scores: dict[str, list[float]] = {}

    for record in records:

        for prediction in record[
            "predictions"
        ]:

            label = prediction[
                "ifc_class"
            ]

            score = float(
                prediction[
                    "confidence"
                ]
            )

            class_scores.setdefault(
                label,
                [],
            ).append(score)

    summary = {}

    for label, scores in class_scores.items():

        # Use max evidence rather than sum so that a larger
        # number of images doesn't automatically inflate
        # progress.

        summary[label] = {
            "images_with_evidence": len(
                scores
            ),
            "max_confidence": round(
                max(scores),
                6,
            ),
            "mean_confidence": round(
                sum(scores)
                / len(scores),
                6,
            ),
        }

    return summary


# ============================================================
# MAIN EXTRACTION
# ============================================================

def main():

    print("=" * 70)
    print(
        "NIRMAN SITE EVIDENCE EXTRACTION"
    )
    print("=" * 70)

    print(
        f"Device: {DEVICE}"
    )

    print(
        f"Project root: {PROJECT_ROOT}"
    )

    print()

    # --------------------------------------------------------
    # Validate files
    # --------------------------------------------------------

    required_files = [
        LABEL_PATH,
        MULTIVIEW_CHECKPOINT,
    ]

    print(
        "Checking required files..."
    )

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Missing required file:\n{path}"
            )

        print(
            f"  ✓ {path}"
        )

    print()

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    labels = load_labels()

    print(
        f"Active classes: {len(labels)}"
    )

    for index, label in enumerate(labels):

        print(
            f"  {index:2d} {label}"
        )

    # --------------------------------------------------------
    # Images
    # --------------------------------------------------------

    images = discover_images(
        limit=None
    )

    print()
    print(
        f"UAV images discovered: {len(images)}"
    )

    if not images:

        raise RuntimeError(
            "No UAV images found."
        )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print()
    print(
        "Creating Multi-view ResNet..."
    )

    model = create_multiview_model(
        num_classes=len(labels)
    )

    print(
        "✓ Multi-view model ready"
    )

    # --------------------------------------------------------
    # Process images
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "PROCESSING UAV SITE EVIDENCE"
    )
    print("=" * 70)

    records = []

    for index, image_path in enumerate(
        images,
        start=1,
    ):

        try:

            record = predict_image(
                model,
                image_path,
                labels,
                top_k=5,
            )

            records.append(
                record
            )

            print(
                f"[{index:4d}/{len(images)}] "
                f"{image_path.name:20s} "
                f"→ "
                f"{record['top_class']} "
                f"({record['classification_confidence']:.3f})"
            )

        except Exception as exc:

            print(
                f"[{index:4d}/{len(images)}] "
                f"{image_path.name:20s} "
                f"ERROR: {exc}"
            )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    class_summary = aggregate_evidence(
        records
    )

    output = {
        "nirman_version": "1.0",
        "purpose": (
            "Image-level construction site evidence "
            "for BIM progress estimation."
        ),
        "project_root": str(
            PROJECT_ROOT
        ),
        "device": str(
            DEVICE
        ),
        "image_root": str(
            IMAGE_ROOT
        ),
        "model": {
            "type": (
                "NIRMANMultiViewResNet"
            ),
            "checkpoint": str(
                MULTIVIEW_CHECKPOINT
            ),
            "note": (
                "Single UAV images are repeated "
                "across the 12-view input as a "
                "compatibility fallback. This "
                "does not constitute true "
                "multi-view inference."
            ),
        },
        "classes": labels,
        "image_count": len(images),
        "processed_images": len(records),
        "failed_images": (
            len(images)
            - len(records)
        ),
        "images": records,
        "class_evidence": class_summary,
    }

    save_json(
        OUTPUT_PATH,
        output,
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "NIRMAN SITE EVIDENCE EXTRACTION COMPLETE"
    )
    print("=" * 70)

    print(
        f"Images discovered:  {len(images)}"
    )

    print(
        f"Images processed:   {len(records)}"
    )

    print(
        f"Images failed:      "
        f"{len(images) - len(records)}"
    )

    print()
    print(
        "CLASS EVIDENCE"
    )

    for label, summary in sorted(
        class_summary.items()
    ):

        print(
            f"  {label:35s} "
            f"images={summary['images_with_evidence']:4d} "
            f"max={summary['max_confidence']:.3f} "
            f"mean={summary['mean_confidence']:.3f}"
        )

    print()
    print(
        f"OUTPUT:\n  {OUTPUT_PATH}"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()