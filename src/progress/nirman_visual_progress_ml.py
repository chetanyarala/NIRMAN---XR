"""
NIRMAN Visual Construction Progress ML Engine
Version: NIRMAN-ML-2.0

This version uses ONLY the images referenced by the existing SfM
reconstruction and caches embeddings so interrupted runs can resume.

It does NOT claim BIM installation from visual similarity.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROGRESS = PROJECT_ROOT / "data" / "processed" / "progress"

SFM_PATH = PROGRESS / "sfm_reconstruction.json"
OUTPUT_PATH = PROGRESS / "visual_progress_ml.json"
CACHE_PATH = PROGRESS / "visual_embeddings_cache.npz"

VERSION = "NIRMAN-ML-2.0"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG",
    ".tif", ".tiff", ".webp"
}

BATCH_SIZE = 8
HIGH_SIMILARITY = 0.90
MEDIUM_SIMILARITY = 0.75


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found:\n{path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)

    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))

    if na <= 1e-12 or nb <= 1e-12:
        return 0.0

    return float(np.dot(a, b) / (na * nb))


def sfm_image_names(data: Dict[str, Any]) -> List[str]:
    names = set()

    components = data.get("components", [])

    if isinstance(components, list):
        for component in components:
            if not isinstance(component, dict):
                continue

            cameras = component.get("cameras", {})

            if isinstance(cameras, dict):
                names.update(str(k) for k in cameras.keys())

            images = component.get("images")

            if isinstance(images, list):
                names.update(
                    str(x) for x in images
                    if isinstance(x, (str, int, float))
                )

    # Some future/alternate SfM outputs may contain an image list.
    for key in ("images", "image_names"):
        value = data.get(key)
        if isinstance(value, list):
            names.update(
                str(x) for x in value
                if isinstance(x, (str, int, float))
            )

    return sorted(names)


def build_image_index() -> Dict[str, List[Path]]:
    index: Dict[str, List[Path]] = {}

    # Search data/raw once. We don't use every image; we only index filenames
    # needed by the SfM reconstruction.
    raw = PROJECT_ROOT / "data" / "raw"

    if not raw.exists():
        return index

    for p in raw.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix not in IMAGE_EXTENSIONS:
            continue

        index.setdefault(p.name, []).append(p)

    return index


def resolve_sfm_images(names: Sequence[str]) -> Tuple[List[Path], List[str]]:
    index = build_image_index()

    found: List[Path] = []
    missing: List[str] = []

    for name in names:
        matches = index.get(Path(name).name, [])

        if matches:
            # Prefer the shortest path when duplicate filenames exist.
            matches = sorted(matches, key=lambda p: len(str(p)))
            found.append(matches[0])
        else:
            missing.append(name)

    # Remove duplicate physical paths while preserving order.
    unique: List[Path] = []
    seen = set()

    for p in found:
        key = str(p.resolve())
        if key in seen:
            continue
        seen.add(key)
        unique.append(p)

    return unique, missing


def load_model():
    try:
        import torch
        from torchvision.models import ResNet18_Weights, resnet18
    except Exception as exc:
        raise RuntimeError(
            "PyTorch and torchvision are required. "
            "Install compatible versions in the NIRMAN .venv."
        ) from exc

    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()

    preprocess = weights.transforms()

    # Apple Silicon acceleration when available.
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    model = model.to(device)

    return model, preprocess, torch, device


def load_cache() -> Dict[str, np.ndarray]:
    if not CACHE_PATH.exists():
        return {}

    try:
        data = np.load(
            CACHE_PATH,
            allow_pickle=False,
        )

        paths = data["paths"].tolist()
        embeddings = data["embeddings"]

        result = {}

        for path, embedding in zip(paths, embeddings):
            result[str(path)] = np.asarray(
                embedding,
                dtype=np.float32,
            )

        return result

    except Exception:
        # A corrupted cache should never prevent a fresh extraction.
        return {}


def save_cache(cache: Dict[str, np.ndarray]) -> None:
    if not cache:
        return

    paths = sorted(cache.keys())

    embeddings = np.stack(
        [cache[p] for p in paths],
        axis=0,
    ).astype(np.float32)

    CACHE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        CACHE_PATH,
        paths=np.asarray(paths),
        embeddings=embeddings,
    )


def extract_embeddings(
    image_paths: Sequence[Path],
) -> Tuple[List[Path], List[np.ndarray], Dict[str, Any]]:
    model, preprocess, torch, device = load_model()

    try:
        from PIL import Image
    except Exception as exc:
        raise RuntimeError(
            "Pillow is required for image loading."
        ) from exc

    cache = load_cache()

    valid_paths: List[Path] = []
    embeddings: List[np.ndarray] = []

    failed: List[Dict[str, str]] = []
    pending: List[Path] = []

    for path in image_paths:
        key = str(path.resolve())

        if key in cache:
            vector = cache[key]

            if vector.ndim == 1 and np.all(np.isfinite(vector)):
                valid_paths.append(path)
                embeddings.append(vector)
                continue

        pending.append(path)

    print("  Cached embeddings:", len(valid_paths))
    print("  New images to process:", len(pending))
    print("  Device:", device)

    for start in range(0, len(pending), BATCH_SIZE):
        batch_paths = pending[start:start + BATCH_SIZE]

        tensors = []
        usable_paths = []

        for path in batch_paths:
            try:
                with Image.open(path) as image:
                    image = image.convert("RGB")
                    tensor = preprocess(image)

                tensors.append(tensor)
                usable_paths.append(path)

            except Exception as exc:
                failed.append(
                    {
                        "image": str(path),
                        "error": str(exc),
                    }
                )

        if tensors:
            try:
                batch = torch.stack(tensors).to(device)

                with torch.inference_mode():
                    output = model(batch)

                output = output.detach().cpu().numpy()

                for path, vector in zip(
                    usable_paths,
                    output,
                ):
                    vector = np.asarray(
                        vector,
                        dtype=np.float32,
                    ).reshape(-1)

                    norm = float(np.linalg.norm(vector))

                    if (
                        norm <= 1e-12
                        or not np.all(np.isfinite(vector))
                    ):
                        failed.append(
                            {
                                "image": str(path),
                                "error": "invalid_embedding",
                            }
                        )
                        continue

                    vector /= norm

                    key = str(path.resolve())
                    cache[key] = vector

                    valid_paths.append(path)
                    embeddings.append(vector)

            except Exception as exc:
                # MPS can occasionally fail for an individual batch.
                # Fall back to CPU for the remainder rather than losing all
                # progress already cached.
                if str(device) == "mps":
                    print(
                        "\n⚠ MPS batch failed; switching to CPU:",
                        exc,
                    )

                    device = torch.device("cpu")
                    model = model.to(device)

                    batch = torch.stack(tensors).to(device)

                    with torch.inference_mode():
                        output = model(batch)

                    output = output.detach().cpu().numpy()

                    for path, vector in zip(
                        usable_paths,
                        output,
                    ):
                        vector = np.asarray(
                            vector,
                            dtype=np.float32,
                        ).reshape(-1)

                        norm = float(np.linalg.norm(vector))

                        if (
                            norm <= 1e-12
                            or not np.all(np.isfinite(vector))
                        ):
                            continue

                        vector /= norm

                        key = str(path.resolve())
                        cache[key] = vector

                        valid_paths.append(path)
                        embeddings.append(vector)
                else:
                    for path in usable_paths:
                        failed.append(
                            {
                                "image": str(path),
                                "error": str(exc),
                            }
                        )

        processed = min(
            start + len(batch_paths),
            len(pending),
        )

        print(
            f"  Progress: {processed}/{len(pending)} "
            f"new images"
        )

        # Save every batch. If interrupted, the next run resumes.
        save_cache(cache)

    save_cache(cache)

    return (
        valid_paths,
        embeddings,
        {
            "embedding_model": "torchvision_resnet18",
            "embedding_dimension": (
                int(embeddings[0].shape[0])
                if embeddings else None
            ),
            "device": str(device),
            "cached_total": len(cache),
            "images_embedded": len(embeddings),
            "images_failed": len(failed),
            "failed_images": failed[:100],
        },
    )


def similarity_summary(
    embeddings: Sequence[np.ndarray],
) -> Dict[str, Any]:
    n = len(embeddings)

    # Avoid O(N^2) memory/time explosion.
    # For large datasets, sample at most 20,000 pairs.
    if n < 2:
        return {
            "pair_count_evaluated": 0,
            "mean_similarity": None,
            "median_similarity": None,
            "high_similarity_pairs": 0,
            "medium_similarity_pairs": 0,
        }

    rng = np.random.default_rng(42)

    max_pairs = min(
        20000,
        n * (n - 1) // 2,
    )

    pairs = set()

    while len(pairs) < max_pairs:
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n))

        if i == j:
            continue

        if i > j:
            i, j = j, i

        pairs.add((i, j))

    values = np.asarray(
        [
            cosine_similarity(
                embeddings[i],
                embeddings[j],
            )
            for i, j in pairs
        ],
        dtype=np.float32,
    )

    return {
        "pair_count_evaluated": int(len(values)),
        "mean_similarity": float(np.mean(values)),
        "median_similarity": float(np.median(values)),
        "high_similarity_pairs": int(
            np.sum(values >= HIGH_SIMILARITY)
        ),
        "medium_similarity_pairs": int(
            np.sum(values >= MEDIUM_SIMILARITY)
        ),
        "minimum_similarity": float(np.min(values)),
        "maximum_similarity": float(np.max(values)),
        "sampling": "random_fixed_seed",
    }


def nearest_visual_neighbours(
    paths: Sequence[Path],
    embeddings: Sequence[np.ndarray],
    k: int = 5,
) -> List[Dict[str, Any]]:
    if not embeddings:
        return []

    matrix = np.stack(
        embeddings,
        axis=0,
    ).astype(np.float32)

    # All vectors are normalized.
    scores = matrix @ matrix.T

    records = []

    for i, path in enumerate(paths):
        row = scores[i].copy()
        row[i] = -np.inf

        count = min(k, max(0, len(paths) - 1))

        if count == 0:
            top_indices = []
        else:
            top_indices = np.argpartition(
                row,
                -count,
            )[-count:]

            top_indices = top_indices[
                np.argsort(row[top_indices])[::-1]
            ]

        neighbours = []

        for j in top_indices:
            score = float(row[j])

            neighbours.append(
                {
                    "image": str(paths[j]),
                    "cosine_similarity": score,
                }
            )

        records.append(
            {
                "image": str(path),
                "nearest_visual_neighbours": neighbours,
            }
        )

    return records


def classify_similarity(score: float) -> str:
    if score >= HIGH_SIMILARITY:
        return "HIGH_VISUAL_SIMILARITY"

    if score >= MEDIUM_SIMILARITY:
        return "MEDIUM_VISUAL_SIMILARITY"

    return "LOW_VISUAL_SIMILARITY"


def run_tests() -> None:
    print("Running visual ML tests...")

    a = np.array(
        [1.0, 0.0, 0.0],
        dtype=np.float32,
    )

    b = np.array(
        [1.0, 0.0, 0.0],
        dtype=np.float32,
    )

    c = np.array(
        [0.0, 1.0, 0.0],
        dtype=np.float32,
    )

    assert abs(
        cosine_similarity(a, b) - 1.0
    ) < 1e-8

    assert abs(
        cosine_similarity(a, c)
    ) < 1e-8

    assert (
        classify_similarity(0.95)
        == "HIGH_VISUAL_SIMILARITY"
    )

    assert (
        classify_similarity(0.80)
        == "MEDIUM_VISUAL_SIMILARITY"
    )

    assert (
        classify_similarity(0.50)
        == "LOW_VISUAL_SIMILARITY"
    )

    print("✓ Visual ML tests passed")


def run() -> Dict[str, Any]:
    print("=" * 70)
    print("NIRMAN VISUAL CONSTRUCTION PROGRESS ML ENGINE")
    print("=" * 70)

    run_tests()

    print("\nLoading SfM reconstruction...")
    sfm = load_json(SFM_PATH)

    names = sfm_image_names(sfm)

    print("✓ SfM image references:", len(names))

    if not names:
        raise RuntimeError(
            "No image names could be recovered from "
            "sfm_reconstruction.json."
        )

    print("\nResolving SfM images inside data/raw...")
    image_paths, missing = resolve_sfm_images(names)

    print("✓ SfM images found:", len(image_paths))
    print("  Missing:", len(missing))

    if not image_paths:
        raise RuntimeError(
            "None of the SfM-referenced images could be "
            "resolved under data/raw."
        )

    print("\nExtracting visual embeddings...")
    valid_paths, embeddings, model_meta = extract_embeddings(
        image_paths
    )

    print("\n✓ Embeddings ready:", len(embeddings))

    summary = similarity_summary(
        embeddings
    )

    print("\nComputing visual neighbours...")
    neighbours = nearest_visual_neighbours(
        valid_paths,
        embeddings,
        k=5,
    )

    result = {
        "nirman_version": VERSION,
        "generated_at": now_iso(),
        "status": "EMBEDDINGS_READY",
        "purpose": (
            "Generate cached visual embeddings from the exact "
            "image set referenced by NIRMAN SfM."
        ),
        "inputs": {
            "sfm_reconstruction": str(SFM_PATH),
            "sfm_referenced_images": len(names),
            "resolved_images": len(image_paths),
            "missing_images": len(missing),
        },
        "missing_images": missing[:500],
        "model": model_meta,
        "similarity_summary": summary,
        "visual_neighbours": neighbours,
        "cache": {
            "path": str(CACHE_PATH),
            "resumable": True,
        },
        "spatial_status": {
            "visual_features": True,
            "relative_sfm_geometry": True,
            "bim_registered": False,
            "absolute_scale": False,
            "gps_coordinates": False,
            "true_bim_installation_matches": 0,
        },
        "important_interpretation": [
            "Only SfM-referenced site images are processed.",
            "Embeddings represent visual appearance, not installation state.",
            "Visual similarity does not establish BIM identity.",
            "BIM/SfM registration is required before spatial object decisions.",
            "A supervised detector still requires labelled construction data.",
        ],
        "next_stage": {
            "name": "BIM_SFM_COORDINATE_REGISTRATION",
            "parallel_ml_stage": "CONSTRUCTION_OBJECT_DETECTION",
            "required_inputs": [
                "visual embeddings",
                "registered SfM reconstruction",
                "IFC/BIM geometry",
                "temporal image ordering",
                "construction object labels when available",
            ],
        },
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 70)
    print("NIRMAN VISUAL ML")
    print("=" * 70)

    print("VERSION")
    print(" ", VERSION)

    print("\nDATASET")
    print("  SfM-referenced images:", len(names))
    print("  Images found:", len(image_paths))
    print("  Images embedded:", len(embeddings))
    print("  Missing:", len(missing))

    print("\nMODEL")
    print("  Backbone: ResNet18")
    print("  Embedding dimension:", model_meta["embedding_dimension"])
    print("  Device:", model_meta["device"])
    print("  Cache:", CACHE_PATH)

    print("\nSPATIAL STATUS")
    print("  Visual features: AVAILABLE")
    print("  Relative SfM geometry: AVAILABLE")
    print("  BIM registration: NOT YET AVAILABLE")
    print("  True BIM installation matches: 0")

    print("\nOUTPUT")
    print(" ", OUTPUT_PATH)
    print("=" * 70)

    return result


if __name__ == "__main__":
    run()
