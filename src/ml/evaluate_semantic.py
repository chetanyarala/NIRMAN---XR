import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from semantic_dataset import NIRMANSemanticDataset
from semantic_model import SemanticClassifier


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ML_DIR = PROJECT_ROOT / "data" / "processed" / "ml"
MODEL_DIR = PROJECT_ROOT / "models"

TEST_FILE = ML_DIR / "balanced_test.csv"
LABEL_FILE = ML_DIR / "labels.json"

CHECKPOINT = MODEL_DIR / "semantic_best.pt"
RESULT_FILE = MODEL_DIR / "semantic_test_results.json"

BATCH_SIZE = 16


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
# LABELS
# ============================================================

def load_labels():

    with open(
        LABEL_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    original = data["label_to_id"]

    active_labels = [
        label
        for label in original
        if label != "IfcOutlet"
    ]

    active_labels.sort(
        key=lambda label:
        int(original[label])
    )

    label_to_id = {
        label: index
        for index, label
        in enumerate(active_labels)
    }

    id_to_label = {
        index: label
        for label, index
        in label_to_id.items()
    }

    return label_to_id, id_to_label


# ============================================================
# COLLATE
# ============================================================

def create_collate_fn(
    vocabulary,
    max_length=2048,
):

    pad_idx = vocabulary["<PAD>"]
    unk_idx = vocabulary["<UNK>"]

    def collate(batch):

        sequences = []
        labels = []

        for sample in batch:

            text = sample["text"]

            tokens = [
                vocabulary.get(
                    char,
                    unk_idx
                )
                for char in text
            ]

            tokens = tokens[
                :max_length
            ]

            if not tokens:
                tokens = [unk_idx]

            sequences.append(tokens)

            labels.append(
                sample["label"]
            )

        max_len = max(
            len(x)
            for x in sequences
        )

        token_ids = torch.full(
            (
                len(batch),
                max_len
            ),
            pad_idx,
            dtype=torch.long
        )

        attention_mask = torch.zeros(
            (
                len(batch),
                max_len
            ),
            dtype=torch.long
        )

        for i, sequence in enumerate(
            sequences
        ):

            length = len(sequence)

            token_ids[
                i,
                :length
            ] = torch.tensor(
                sequence,
                dtype=torch.long
            )

            attention_mask[
                i,
                :length
            ] = 1

        labels = torch.tensor(
            labels,
            dtype=torch.long
        )

        return {
            "token_ids":
                token_ids,

            "attention_mask":
                attention_mask,

            "labels":
                labels,
        }

    return collate


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    targets,
    predictions,
    num_classes,
):

    confusion = [
        [0 for _ in range(num_classes)]
        for _ in range(num_classes)
    ]

    for actual, predicted in zip(
        targets,
        predictions
    ):

        confusion[actual][predicted] += 1

    precision = []
    recall = []
    f1 = []
    support = []

    for class_id in range(
        num_classes
    ):

        tp = confusion[
            class_id
        ][
            class_id
        ]

        fp = sum(
            confusion[row][class_id]
            for row in range(num_classes)
            if row != class_id
        )

        fn = sum(
            confusion[class_id][col]
            for col in range(num_classes)
            if col != class_id
        )

        sup = sum(
            confusion[class_id]
        )

        support.append(sup)

        p = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0.0
        )

        r = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0.0
        )

        f = (
            2 * p * r / (p + r)
            if p + r > 0
            else 0.0
        )

        precision.append(p)
        recall.append(r)
        f1.append(f)

    accuracy = (
        sum(
            confusion[i][i]
            for i in range(num_classes)
        )
        /
        len(targets)
    )

    macro_precision = sum(
        precision
    ) / num_classes

    macro_recall = sum(
        recall
    ) / num_classes

    macro_f1 = sum(
        f1
    ) / num_classes

    total = sum(support)

    weighted_precision = sum(
        precision[i] * support[i]
        for i in range(num_classes)
    ) / total

    weighted_recall = sum(
        recall[i] * support[i]
        for i in range(num_classes)
    ) / total

    weighted_f1 = sum(
        f1[i] * support[i]
        for i in range(num_classes)
    ) / total

    return {
        "accuracy": accuracy,
        "macro_precision":
            macro_precision,
        "macro_recall":
            macro_recall,
        "macro_f1":
            macro_f1,
        "weighted_precision":
            weighted_precision,
        "weighted_recall":
            weighted_recall,
        "weighted_f1":
            weighted_f1,
        "precision":
            precision,
        "recall":
            recall,
        "f1":
            f1,
        "support":
            support,
        "confusion_matrix":
            confusion,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    device = get_device()

    print("=" * 70)
    print("NIRMAN SEMANTIC TEST EVALUATION")
    print("=" * 70)

    print("Device:", device)
    print("Project root:", PROJECT_ROOT)

    # --------------------------------------------------------
    # CHECK FILES
    # --------------------------------------------------------

    print()
    print("Checking files...")

    for path in [
        TEST_FILE,
        LABEL_FILE,
        CHECKPOINT,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                f"Missing file: {path}"
            )

        print(
            f"  ✓ {path}"
        )

    # --------------------------------------------------------
    # LABELS
    # --------------------------------------------------------

    label_to_id, id_to_label = (
        load_labels()
    )

    num_classes = len(
        label_to_id
    )

    print()
    print(
        "Classes:",
        num_classes
    )

    for i in range(
        num_classes
    ):

        print(
            f"  {i:2d} "
            f"{id_to_label[i]}"
        )

    # --------------------------------------------------------
    # CHECKPOINT
    # --------------------------------------------------------

    print()
    print(
        "Loading semantic checkpoint..."
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    vocabulary = checkpoint[
        "vocab"
    ]

    checkpoint_classes = checkpoint[
        "num_classes"
    ]

    if checkpoint_classes != num_classes:

        raise RuntimeError(
            "Checkpoint class count does not "
            "match active dataset classes."
        )

    print("✓ Checkpoint loaded")

    print(
        "Best epoch:",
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

    print(
        "Vocabulary size:",
        len(vocabulary)
    )

    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    print()
    print(
        "Loading test dataset..."
    )

    dataset = NIRMANSemanticDataset(
        TEST_FILE,
        label_to_id,
        max_text_length=2048,
    )

    print(
        "Test samples:",
        len(dataset)
    )

    if len(dataset) == 0:

        raise RuntimeError(
            "Test dataset is empty."
        )

    # --------------------------------------------------------
    # LOADER
    # --------------------------------------------------------

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=create_collate_fn(
            vocabulary
        ),
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print()
    print(
        "Creating semantic model..."
    )

    model = SemanticClassifier(
        vocab_size=len(vocabulary),
        num_classes=num_classes,
    ).to(device)

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()

    print(
        "✓ Model loaded"
    )

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "RUNNING SEMANTIC TEST PREDICTION"
    )
    print("=" * 70)

    targets = []
    predictions = []

    processed = 0

    with torch.no_grad():

        for batch in loader:

            token_ids = batch[
                "token_ids"
            ].to(device)

            attention_mask = batch[
                "attention_mask"
            ].to(device)

            labels = batch[
                "labels"
            ].to(device)

            logits = model(
                token_ids,
                attention_mask
            )

            preds = torch.argmax(
                logits,
                dim=1
            )

            targets.extend(
                labels.cpu().tolist()
            )

            predictions.extend(
                preds.cpu().tolist()
            )

            processed += labels.size(0)

            if (
                processed % 160 == 0
                or processed == len(dataset)
            ):

                print(
                    f"Processed "
                    f"{processed}/"
                    f"{len(dataset)}"
                )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    metrics = calculate_metrics(
        targets,
        predictions,
        num_classes,
    )

    print()
    print("=" * 70)
    print(
        "NIRMAN SEMANTIC TEST RESULTS"
    )
    print("=" * 70)

    print(
        f"Test samples:       "
        f"{len(targets)}"
    )

    print(
        f"Classes evaluated:  "
        f"{num_classes}"
    )

    print()
    print(
        f"Accuracy:           "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Macro Precision:    "
        f"{metrics['macro_precision']:.4f}"
    )

    print(
        f"Macro Recall:       "
        f"{metrics['macro_recall']:.4f}"
    )

    print(
        f"Macro F1:           "
        f"{metrics['macro_f1']:.4f}"
    )

    print(
        f"Weighted Precision: "
        f"{metrics['weighted_precision']:.4f}"
    )

    print(
        f"Weighted Recall:    "
        f"{metrics['weighted_recall']:.4f}"
    )

    print(
        f"Weighted F1:        "
        f"{metrics['weighted_f1']:.4f}"
    )

    # --------------------------------------------------------
    # PER CLASS
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "PER-CLASS PERFORMANCE"
    )
    print("=" * 70)

    print(
        f"{'CLASS':35} "
        f"{'PREC':>8} "
        f"{'RECALL':>8} "
        f"{'F1':>8} "
        f"{'SUPPORT':>8}"
    )

    print("-" * 75)

    for i in range(
        num_classes
    ):

        print(
            f"{id_to_label[i]:35} "
            f"{metrics['precision'][i]:8.4f} "
            f"{metrics['recall'][i]:8.4f} "
            f"{metrics['f1'][i]:8.4f} "
            f"{metrics['support'][i]:8d}"
        )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "CONFUSION MATRIX"
    )
    print("=" * 70)

    print(
        "Rows = Actual"
    )

    print(
        "Columns = Predicted"
    )

    print()

    print(
        "     "
        + " ".join(
            f"{i:5d}"
            for i in range(num_classes)
        )
    )

    for i in range(
        num_classes
    ):

        print(
            f"{i:3d} "
            + " ".join(
                f"{value:5d}"
                for value in metrics[
                    "confusion_matrix"
                ][i]
            )
            + f"  {id_to_label[i]}"
        )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    results = {

        "model":
            "SemanticEncoder-BiLSTM",

        "checkpoint":
            str(CHECKPOINT),

        "test_samples":
            len(targets),

        "num_classes":
            num_classes,

        "labels":
            id_to_label,

        "best_epoch":
            checkpoint.get(
                "epoch"
            ),

        "validation_accuracy":
            checkpoint.get(
                "val_accuracy"
            ),

        "test_accuracy":
            metrics["accuracy"],

        "macro_precision":
            metrics[
                "macro_precision"
            ],

        "macro_recall":
            metrics[
                "macro_recall"
            ],

        "macro_f1":
            metrics[
                "macro_f1"
            ],

        "weighted_precision":
            metrics[
                "weighted_precision"
            ],

        "weighted_recall":
            metrics[
                "weighted_recall"
            ],

        "weighted_f1":
            metrics[
                "weighted_f1"
            ],

        "per_class": {

            id_to_label[i]: {

                "precision":
                    metrics[
                        "precision"
                    ][i],

                "recall":
                    metrics[
                        "recall"
                    ][i],

                "f1":
                    metrics[
                        "f1"
                    ][i],

                "support":
                    metrics[
                        "support"
                    ][i],
            }

            for i in range(
                num_classes
            )
        },

        "confusion_matrix":
            metrics[
                "confusion_matrix"
            ],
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
    print(
        "EVALUATION COMPLETE"
    )
    print("=" * 70)

    print(
        "Results saved:",
        RESULT_FILE
    )

    print("=" * 70)


if __name__ == "__main__":
    main()