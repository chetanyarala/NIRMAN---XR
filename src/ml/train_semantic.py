import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from semantic_dataset import NIRMANSemanticDataset
from semantic_model import SemanticClassifier


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ML_DIR = PROJECT_ROOT / "data" / "processed" / "ml"
MODEL_DIR = PROJECT_ROOT / "models"

TRAIN_FILE = ML_DIR / "balanced_train.csv"
VAL_FILE = ML_DIR / "balanced_validation.csv"
LABEL_FILE = ML_DIR / "labels.json"

BEST_MODEL = MODEL_DIR / "semantic_best.pt"
FINAL_MODEL = MODEL_DIR / "semantic_final.pt"
HISTORY_FILE = MODEL_DIR / "semantic_history.json"


SEED = 42

BATCH_SIZE = 16
EPOCHS = 30

LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4

PATIENCE = 7

VOCAB_SIZE = 512
MAX_TEXT_LENGTH = 2048

NUM_WORKERS = 0


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)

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

    # Keep exactly the 15 classes used by
    # the balanced dataset.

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
# VOCABULARY
# ============================================================

def build_vocabulary(train_dataset):

    vocabulary = (
        NIRMANSemanticDataset.build_vocabulary(
            [train_dataset],
            max_vocab_size=VOCAB_SIZE,
        )
    )

    return vocabulary


# ============================================================
# TEXT COLLATION
# ============================================================

def create_collate_fn(
    vocabulary,
    max_length=MAX_TEXT_LENGTH,
):

    pad_idx = vocabulary["<PAD>"]
    unk_idx = vocabulary["<UNK>"]

    def collate(batch):

        encoded_sequences = []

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

            encoded_sequences.append(
                tokens
            )

            labels.append(
                sample["label"]
            )

        max_len = max(
            len(tokens)
            for tokens in encoded_sequences
        )

        # Avoid zero-length sequences.

        max_len = max(
            max_len,
            1
        )

        token_tensor = torch.full(
            (
                len(batch),
                max_len
            ),
            pad_idx,
            dtype=torch.long,
        )

        attention_mask = torch.zeros(
            (
                len(batch),
                max_len
            ),
            dtype=torch.long,
        )

        for i, tokens in enumerate(
            encoded_sequences
        ):

            if not tokens:
                tokens = [unk_idx]

            length = min(
                len(tokens),
                max_len
            )

            token_tensor[
                i,
                :length
            ] = torch.tensor(
                tokens[:length],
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
                token_tensor,

            "attention_mask":
                attention_mask,

            "labels":
                labels,
        }

    return collate


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(
    dataset,
    num_classes,
):

    counts = torch.zeros(
        num_classes,
        dtype=torch.float32
    )

    for sample in dataset.samples:

        label = sample["label"]

        counts[label] += 1

    # Inverse-frequency weighting.

    weights = torch.zeros_like(
        counts
    )

    for i in range(num_classes):

        if counts[i] > 0:

            weights[i] = (
                len(dataset)
                /
                (
                    num_classes
                    * counts[i]
                )
            )

        else:

            weights[i] = 0.0

    return weights, counts


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
):

    model.train()

    total_loss = 0.0

    correct = 0
    total = 0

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

        optimizer.zero_grad()

        logits = model(
            token_ids,
            attention_mask
        )

        loss = criterion(
            logits,
            labels
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += (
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

        total += labels.size(0)

    return (
        total_loss / total,
        correct / total
    )


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    device,
):

    model.eval()

    total_loss = 0.0

    correct = 0
    total = 0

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

        loss = criterion(
            logits,
            labels
        )

        total_loss += (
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

        total += labels.size(0)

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

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("NIRMAN SEMANTIC ENCODER TRAINING")
    print("=" * 70)

    print("Device:", device)

    print(
        "Project root:",
        PROJECT_ROOT
    )

    # --------------------------------------------------------
    # FILE CHECK
    # --------------------------------------------------------

    print()
    print("Checking required files...")

    required_files = [
        TRAIN_FILE,
        VAL_FILE,
        LABEL_FILE,
    ]

    for path in required_files:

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

    if num_classes != 15:

        raise RuntimeError(
            f"Expected 15 active classes, "
            f"found {num_classes}"
        )

    print()
    print(
        "Active classes:",
        num_classes
    )

    for index in range(
        num_classes
    ):

        print(
            f"  {index:2d} "
            f"{id_to_label[index]}"
        )

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    print()
    print(
        "Loading semantic datasets..."
    )

    train_dataset = (
        NIRMANSemanticDataset(
            TRAIN_FILE,
            label_to_id,
            max_text_length=
                MAX_TEXT_LENGTH,
        )
    )

    val_dataset = (
        NIRMANSemanticDataset(
            VAL_FILE,
            label_to_id,
            max_text_length=
                MAX_TEXT_LENGTH,
        )
    )

    if len(train_dataset) == 0:

        raise RuntimeError(
            "Training semantic dataset is empty."
        )

    if len(val_dataset) == 0:

        raise RuntimeError(
            "Validation semantic dataset is empty."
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
    # VOCABULARY
    # --------------------------------------------------------

    print()
    print(
        "Building character vocabulary..."
    )

    vocabulary = build_vocabulary(
        train_dataset
    )

    print(
        "Vocabulary size:",
        len(vocabulary)
    )

    # --------------------------------------------------------
    # DATA LOADERS
    # --------------------------------------------------------

    collate_fn = create_collate_fn(
        vocabulary,
        MAX_TEXT_LENGTH
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=False,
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

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        "Parameters:",
        f"{parameters:,}"
    )

    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    class_weights, counts = (
        calculate_class_weights(
            train_dataset,
            num_classes
        )
    )

    class_weights = (
        class_weights.to(device)
    )

    print()
    print(
        "Training class distribution:"
    )

    for i in range(
        num_classes
    ):

        print(
            f"  {id_to_label[i]:35} "
            f"{int(counts[i].item())}"
        )

    # --------------------------------------------------------
    # LOSS
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    print()
    print(
        "✓ Class-weighted loss enabled"
    )

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("STARTING SEMANTIC TRAINING")
    print("=" * 70)

    history = []

    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    best_epoch = 0

    epochs_without_improvement = 0

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        train_loss, train_acc = (
            train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
            )
        )

        val_loss, val_acc = (
            validate(
                model,
                val_loader,
                criterion,
                device,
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

        history.append(
            {
                "epoch": epoch,
                "train_loss":
                    train_loss,
                "train_accuracy":
                    train_acc,
                "val_loss":
                    val_loss,
                "val_accuracy":
                    val_acc,
                "learning_rate":
                    current_lr,
            }
        )

        # ----------------------------------------------------
        # BEST CHECKPOINT
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_val_accuracy = (
                val_acc
            )

            best_epoch = epoch

            epochs_without_improvement = 0

            checkpoint = {

                "model_state_dict":
                    model.state_dict(),

                "vocab":
                    vocabulary,

                "label_to_id":
                    label_to_id,

                "id_to_label":
                    id_to_label,

                "num_classes":
                    num_classes,

                "vocab_size":
                    len(vocabulary),

                "max_text_length":
                    MAX_TEXT_LENGTH,

                "epoch":
                    epoch,

                "val_loss":
                    val_loss,

                "val_accuracy":
                    val_acc,

            }

            torch.save(
                checkpoint,
                BEST_MODEL
            )

            print(
                "  ✓ Best semantic checkpoint saved"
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

    final_checkpoint = {

        "model_state_dict":
            model.state_dict(),

        "vocab":
            vocabulary,

        "label_to_id":
            label_to_id,

        "id_to_label":
            id_to_label,

        "num_classes":
            num_classes,

        "vocab_size":
            len(vocabulary),

        "max_text_length":
            MAX_TEXT_LENGTH,

        "epoch":
            epoch,

    }

    torch.save(
        final_checkpoint,
        FINAL_MODEL
    )

    # --------------------------------------------------------
    # HISTORY
    # --------------------------------------------------------

    history_data = {

        "best_epoch":
            best_epoch,

        "best_validation_loss":
            best_val_loss,

        "best_validation_accuracy":
            best_val_accuracy,

        "epochs_completed":
            len(history),

        "vocabulary_size":
            len(vocabulary),

        "num_classes":
            num_classes,

        "history":
            history,
    }

    with open(
        HISTORY_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            history_data,
            f,
            indent=2
        )

    # --------------------------------------------------------
    # COMPLETE
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "NIRMAN SEMANTIC TRAINING COMPLETE"
    )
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
        "Training history:",
        HISTORY_FILE
    )

    print("=" * 70)


if __name__ == "__main__":
    main()