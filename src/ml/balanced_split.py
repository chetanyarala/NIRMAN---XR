from pathlib import Path
import csv
import json
import random
from collections import Counter

ROOT = Path.cwd()
ML_DIR = ROOT / "data" / "processed" / "ml"

INPUT_FILES = {
    "train": ML_DIR / "train.csv",
    "validation": ML_DIR / "validation.csv",
    "test": ML_DIR / "test.csv",
}

OUTPUT_FILES = {
    "train": ML_DIR / "balanced_train.csv",
    "validation": ML_DIR / "balanced_validation.csv",
    "test": ML_DIR / "balanced_test.csv",
}

REPORT_FILE = ML_DIR / "balanced_split_report.json"

SEED = 42

# Minimum number of total objects required
# for the first classification experiment.
MIN_CLASS_SAMPLES = 10

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def load_all_rows():

    rows = []

    for path in INPUT_FILES.values():

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as f:

            rows.extend(
                csv.DictReader(f)
            )

    return rows


def write_csv(path, rows):

    if not rows:
        return

    fields = list(rows[0].keys())

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    print("=" * 70)
    print("NIRMAN BALANCED DATASET SPLITTER")
    print("=" * 70)

    rows = load_all_rows()

    print(
        "Total source samples:",
        len(rows)
    )

    # --------------------------------------------------------
    # Group by label
    # --------------------------------------------------------

    by_label = {}

    for row in rows:

        label = row["label"]

        by_label.setdefault(
            label,
            []
        ).append(row)

    print(
        "Original classes:",
        len(by_label)
    )

    # --------------------------------------------------------
    # Remove classes that cannot support a useful split
    # --------------------------------------------------------

    retained = {}
    excluded = {}

    for label, samples in by_label.items():

        if len(samples) < MIN_CLASS_SAMPLES:

            excluded[label] = len(samples)

        else:

            retained[label] = samples

    print()
    print(
        "Retained classes:",
        len(retained)
    )

    print(
        "Excluded classes:",
        len(excluded)
    )

    if excluded:

        print()
        print("Excluded:")

        for label, count in sorted(
            excluded.items()
        ):

            print(
                f"  {label:35} {count}"
            )

    # --------------------------------------------------------
    # Stratified split
    # --------------------------------------------------------

    random.seed(SEED)

    train = []
    validation = []
    test = []

    for label, samples in retained.items():

        samples = list(samples)

        random.shuffle(samples)

        n = len(samples)

        # Ensure all three splits get at least one
        # sample for retained classes.
        n_test = max(
            1,
            round(n * TEST_RATIO)
        )

        n_val = max(
            1,
            round(n * VAL_RATIO)
        )

        n_train = (
            n
            - n_val
            - n_test
        )

        # Safety for very small retained classes
        if n_train < 1:

            continue

        train.extend(
            samples[:n_train]
        )

        validation.extend(
            samples[
                n_train:
                n_train + n_val
            ]
        )

        test.extend(
            samples[
                n_train + n_val:
            ]
        )

    # --------------------------------------------------------
    # Shuffle final splits
    # --------------------------------------------------------

    random.shuffle(train)
    random.shuffle(validation)
    random.shuffle(test)

    # --------------------------------------------------------
    # Write
    # --------------------------------------------------------

    write_csv(
        OUTPUT_FILES["train"],
        train
    )

    write_csv(
        OUTPUT_FILES["validation"],
        validation
    )

    write_csv(
        OUTPUT_FILES["test"],
        test
    )

    # --------------------------------------------------------
    # Distribution
    # --------------------------------------------------------

    distributions = {}

    for name, split in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:

        distributions[name] = dict(
            Counter(
                row["label"]
                for row in split
            )
        )

    # --------------------------------------------------------
    # Verify every retained class
    # --------------------------------------------------------

    problems = []

    train_labels = set(
        distributions["train"]
    )

    val_labels = set(
        distributions["validation"]
    )

    test_labels = set(
        distributions["test"]
    )

    for label in retained:

        if label not in train_labels:
            problems.append(
                f"{label}: missing from train"
            )

        if label not in val_labels:
            problems.append(
                f"{label}: missing from validation"
            )

        if label not in test_labels:
            problems.append(
                f"{label}: missing from test"
            )

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    report = {

        "source_samples":
            len(rows),

        "retained_classes":
            sorted(retained),

        "excluded_classes":
            excluded,

        "minimum_class_samples":
            MIN_CLASS_SAMPLES,

        "train_samples":
            len(train),

        "validation_samples":
            len(validation),

        "test_samples":
            len(test),

        "distributions":
            distributions,

        "problems":
            problems,

        "seed":
            SEED,
    }

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=2
        )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("BALANCED DATASET")
    print("=" * 70)

    print(
        "Train:",
        len(train)
    )

    print(
        "Validation:",
        len(validation)
    )

    print(
        "Test:",
        len(test)
    )

    print()
    print(
        "Classes:",
        len(retained)
    )

    print()
    print(
        "CLASS DISTRIBUTION"
    )

    print(
        f"{'CLASS':40}"
        f"{'TRAIN':>8}"
        f"{'VAL':>8}"
        f"{'TEST':>8}"
    )

    print("-" * 66)

    for label in sorted(retained):

        print(
            f"{label:40}"
            f"{distributions['train'].get(label, 0):8}"
            f"{distributions['validation'].get(label, 0):8}"
            f"{distributions['test'].get(label, 0):8}"
        )

    print()
    print(
        "Excluded classes:"
    )

    for label, count in sorted(
        excluded.items()
    ):

        print(
            f"  {label}: {count}"
        )

    print()
    print(
        "Split problems:",
        len(problems)
    )

    if problems:

        for problem in problems:
            print(
                "  ✗",
                problem
            )

        print()
        print(
            "BALANCED SPLIT: FAILED"
        )

    else:

        print()
        print(
            "BALANCED SPLIT: PASSED"
        )

    print()
    print(
        "Report:",
        REPORT_FILE
    )

    print("=" * 70)


if __name__ == "__main__":
    main()