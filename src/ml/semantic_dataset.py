import csv
import json
from pathlib import Path
from collections import defaultdict

import psycopg2
import torch
from torch.utils.data import Dataset


# ============================================================
# PROJECT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ML_DIR = PROJECT_ROOT / "data" / "processed" / "ml"

LABEL_FILE = ML_DIR / "labels.json"


# ============================================================
# DATASET
# ============================================================

class NIRMANSemanticDataset(Dataset):

    def __init__(
        self,
        csv_file,
        label_to_id,
        max_text_length=2048,
    ):

        self.csv_file = Path(csv_file)

        self.label_to_id = label_to_id

        self.max_text_length = max_text_length

        self.samples = []

        self._load_csv()

        self._load_semantics()

        print(
            f"Loaded {len(self.samples)} semantic samples "
            f"from {self.csv_file.name}"
        )

    # ========================================================
    # LOAD CSV
    # ========================================================

    def _load_csv(self):

        with open(
            self.csv_file,
            "r",
            encoding="utf-8"
        ) as f:

            reader = csv.DictReader(f)

            for row in reader:

                label = row.get("label")

                if label not in self.label_to_id:
                    continue

                semantic_id = row.get(
                    "semantic_id"
                )

                global_id = row.get(
                    "global_id"
                )

                object_hash = row.get(
                    "object_hash"
                )

                if not semantic_id:
                    continue

                try:

                    semantic_id = int(
                        semantic_id
                    )

                except ValueError:

                    continue

                self.samples.append(
                    {
                        "semantic_id":
                            semantic_id,

                        "global_id":
                            global_id,

                        "object_hash":
                            object_hash,

                        "label":
                            self.label_to_id[
                                label
                            ],

                        "label_name":
                            label,
                    }
                )

    # ========================================================
    # DATABASE
    # ========================================================

    def _load_semantics(self):

        if not self.samples:

            raise RuntimeError(
                "No valid samples found in CSV."
            )

        semantic_ids = [
            sample["semantic_id"]
            for sample in self.samples
        ]

        conn = psycopg2.connect(
            dbname="nirman",
            user="reddyamar",
            host="localhost"
        )

        cur = conn.cursor()

        # ----------------------------------------------------
        # Semantic information
        # ----------------------------------------------------

        cur.execute(
            """
            SELECT
                semantic_id,
                global_id,
                ifc_class,
                name,
                object_type,
                schema,
                building_name,
                storey_name,
                spatial_container_type
            FROM bim_semantics
            WHERE semantic_id = ANY(%s)
            """,
            (semantic_ids,)
        )

        semantic_rows = cur.fetchall()

        semantics = {}

        for row in semantic_rows:

            (
                semantic_id,
                global_id,
                ifc_class,
                name,
                object_type,
                schema,
                building_name,
                storey_name,
                spatial_container_type,
            ) = row

            semantics[
                semantic_id
            ] = {

                "global_id":
                    global_id,

                "ifc_class":
                    ifc_class,

                "name":
                    name,

                "object_type":
                    object_type,

                "schema":
                    schema,

                "building_name":
                    building_name,

                "storey_name":
                    storey_name,

                "spatial_container_type":
                    spatial_container_type,
            }

        # ----------------------------------------------------
        # Properties
        # ----------------------------------------------------

        properties = defaultdict(list)

        cur.execute(
            """
            SELECT
                semantic_id,
                property_set,
                property_name,
                property_value,
                value_type
            FROM bim_properties
            WHERE semantic_id = ANY(%s)
            ORDER BY semantic_id, property_id
            """,
            (semantic_ids,)
        )

        property_rows = cur.fetchall()

        for row in property_rows:

            (
                semantic_id,
                property_set,
                property_name,
                property_value,
                value_type,
            ) = row

            properties[
                semantic_id
            ].append(
                {
                    "property_set":
                        property_set,

                    "property_name":
                        property_name,

                    "property_value":
                        property_value,

                    "value_type":
                        value_type,
                }
            )

        cur.close()
        conn.close()

        # ----------------------------------------------------
        # Merge
        # ----------------------------------------------------

        complete_samples = []

        missing = 0

        for sample in self.samples:

            semantic_id = sample[
                "semantic_id"
            ]

            semantic = semantics.get(
                semantic_id
            )

            if semantic is None:

                missing += 1

                continue

            sample["semantic"] = semantic

            sample["properties"] = (
                properties.get(
                    semantic_id,
                    []
                )
            )

            complete_samples.append(
                sample
            )

        self.samples = complete_samples

        if missing:

            print(
                f"WARNING: {missing} samples "
                f"had no semantic database record."
            )

    # ========================================================
    # CLEAN TEXT
    # ========================================================

    @staticmethod
    def _clean(value):

        if value is None:
            return ""

        value = str(value)

        value = value.replace(
            "\n",
            " "
        )

        value = value.replace(
            "\r",
            " "
        )

        return value.strip()

    # ========================================================
    # BUILD SEMANTIC TEXT
    # ========================================================

    def _build_text(self, sample):

        semantic = sample[
            "semantic"
        ]

        parts = []

        # ----------------------------------------------------
        # IMPORTANT:
        #
        # ifc_class is NOT included.
        #
        # It is the target label.
        #
        # Including it would cause label leakage.
        # ----------------------------------------------------

        fields = [

            (
                "name",
                semantic.get(
                    "name"
                )
            ),

            (
                "object_type",
                semantic.get(
                    "object_type"
                )
            ),

            (
                "schema",
                semantic.get(
                    "schema"
                )
            ),

            (
                "building",
                semantic.get(
                    "building_name"
                )
            ),

            (
                "storey",
                semantic.get(
                    "storey_name"
                )
            ),

            (
                "spatial_container",
                semantic.get(
                    "spatial_container_type"
                )
            ),
        ]

        for key, value in fields:

            value = self._clean(
                value
            )

            if value:

                parts.append(
                    f"{key}: {value}"
                )

        # ----------------------------------------------------
        # PROPERTIES
        # ----------------------------------------------------

        for prop in sample[
            "properties"
        ]:

            property_set = self._clean(
                prop.get(
                    "property_set"
                )
            )

            property_name = self._clean(
                prop.get(
                    "property_name"
                )
            )

            property_value = self._clean(
                prop.get(
                    "property_value"
                )
            )

            value_type = self._clean(
                prop.get(
                    "value_type"
                )
            )

            if not property_name:
                continue

            parts.append(
                "property_set: "
                f"{property_set} | "
                "property: "
                f"{property_name} | "
                "value: "
                f"{property_value} | "
                "type: "
                f"{value_type}"
            )

        text = " [SEP] ".join(
            parts
        )

        return text[
            :self.max_text_length
        ]

    # ========================================================
    # CHARACTER VOCABULARY
    # ========================================================

    @staticmethod
    def build_vocabulary(
        datasets,
        max_vocab_size=512
    ):

        counter = defaultdict(int)

        for dataset in datasets:

            for sample in dataset.samples:

                text = dataset._build_text(
                    sample
                )

                for char in text:

                    counter[char] += 1

        # Special tokens

        vocab = {
            "<PAD>": 0,
            "<UNK>": 1,
        }

        sorted_chars = sorted(
            counter.items(),
            key=lambda x: x[1],
            reverse=True
        )

        for char, _ in sorted_chars:

            if len(vocab) >= max_vocab_size:
                break

            if char not in vocab:

                vocab[char] = len(vocab)

        return vocab

    # ========================================================
    # ENCODE TEXT
    # ========================================================

    def encode_text(
        self,
        text,
        vocabulary,
    ):

        encoded = [
            vocabulary.get(
                char,
                vocabulary["<UNK>"]
            )
            for char in text
        ]

        encoded = encoded[
            :self.max_text_length
        ]

        return encoded

    # ========================================================
    # GET ITEM
    # ========================================================

    def __getitem__(self, index):

        sample = self.samples[
            index
        ]

        text = self._build_text(
            sample
        )

        return {

            "text":
                text,

            "label":
                torch.tensor(
                    sample["label"],
                    dtype=torch.long
                ),

            "label_name":
                sample["label_name"],

            "semantic_id":
                sample["semantic_id"],

            "global_id":
                sample["global_id"],

            "object_hash":
                sample["object_hash"],
        }

    # ========================================================
    # LENGTH
    # ========================================================

    def __len__(self):

        return len(
            self.samples
        )


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("NIRMAN SEMANTIC DATASET TEST")
    print("=" * 70)

    # --------------------------------------------------------
    # Load labels
    # --------------------------------------------------------

    with open(
        LABEL_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        label_data = json.load(f)

    original_mapping = (
        label_data["label_to_id"]
    )

    # Remove the one-sample class.

    active_labels = [
        label
        for label in original_mapping
        if label != "IfcOutlet"
    ]

    active_labels.sort(
        key=lambda label:
        int(original_mapping[label])
    )

    label_to_id = {
        label: index
        for index, label
        in enumerate(active_labels)
    }

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = NIRMANSemanticDataset(
        ML_DIR / "balanced_train.csv",
        label_to_id
    )

    print()
    print(
        "Dataset size:",
        len(dataset)
    )

    if len(dataset) == 0:

        raise RuntimeError(
            "Semantic dataset is empty."
        )

    # --------------------------------------------------------
    # Sample
    # --------------------------------------------------------

    sample = dataset[0]

    print()
    print(
        "Object hash:",
        sample["object_hash"]
    )

    print(
        "Semantic ID:",
        sample["semantic_id"]
    )

    print(
        "Global ID:",
        sample["global_id"]
    )

    print(
        "Label:",
        sample["label"]
    )

    print(
        "Label name:",
        sample["label_name"]
    )

    print(
        "Number of characters:",
        len(sample["text"])
    )

    print()
    print(
        "Semantic text:"
    )

    print("-" * 70)

    print(
        sample["text"][:3000]
    )

    print("-" * 70)

    # --------------------------------------------------------
    # Property count
    # --------------------------------------------------------

    print(
        "Properties:",
        len(
            dataset.samples[0][
                "properties"
            ]
        )
    )

    print("=" * 70)
    print(
        "✓ SEMANTIC DATASET TEST PASSED"
    )
    print("=" * 70)