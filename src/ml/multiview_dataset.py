import csv
from pathlib import Path

from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms


class NIRMANMultiViewDataset(Dataset):

    """
    NIRMAN 12-view BIM image dataset.

    Each BIM object contains exactly 12 rendered PNG views.

    Expected CSV columns:

        object_hash
        label
        png_view_01
        png_view_02
        ...
        png_view_12

    The dataset returns:

        images:
            Tensor [12, 3, H, W]

        label:
            Tensor scalar

        object_hash:
            Object identifier

        label_name:
            IFC class
    """

    def __init__(
        self,
        csv_file,
        label_to_id,
        image_size=224,
        training=False,
    ):

        self.csv_file = Path(csv_file)

        self.label_to_id = label_to_id

        self.training = training

        # ====================================================
        # IMAGE TRANSFORMS
        # ====================================================

        if training:

            self.transform = transforms.Compose([

                transforms.Resize(
                    (image_size, image_size)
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
            ])

        else:

            self.transform = transforms.Compose([

                transforms.Resize(
                    (image_size, image_size)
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
            ])

        # ====================================================
        # LOAD CSV
        # ====================================================

        with open(
            self.csv_file,
            "r",
            encoding="utf-8"
        ) as f:

            self.rows = list(
                csv.DictReader(f)
            )

        if not self.rows:

            raise RuntimeError(
                f"No samples found in "
                f"{self.csv_file}"
            )

        # ====================================================
        # FIND ACTUAL PNG VIEW COLUMNS
        # ====================================================

        columns = list(
            self.rows[0].keys()
        )

        # IMPORTANT:
        #
        # DO NOT include png_view_count.
        #
        # png_view_count contains "12", not a
        # path to an image.

        self.view_columns = [
            column
            for column in columns
            if (
                column.startswith("png_view_")
                and column != "png_view_count"
            )
        ]

        # Sort numerically:
        #
        # png_view_01
        # png_view_02
        # ...
        # png_view_11
        # png_view_12

        self.view_columns.sort(
            key=self._view_number
        )

        # ====================================================
        # VALIDATE VIEW COUNT
        # ====================================================

        if len(self.view_columns) != 12:

            raise RuntimeError(
                "\nExpected exactly 12 PNG view columns.\n"
                f"Found {len(self.view_columns)}:\n"
                f"{self.view_columns}\n\n"
                f"CSV columns:\n"
                f"{columns}"
            )

        print(
            f"Loaded {len(self.rows)} "
            f"samples from "
            f"{self.csv_file.name}"
        )

        print(
            "View columns:",
            self.view_columns
        )

    # ========================================================
    # EXTRACT VIEW NUMBER
    # ========================================================

    @staticmethod
    def _view_number(column):

        try:

            return int(
                column.rsplit(
                    "_",
                    1
                )[1]
            )

        except (
            ValueError,
            IndexError
        ):

            return 0

    # ========================================================
    # LENGTH
    # ========================================================

    def __len__(self):

        return len(
            self.rows
        )

    # ========================================================
    # LOAD IMAGE PATH
    # ========================================================

    def _resolve_image_path(
        self,
        raw_path
    ):

        if raw_path is None:

            raise FileNotFoundError(
                "Image path is None"
            )

        raw_path = str(
            raw_path
        ).strip()

        if not raw_path:

            raise FileNotFoundError(
                "Image path is empty"
            )

        path = Path(
            raw_path
        )

        # ----------------------------------------------------
        # Absolute path
        # ----------------------------------------------------

        if path.is_absolute():

            return path

        # ----------------------------------------------------
        # Relative path
        #
        # Dataset paths were generated relative to
        # the NIRMAN-XR project root.
        # ----------------------------------------------------

        project_root = Path.cwd()

        candidate = (
            project_root
            / path
        )

        if candidate.exists():

            return candidate

        # ----------------------------------------------------
        # Some manifests may contain data/raw/... paths
        # while the current working directory is different.
        # ----------------------------------------------------

        candidate = (
            Path(__file__)
            .resolve()
            .parents[2]
            / path
        )

        if candidate.exists():

            return candidate

        return (
            project_root
            / path
        )

    # ========================================================
    # GET ITEM
    # ========================================================

    def __getitem__(
        self,
        index
    ):

        row = self.rows[
            index
        ]

        object_hash = row[
            "object_hash"
        ]

        label_name = row[
            "label"
        ]

        # ----------------------------------------------------
        # Label
        # ----------------------------------------------------

        if label_name not in self.label_to_id:

            raise KeyError(
                f"Unknown label "
                f"'{label_name}' "
                f"for object "
                f"'{object_hash}'"
            )

        label = self.label_to_id[
            label_name
        ]

        # ----------------------------------------------------
        # Load 12 views
        # ----------------------------------------------------

        images = []

        for view_index, view_column in enumerate(
            self.view_columns,
            start=1
        ):

            raw_path = row[
                view_column
            ]

            image_path = (
                self._resolve_image_path(
                    raw_path
                )
            )

            if not image_path.exists():

                raise FileNotFoundError(

                    f"\nMissing image:\n"
                    f"{image_path}\n\n"

                    f"Object:\n"
                    f"{object_hash}\n\n"

                    f"View:\n"
                    f"{view_index}\n"

                    f"CSV column:\n"
                    f"{view_column}\n"

                    f"CSV value:\n"
                    f"{raw_path}"
                )

            try:

                image = Image.open(
                    image_path
                ).convert("RGB")

            except Exception as exc:

                raise RuntimeError(

                    f"\nFailed to load image:\n"
                    f"{image_path}\n\n"

                    f"Object:\n"
                    f"{object_hash}\n\n"

                    f"View:\n"
                    f"{view_index}"

                ) from exc

            image = self.transform(
                image
            )

            images.append(
                image
            )

        # ====================================================
        # STACK VIEWS
        #
        # [12, 3, H, W]
        # ====================================================

        images = torch.stack(
            images,
            dim=0
        )

        # ====================================================
        # FINAL VALIDATION
        # ====================================================

        if images.shape[0] != 12:

            raise RuntimeError(
                f"Expected 12 views but "
                f"got {images.shape[0]} "
                f"for object "
                f"{object_hash}"
            )

        return {

            "images":
                images,

            "label":
                torch.tensor(
                    label,
                    dtype=torch.long
                ),

            "object_hash":
                object_hash,

            "label_name":
                label_name,
        }