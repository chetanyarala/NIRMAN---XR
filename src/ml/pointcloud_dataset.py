from pathlib import Path
import csv

import numpy as np
import torch
from torch.utils.data import Dataset


PROJECT_ROOT = Path.cwd()


class NIRMANPointCloudDataset(Dataset):

    def __init__(
        self,
        csv_file,
        label_to_id,
        num_points=1024,
    ):

        self.csv_file = Path(csv_file)
        self.label_to_id = label_to_id
        self.num_points = num_points

        with open(
            self.csv_file,
            "r",
            encoding="utf-8"
        ) as f:

            self.rows = list(
                csv.DictReader(f)
            )

        # ----------------------------------------------------
        # Remove extremely rare classes
        # ----------------------------------------------------

        self.rows = [
            row
            for row in self.rows
            if row["label"] in label_to_id
        ]

        print(
            f"Loaded {len(self.rows)} samples "
            f"from {self.csv_file.name}"
        )

    # ========================================================
    # PLY LOADER
    # ========================================================

    def load_ply(self, path):

        path = Path(path)

        with open(
            path,
            "rb"
        ) as f:

            header = []

            while True:

                line = f.readline()

                if not line:
                    raise RuntimeError(
                        "Invalid PLY file"
                    )

                decoded = line.decode(
                    "ascii",
                    errors="ignore"
                ).strip()

                header.append(decoded)

                if decoded == "end_header":
                    break

            vertex_count = 0

            for line in header:

                if line.startswith(
                    "element vertex"
                ):

                    vertex_count = int(
                        line.split()[-1]
                    )

            if vertex_count == 0:
                raise RuntimeError(
                    "PLY contains no vertices"
                )

            # ------------------------------------------------
            # Binary little endian:
            # float x
            # float y
            # float z
            # ------------------------------------------------

            vertices = np.fromfile(
                f,
                dtype=np.dtype(
                    [
                        ("x", "<f4"),
                        ("y", "<f4"),
                        ("z", "<f4"),
                    ]
                ),
                count=vertex_count,
            )

        points = np.stack(
            [
                vertices["x"],
                vertices["y"],
                vertices["z"],
            ],
            axis=1,
        )

        return points.astype(
            np.float32
        )

    # ========================================================
    # NORMALIZATION
    # ========================================================

    def normalize(self, points):

        center = points.mean(
            axis=0
        )

        points = points - center

        scale = np.max(
            np.linalg.norm(
                points,
                axis=1
            )
        )

        if scale > 0:

            points = (
                points / scale
            )

        return points

    # ========================================================
    # POINT SAMPLING
    # ========================================================

    def sample_points(
        self,
        points
    ):

        count = len(points)

        if count >= self.num_points:

            indices = np.random.choice(
                count,
                self.num_points,
                replace=False
            )

        else:

            indices = np.random.choice(
                count,
                self.num_points,
                replace=True
            )

        return points[
            indices
        ]

    # ========================================================
    # GET ITEM
    # ========================================================

    def __getitem__(
        self,
        index
    ):

        row = self.rows[index]

        ply_path = (
            PROJECT_ROOT
            / row["ply_path"]
        )

        points = self.load_ply(
            ply_path
        )

        points = self.normalize(
            points
        )

        points = self.sample_points(
            points
        )

        # PointNet convention:
        # [channels, points]

        points = torch.from_numpy(
            points.T
        )

        label = self.label_to_id[
            row["label"]
        ]

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return {
            "points": points,
            "label": label,
            "object_hash":
                row["object_hash"],
        }

    # ========================================================
    # LENGTH
    # ========================================================

    def __len__(self):

        return len(self.rows)