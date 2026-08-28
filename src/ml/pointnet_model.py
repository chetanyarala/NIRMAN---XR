import torch
import torch.nn as nn
import torch.nn.functional as F


class PointNet(nn.Module):

    def __init__(
        self,
        num_classes=15
    ):
        super().__init__()

        # ====================================================
        # Point-wise feature extraction
        # ====================================================

        self.conv1 = nn.Conv1d(
            3,
            64,
            1
        )

        self.bn1 = nn.BatchNorm1d(64)

        self.conv2 = nn.Conv1d(
            64,
            128,
            1
        )

        self.bn2 = nn.BatchNorm1d(128)

        self.conv3 = nn.Conv1d(
            128,
            256,
            1
        )

        self.bn3 = nn.BatchNorm1d(256)

        # ====================================================
        # Classification head
        # ====================================================

        self.fc1 = nn.Linear(
            256,
            128
        )

        self.bn4 = nn.BatchNorm1d(128)

        self.dropout = nn.Dropout(
            0.3
        )

        self.fc2 = nn.Linear(
            128,
            num_classes
        )

    def forward(self, x):

        # x:
        # [batch, 3, points]

        x = F.relu(
            self.bn1(
                self.conv1(x)
            )
        )

        x = F.relu(
            self.bn2(
                self.conv2(x)
            )
        )

        x = F.relu(
            self.bn3(
                self.conv3(x)
            )
        )

        # Global feature
        x = torch.max(
            x,
            dim=2
        )[0]

        # [batch, 256]

        x = F.relu(
            self.bn4(
                self.fc1(x)
            )
        )

        x = self.dropout(x)

        x = self.fc2(x)

        return x