import torch
import torch.nn as nn
from torchvision import models


class NIRMANMultiViewResNet(nn.Module):

    """
    NIRMAN Multi-View BIM Classifier.

    Input:
        [B, 12, 3, 224, 224]

    Architecture:

        12 rendered BIM views
                |
                v
        Shared ResNet-18
                |
                v
        12 feature vectors
                |
                v
        Mean + Max pooling
                |
                v
        Feature fusion
                |
                v
        MLP classifier
                |
                v
        BIM class
    """

    def __init__(
        self,
        num_classes=15,
        pretrained=True,
        freeze_backbone=False,
    ):

        super().__init__()

        self.num_classes = num_classes

        # ====================================================
        # RESNET-18 BACKBONE
        # ====================================================

        if pretrained:

            try:

                weights = (
                    models.ResNet18_Weights.DEFAULT
                )

                backbone = models.resnet18(
                    weights=weights
                )

            except Exception:

                print(
                    "WARNING: Could not load "
                    "pretrained ResNet-18 weights."
                )

                backbone = models.resnet18(
                    weights=None
                )

        else:

            backbone = models.resnet18(
                weights=None
            )

        # ----------------------------------------------------
        # Remove final classification layer
        # ----------------------------------------------------

        feature_dim = (
            backbone.fc.in_features
        )

        backbone.fc = nn.Identity()

        self.backbone = backbone

        self.feature_dim = feature_dim

        # ====================================================
        # FREEZE BACKBONE OPTION
        # ====================================================

        if freeze_backbone:

            for parameter in (
                self.backbone.parameters()
            ):

                parameter.requires_grad = False

        # ====================================================
        # MULTI-VIEW CLASSIFIER
        # ====================================================

        # We concatenate:
        #
        # mean pooled features
        # +
        # max pooled features
        #
        # Therefore:
        #
        # 512 + 512 = 1024

        fusion_dim = (
            feature_dim * 2
        )

        self.classifier = nn.Sequential(

            nn.Linear(
                fusion_dim,
                256
            ),

            nn.BatchNorm1d(
                256
            ),

            nn.ReLU(),

            nn.Dropout(
                p=0.4
            ),

            nn.Linear(
                256,
                128
            ),

            nn.ReLU(),

            nn.Dropout(
                p=0.25
            ),

            nn.Linear(
                128,
                num_classes
            ),
        )

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(
        self,
        images
    ):

        """
        images shape:

            [B, 12, 3, 224, 224]

        """

        batch_size = (
            images.shape[0]
        )

        num_views = (
            images.shape[1]
        )

        channels = (
            images.shape[2]
        )

        height = (
            images.shape[3]
        )

        width = (
            images.shape[4]
        )

        # ----------------------------------------------------
        # Validate input
        # ----------------------------------------------------

        if num_views != 12:

            raise ValueError(
                f"Expected 12 views, "
                f"got {num_views}"
            )

        if channels != 3:

            raise ValueError(
                f"Expected 3 channels, "
                f"got {channels}"
            )

        # ----------------------------------------------------
        # Merge batch and view dimensions
        #
        # [B, 12, 3, H, W]
        #
        # becomes:
        #
        # [B*12, 3, H, W]
        # ----------------------------------------------------

        images = images.reshape(
            batch_size * num_views,
            channels,
            height,
            width
        )

        # ----------------------------------------------------
        # Shared CNN encoder
        # ----------------------------------------------------

        features = self.backbone(
            images
        )

        # Shape:
        #
        # [B*12, 512]

        # ----------------------------------------------------
        # Restore view dimension
        # ----------------------------------------------------

        features = features.reshape(
            batch_size,
            num_views,
            self.feature_dim
        )

        # Shape:
        #
        # [B, 12, 512]

        # ====================================================
        # VIEW POOLING
        # ====================================================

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

        # ----------------------------------------------------
        # Fuse mean + max
        # ----------------------------------------------------

        fused = torch.cat(
            [
                mean_features,
                max_features
            ],
            dim=1
        )

        # Shape:
        #
        # [B, 1024]

        # ====================================================
        # CLASSIFICATION
        # ====================================================

        logits = self.classifier(
            fused
        )

        # Shape:
        #
        # [B, num_classes]

        return logits


# ============================================================
# MODEL TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("NIRMAN MULTIVIEW RESNET MODEL TEST")
    print("=" * 60)

    if torch.backends.mps.is_available():

        device = torch.device(
            "mps"
        )

    elif torch.cuda.is_available():

        device = torch.device(
            "cuda"
        )

    else:

        device = torch.device(
            "cpu"
        )

    print(
        "Device:",
        device
    )

    model = NIRMANMultiViewResNet(
        num_classes=15,
        pretrained=True,
        freeze_backbone=False,
    ).to(device)

    # --------------------------------------------------------
    # Count parameters
    # --------------------------------------------------------

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(
        "Total parameters:",
        f"{total_parameters:,}"
    )

    print(
        "Trainable parameters:",
        f"{trainable_parameters:,}"
    )

    # --------------------------------------------------------
    # Dummy input
    # --------------------------------------------------------

    dummy = torch.randn(
        2,
        12,
        3,
        224,
        224,
        device=device
    )

    print(
        "Input shape:",
        dummy.shape
    )

    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    with torch.no_grad():

        output = model(
            dummy
        )

    print(
        "Output shape:",
        output.shape
    )

    print("=" * 60)

    assert output.shape == (
        2,
        15
    )

    print(
        "✓ MULTIVIEW MODEL TEST PASSED"
    )

    print("=" * 60)