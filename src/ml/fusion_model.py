import torch
import torch.nn as nn


class NIRMANFusionModel(nn.Module):
    """
    NIRMAN multimodal feature-fusion classifier.

    Inputs:
        point_features  : [B, 256]
        visual_features : [B, 1024]

    Architecture:
        256-D geometry
             +
        1024-D visual
             ↓
        independent projections
             ↓
        256-D + 256-D
             ↓
        512-D fused representation
             ↓
        15-class classifier
    """

    def __init__(
        self,
        point_feature_dim=256,
        visual_feature_dim=1024,
        num_classes=15,
        hidden_dim=256,
        dropout=0.30,
    ):
        super().__init__()

        self.point_feature_dim = point_feature_dim
        self.visual_feature_dim = visual_feature_dim
        self.num_classes = num_classes

        # ====================================================
        # 3D GEOMETRY BRANCH
        # ====================================================

        self.point_projection = nn.Sequential(
            nn.Linear(
                point_feature_dim,
                hidden_dim
            ),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # ====================================================
        # VISUAL BRANCH
        # ====================================================

        self.visual_projection = nn.Sequential(
            nn.Linear(
                visual_feature_dim,
                hidden_dim
            ),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # ====================================================
        # MULTIMODAL FUSION
        # ====================================================

        self.fusion = nn.Sequential(
            nn.Linear(
                hidden_dim * 2,
                hidden_dim
            ),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(
                hidden_dim,
                hidden_dim // 2
            ),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # ====================================================
        # FINAL CLASSIFIER
        # ====================================================

        self.classifier = nn.Linear(
            hidden_dim // 2,
            num_classes
        )

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(
        self,
        point_features,
        visual_features,
    ):

        # 3D representation
        point_embedding = (
            self.point_projection(
                point_features
            )
        )

        # Visual representation
        visual_embedding = (
            self.visual_projection(
                visual_features
            )
        )

        # Concatenate modalities
        combined = torch.cat(
            [
                point_embedding,
                visual_embedding,
            ],
            dim=1
        )

        # Learn cross-modal representation
        fused = self.fusion(
            combined
        )

        # Final IFC classification
        logits = self.classifier(
            fused
        )

        return logits

    # ========================================================
    # FEATURE EXTRACTION
    # ========================================================

    def extract_fused_features(
        self,
        point_features,
        visual_features,
    ):

        point_embedding = (
            self.point_projection(
                point_features
            )
        )

        visual_embedding = (
            self.visual_projection(
                visual_features
            )
        )

        combined = torch.cat(
            [
                point_embedding,
                visual_embedding,
            ],
            dim=1
        )

        return self.fusion(
            combined
        )


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("NIRMAN FUSION MODEL TEST")
    print("=" * 60)

    batch_size = 4

    point_dim = 256

    visual_dim = 1024

    num_classes = 15

    model = NIRMANFusionModel(
        point_feature_dim=point_dim,
        visual_feature_dim=visual_dim,
        num_classes=num_classes,
    )

    point_features = torch.randn(
        batch_size,
        point_dim
    )

    visual_features = torch.randn(
        batch_size,
        visual_dim
    )

    output = model(
        point_features,
        visual_features
    )

    fused = model.extract_fused_features(
        point_features,
        visual_features
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        "Point feature shape:",
        point_features.shape
    )

    print(
        "Visual feature shape:",
        visual_features.shape
    )

    print(
        "Fused feature shape:",
        fused.shape
    )

    print(
        "Output shape:",
        output.shape
    )

    print(
        "Parameters:",
        f"{parameters:,}"
    )

    assert point_features.shape == (
        batch_size,
        256
    )

    assert visual_features.shape == (
        batch_size,
        1024
    )

    assert fused.shape == (
        batch_size,
        128
    )

    assert output.shape == (
        batch_size,
        15
    )

    print("=" * 60)
    print("✓ FUSION MODEL TEST PASSED")
    print("=" * 60)