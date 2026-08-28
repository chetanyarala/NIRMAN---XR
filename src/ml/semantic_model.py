import torch
import torch.nn as nn


class SemanticEncoder(nn.Module):
    """
    NIRMAN semantic encoder.

    Input:
        token_ids: [B, L]

    Output:
        semantic_features: [B, 256]
    """

    def __init__(
        self,
        vocab_size=512,
        embedding_dim=128,
        hidden_dim=128,
        output_dim=256,
        num_layers=2,
        dropout=0.25,
        pad_idx=0,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx,
        )

        self.encoder = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Bidirectional LSTM:
        # hidden_dim * 2
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

        self.projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, token_ids, attention_mask=None):

        # --------------------------------------------------
        # Embedding
        # --------------------------------------------------

        x = self.embedding(token_ids)

        # x:
        # [B, L, embedding_dim]

        # --------------------------------------------------
        # Sequence encoder
        # --------------------------------------------------

        x, _ = self.encoder(x)

        # x:
        # [B, L, hidden_dim * 2]

        # --------------------------------------------------
        # Attention
        # --------------------------------------------------

        scores = self.attention(x)

        # [B, L, 1]

        scores = scores.squeeze(-1)

        # [B, L]

        if attention_mask is not None:

            scores = scores.masked_fill(
                attention_mask == 0,
                -1e9,
            )

        weights = torch.softmax(
            scores,
            dim=1,
        )

        # --------------------------------------------------
        # Weighted pooling
        # --------------------------------------------------

        pooled = torch.sum(
            x * weights.unsqueeze(-1),
            dim=1,
        )

        # [B, hidden_dim * 2]

        # --------------------------------------------------
        # Final semantic representation
        # --------------------------------------------------

        features = self.projection(
            pooled
        )

        # [B, 256]

        return features


class SemanticClassifier(nn.Module):
    """
    Semantic classification model.

    SemanticEncoder
          ↓
        256-D
          ↓
      classifier
          ↓
       15 classes
    """

    def __init__(
        self,
        vocab_size=512,
        num_classes=15,
        embedding_dim=128,
        hidden_dim=128,
        feature_dim=256,
        dropout=0.30,
    ):
        super().__init__()

        self.encoder = SemanticEncoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            output_dim=feature_dim,
            dropout=dropout,
        )

        self.classifier = nn.Sequential(

            nn.Linear(
                feature_dim,
                128,
            ),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(
                128,
                num_classes,
            ),
        )

    def forward(
        self,
        token_ids,
        attention_mask=None,
    ):

        features = self.encoder(
            token_ids,
            attention_mask,
        )

        logits = self.classifier(
            features
        )

        return logits

    def extract_features(
        self,
        token_ids,
        attention_mask=None,
    ):

        return self.encoder(
            token_ids,
            attention_mask,
        )


# ============================================================
# MODEL TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("NIRMAN SEMANTIC MODEL TEST")
    print("=" * 60)

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    print("Device:", device)

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    batch_size = 4
    sequence_length = 2048
    vocab_size = 512
    num_classes = 15

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = SemanticClassifier(
        vocab_size=vocab_size,
        num_classes=num_classes,
    ).to(device)

    # --------------------------------------------------------
    # Fake input
    # --------------------------------------------------------

    token_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(
            batch_size,
            sequence_length,
        ),
        device=device,
    )

    attention_mask = torch.ones(
        batch_size,
        sequence_length,
        device=device,
        dtype=torch.long,
    )

    # --------------------------------------------------------
    # Forward
    # --------------------------------------------------------

    with torch.no_grad():

        logits = model(
            token_ids,
            attention_mask,
        )

        features = model.extract_features(
            token_ids,
            attention_mask,
        )

    # --------------------------------------------------------
    # Parameter count
    # --------------------------------------------------------

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print()
    print(
        "Input shape:",
        token_ids.shape,
    )

    print(
        "Semantic feature shape:",
        features.shape,
    )

    print(
        "Output shape:",
        logits.shape,
    )

    print(
        "Parameters:",
        f"{parameters:,}",
    )

    print(
        "Trainable parameters:",
        f"{trainable:,}",
    )

    # --------------------------------------------------------
    # Assertions
    # --------------------------------------------------------

    assert features.shape == (
        batch_size,
        256,
    )

    assert logits.shape == (
        batch_size,
        num_classes,
    )

    print()
    print("=" * 60)
    print("✓ SEMANTIC MODEL TEST PASSED")
    print("=" * 60)