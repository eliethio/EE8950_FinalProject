import torch
import torch.nn as nn


class TemporalCNNBaseline(nn.Module):
    """
    Compact 3-block 1D Temporal CNN baseline for subject-specific iEEG seizure detection.
    Adapts initial stem stride for 400 Hz (T=400) vs 5000 Hz (T=5000) so downstream
    temporal receptive fields align across sampling rates.
    """
    def __init__(self, in_channels: int, seq_len: int, base_width: int = 32, dropout: float = 0.1):
        super().__init__()
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.base_width = base_width
        self.dropout_p = dropout

        if seq_len == 5000:
            stem_kernel, stem_stride, stem_pad = 15, 5, 7
        elif seq_len == 400:
            stem_kernel, stem_stride, stem_pad = 7, 1, 3
        else:
            raise ValueError(f"Unsupported seq_len={seq_len}; expected 400 or 5000.")

        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels, base_width, kernel_size=stem_kernel, stride=stem_stride, padding=stem_pad, bias=False),
            nn.BatchNorm1d(base_width),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(base_width, base_width * 2, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(base_width * 2),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(dropout),
        )
        self.block3 = nn.Sequential(
            nn.Conv1d(base_width * 2, base_width * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(base_width * 2),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(dropout),
        )
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(base_width * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.block1(x)
        h = self.block2(h)
        h = self.block3(h)
        h = self.global_pool(h).squeeze(-1)
        logits = self.classifier(h).squeeze(-1)
        return logits

    def trace_shapes(self, x: torch.Tensor) -> list:
        shapes = [("Input (B, C, T)", tuple(x.shape))]
        h1 = self.block1(x)
        shapes.append(("Block1 Conv+BN+GELU+Pool", tuple(h1.shape)))
        h2 = self.block2(h1)
        shapes.append(("Block2 Conv+BN+GELU+Pool", tuple(h2.shape)))
        h3 = self.block3(h2)
        shapes.append(("Block3 Conv+BN+GELU+Pool", tuple(h3.shape)))
        hp = self.global_pool(h3).squeeze(-1)
        shapes.append(("AdaptiveAvgPool1d(1)", tuple(hp.shape)))
        out = self.classifier(hp).squeeze(-1)
        shapes.append(("Output Logits", tuple(out.shape)))
        return shapes