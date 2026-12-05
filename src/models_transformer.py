import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGTemporalPatchTokenizer(nn.Module):
    """
    Converts multichannel 1-second iEEG X in R^{B x C x T} into L=25 temporal tokens
    of dimension d (each token represents a non-overlapping 40 ms neural state window).
    """
    def __init__(self, in_channels: int, seq_len: int, d_model: int = 64, num_tokens: int = 25, dropout: float = 0.1):
        super().__init__()
        if seq_len % num_tokens != 0:
            raise ValueError(f"seq_len ({seq_len}) must be divisible by num_tokens ({num_tokens}).")
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.d_model = d_model
        self.num_tokens = num_tokens
        self.patch_size = seq_len // num_tokens  # 16 samples @ 400Hz, 200 samples @ 5000Hz (40 ms)

        sub_stride = 4 if seq_len == 400 else 25
        sub_kernel = 7 if seq_len == 400 else 31
        sub_pad = sub_kernel // 2
        reduced_patch = self.patch_size // sub_stride  # 4 @ 400Hz, 8 @ 5000Hz

        self.local_temporal = nn.Sequential(
            nn.Conv1d(
                in_channels,
                in_channels,
                kernel_size=sub_kernel,
                stride=sub_stride,
                padding=sub_pad,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm1d(in_channels),
            nn.GELU(),
        )
        self.patch_proj = nn.Sequential(
            nn.Conv1d(
                in_channels,
                d_model,
                kernel_size=reduced_patch,
                stride=reduced_patch,
                padding=0,
                bias=True,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        h_local = self.local_temporal(x)         # (B, C, T / sub_stride)
        h_patch = self.patch_proj(h_local)       # (B, d_model, L)
        tokens = h_patch.transpose(1, 2)         # (B, L, d_model)
        tokens = self.norm(tokens)
        intermediates = {
            "local_temporal": tuple(h_local.shape),
            "patch_proj": tuple(h_patch.shape),
            "tokens_before_cls": tuple(tokens.shape),
        }
        return tokens, intermediates


class CustomMultiHeadSelfAttention(nn.Module):
    """
    From-scratch Multi-Head Self-Attention (Vaswani et al., 2017).
    Explicitly implements Q, K, V projections, head splitting/merging,
    scaled dot-product attention, softmax, attention dropout, and output projection.
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        B, L, D = x.shape
        q = self.w_q(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)
        k = self.w_k(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)
        v = self.w_v(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn_weights = F.softmax(scores, dim=-1)
        attn_dropped = self.attn_dropout(attn_weights)

        context = torch.matmul(attn_dropped, v)
        merged = context.transpose(1, 2).contiguous().view(B, L, D)
        out = self.proj_dropout(self.w_o(merged))

        shapes = {
            "Q_K_V": tuple(q.shape),
            "attn_scores": tuple(scores.shape),
            "merged_heads": tuple(merged.shape),
        }
        return out, attn_weights, shapes


class CustomTransformerEncoderBlock(nn.Module):
    """Pre-LayerNorm Transformer Encoder block with custom MHSA and 4d GELU FFN."""
    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.mhsa = CustomMultiHeadSelfAttention(d_model, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        attn_out, attn_weights, shapes = self.mhsa(self.norm1(x))
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights, shapes


class EEGTransformerClassifier(nn.Module):
    """Subject-specific EEG Transformer with custom MHSA encoder and [CLS] classifier."""
    def __init__(
        self,
        in_channels: int,
        seq_len: int,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        num_tokens: int = 25,
        dropout: float = 0.1,
        use_pos_embed: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.num_tokens = num_tokens
        self.dropout_p = dropout
        self.use_pos_embed = use_pos_embed

        self.tokenizer = EEGTemporalPatchTokenizer(
            in_channels=in_channels,
            seq_len=seq_len,
            d_model=d_model,
            num_tokens=num_tokens,
            dropout=dropout,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        if use_pos_embed:
            self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens + 1, d_model))
            nn.init.normal_(self.pos_embed, std=0.02)
        else:
            self.register_parameter("pos_embed", None)

        self.embed_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            CustomTransformerEncoderBlock(
                d_model=d_model,
                num_heads=num_heads,
                ffn_dim=4 * d_model,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, 1)

    def forward_with_details(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor], dict]:
        B = x.shape[0]
        tokens, tok_shapes = self.tokenizer(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls_tokens, tokens], dim=1)

        if self.use_pos_embed and self.pos_embed is not None:
            seq = seq + self.pos_embed
        seq = self.embed_dropout(seq)

        attn_maps = []
        mhsa_shapes = {}
        for blk in self.blocks:
            seq, attn_w, mhsa_shapes = blk(seq)
            attn_maps.append(attn_w)

        seq = self.final_norm(seq)
        cls_pooled = seq[:, 0, :]
        logits = self.classifier(cls_pooled).squeeze(-1)

        shape_info = {
            "input": tuple(x.shape),
            **tok_shapes,
            "seq_with_cls_pos": tuple(seq.shape),
            **mhsa_shapes,
            "encoder_output": tuple(seq.shape),
            "cls_pooled": tuple(cls_pooled.shape),
            "logits": tuple(logits.shape),
        }
        return logits, attn_maps, shape_info

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_with_details(x)
        return logits