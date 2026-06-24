"""
Decoder-only Transformer for autoregressive protein sequence modeling.

WHAT IT DOES:
    Defines the GPT-style neural network architecture used to learn and generate
    protein sequences one amino acid at a time (character-level language model).
    The model reads a partial sequence and predicts the probability distribution
    over the next token (amino acid character).

ALGORITHM:
    1. Token Embedding: each amino acid character is mapped to a dense vector.
    2. Rotary Positional Encoding (RoPE): position information is injected into
       query and key vectors inside attention — no learnable position embeddings.
    3. N × Transformer Layers (decoder-only, causal):
         a. Pre-LayerNorm: normalize input before attention.
         b. Causal Multi-Head Self-Attention: each token attends only to itself
            and previous tokens (enforces left-to-right autoregressive order).
         c. Residual connection: add attention output back to input.
         d. Pre-LayerNorm: normalize before MLP.
         e. Feed-Forward MLP (GELU, 4× expansion): per-position non-linear transform.
         f. Residual connection: add MLP output back.
    4. Final LayerNorm on the hidden state.
    5. Linear unembedding: project hidden state → logits over vocabulary.
    6. Loss (optional): cross-entropy between logits and next-token targets,
       ignoring padding positions.

GENERATION:
    Autoregressively sample one token at a time using temperature scaling and
    optional top-k truncation, stopping when EOS is produced or the max length
    is reached.

DESIGN CHOICES vs GPT-2:
    - Rotary embeddings instead of learned absolute positional embeddings.
    - PyTorch scaled_dot_product_attention (Flash-Attention-compatible).
    - Pre-norm (LayerNorm before attention/MLP), not post-norm.
    - No biases on Q, K, V, or output projections.
    - GELU activations.
"""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Rotary Positional Embedding helpers
# ---------------------------------------------------------------------------

def rotate_half(x):
    """Rotate the last embedding dimension by half for RoPE application.

    Splits the last dimension into two halves [x1, x2] and returns [-x2, x1].
    This rotation is the core of the RoPE complex-multiplication trick.
    """
    x1, x2 = x.chunk(2, dim=-1)          # split head_dim into two equal halves
    return torch.cat((-x2, x1), dim=-1)  # concatenate after negating the second half


def apply_rotary_pos_emb(x, cos, sin):
    """Apply pre-computed rotary cosine/sine tables to a query or key tensor.

    RoPE formula: x_rotated = x * cos + rotate_half(x) * sin
    This encodes absolute position into Q and K so that their dot product
    depends only on the *relative* position between tokens.

    Args:
        x:   (B, n_head, T, head_dim) query or key tensor.
        cos: (1, 1, T_max, head_dim)  cosine table for the sequence.
        sin: (1, 1, T_max, head_dim)  sine table for the sequence.
    """
    # Trim tables to match the actual sequence length in x
    cos = cos[:, :, : x.shape[-2], :]
    sin = sin[:, :, : x.shape[-2], :]
    # Apply the rotation: element-wise multiply then add the rotated component
    return (x * cos) + (rotate_half(x) * sin)


class RotaryEmbedding(torch.nn.Module):
    """Cache and apply rotary positional embeddings for a single attention head.

    Builds frequency tables (cos, sin) on first use and re-uses them for all
    forward passes with the same or shorter sequence length. Tables are
    re-built if the sequence grows longer or moves to a different device.
    """

    def __init__(self, dim: int):
        """
        Args:
            dim: head_dim (= n_embd // n_head). Must be even.
        """
        super().__init__()
        # inv_freq[i] = 1 / 10000^(2i / dim)  — logarithmically spaced frequencies
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        # Register as a buffer so it moves to the correct device with .to() / .cuda()
        self.register_buffer("inv_freq", inv_freq)
        # Cached table length; 0 means cache is empty
        self._seq_len_cached = 0
        self._cos_cached = None
        self._sin_cached = None

    def _update_cos_sin_tables(self, x: torch.Tensor, seq_dimension: int = -2):
        """Rebuild the cos/sin cache if the sequence length or device changed."""
        seq_len = x.shape[seq_dimension]
        # Only rebuild when necessary (longer sequence, wrong device, or leaving inference mode)
        if (
            seq_len > self._seq_len_cached
            or self._cos_cached.device != x.device
            or (self.training and self._cos_cached.is_inference())
        ):
            self._seq_len_cached = seq_len
            # Position indices [0, 1, ..., seq_len-1] cast to the same type as inv_freq
            t = torch.arange(x.shape[seq_dimension], device=x.device).type_as(self.inv_freq)
            # Outer product: freqs[pos, i] = pos * inv_freq[i]  shape (seq_len, dim//2)
            freqs = torch.outer(t, self.inv_freq)
            # Concatenate to get full head_dim coverage: [freqs, freqs]  shape (seq_len, dim)
            emb = torch.cat((freqs, freqs), dim=-1).to(x.device)
            # Add batch and head broadcast dims: (1, 1, seq_len, dim)
            self._cos_cached = emb.cos()[None, None, :, :]
            self._sin_cached = emb.sin()[None, None, :, :]
        return self._cos_cached, self._sin_cached

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to query and key tensors.

        Args:
            q: (B, n_head, T, head_dim)
            k: (B, n_head, T, head_dim)

        Returns:
            (q_rotated, k_rotated) — same shapes as inputs.
        """
        # Update cache based on key sequence length (key can be longer with cross-attn)
        self._cos_cached, self._sin_cached = self._update_cos_sin_tables(k, seq_dimension=-2)
        return (
            apply_rotary_pos_emb(q, self._cos_cached, self._sin_cached),  # rotate queries
            apply_rotary_pos_emb(k, self._cos_cached, self._sin_cached),  # rotate keys
        )


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """Multi-head causal self-attention with rotary positional embeddings.

    Each token can only attend to earlier tokens (is_causal=True), which is
    required for autoregressive left-to-right generation.
    """

    def __init__(self, n_embd: int, n_head: int, dropout_p: float = 0.1, is_causal: bool = True):
        """
        Args:
            n_embd:    Total embedding dimension (must be divisible by n_head).
            n_head:    Number of parallel attention heads.
            dropout_p: Dropout probability applied during attention (training only).
            is_causal: If True, apply a causal mask (standard for autoregressive models).
        """
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = n_head
        self.head_dim = n_embd // n_head        # dimensionality per head

        # Separate linear projections for query, key, value, and output (no bias)
        self.q_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.k_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.v_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.o_proj = nn.Linear(n_embd, n_embd, bias=False)  # merges all heads

        self.rotary    = RotaryEmbedding(self.head_dim)  # RoPE applied to Q and K
        self.dropout_p = dropout_p
        self.is_causal = is_causal

    def forward(
        self,
        x: torch.Tensor,
        kv: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Compute multi-head attention.

        Args:
            x:        (B, T, C) input token embeddings.
            kv:       Optional cross-attention context (None → self-attention).
            mask:     Optional attention mask (ignored when is_causal=True).
            past_kv:  KV cache from previous steps (not implemented).
            use_cache: Whether to return updated KV cache (not implemented).

        Returns:
            (output, new_kv) where output is (B, T, C) and new_kv is None
            (KV caching is not implemented in this version).
        """
        # KV caching is declared but not implemented — raise early to avoid silent errors
        if past_kv is not None or use_cache is True:
            raise NotImplementedError("KV caching is not implemented")

        B, T, C = x.size()  # batch size, sequence length, embedding dim

        # Dropout is only applied during training; 0 during eval/inference
        dropout_p = self.dropout_p if self.training else 0.0

        # When using causal masking, PyTorch generates the mask internally → ignore user mask
        if self.is_causal and mask is not None:
            mask = None

        # Project input to queries: (B, T, C) → (B, n_head, T, head_dim)
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if kv is None:
            # Self-attention: K and V also come from x
            k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        else:
            # Cross-attention: K and V come from external context (kv may have a different length)
            k = self.k_proj(kv).view(B, -1, self.n_head, self.head_dim).transpose(1, 2)
            v = self.v_proj(kv).view(B, -1, self.n_head, self.head_dim).transpose(1, 2)

        # Apply rotary embeddings to inject position information into Q and K
        q, k = self.rotary(q, k)

        # Append past KV cache if provided (for incremental decoding, currently unused)
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        # Scaled dot-product attention (fused kernel, compatible with Flash Attention)
        output = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=dropout_p, is_causal=self.is_causal
        )

        # Merge heads: (B, n_head, T, head_dim) → (B, T, C)
        output = output.transpose(1, 2).reshape(B, T, C)

        # Final linear projection to mix head outputs
        output = self.o_proj(output)

        new_kv = (k, v) if use_cache else None  # return KV cache if requested
        return output, new_kv


# ---------------------------------------------------------------------------
# Feed-Forward Network
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """Position-wise two-layer feed-forward network used in each Transformer block.

    Applies an up-projection (×mlp_ratio expansion), GELU activation, dropout,
    and a down-projection back to the original embedding dimension.
    """

    def __init__(self, embed_dim: int, dropout_p: float = 0.1, mlp_ratio: int = 4):
        """
        Args:
            embed_dim:  Input and output dimension (= n_embd).
            dropout_p:  Dropout rate after activation.
            mlp_ratio:  Hidden layer is mlp_ratio × embed_dim (default 4 → 4× expansion).
        """
        super().__init__()
        upscale_dim = embed_dim * mlp_ratio          # intermediate dimension (typically 4×)
        self.up_proj   = nn.Linear(embed_dim, upscale_dim)   # expand to wider space
        self.down_proj = nn.Linear(upscale_dim, embed_dim)   # project back down
        self.act       = nn.GELU()                            # smooth non-linearity
        self.dropout   = nn.Dropout(dropout_p)               # regularisation

    def forward(self, x: torch.Tensor):
        """Apply: up_proj → GELU → dropout → down_proj."""
        x = self.dropout(self.act(self.up_proj(x)))  # expand, activate, regularise
        x = self.down_proj(x)                         # compress back to embed_dim
        return x


# ---------------------------------------------------------------------------
# Single Transformer Layer
# ---------------------------------------------------------------------------

class TransformerLayer(nn.Module):
    """One pre-norm Transformer decoder block: attention + MLP, both with residual connections."""

    def __init__(self, embed_dim, num_heads, dropout_p, mlp_ratio, is_causal=True):
        super().__init__()
        self.ln1  = nn.LayerNorm(embed_dim)                                    # norm before attention
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout_p, is_causal)  # attention block
        self.ln2  = nn.LayerNorm(embed_dim)                                    # norm before MLP
        self.mlp  = MLP(embed_dim, dropout_p, mlp_ratio)                      # feed-forward block

    def forward(
        self,
        x: torch.Tensor,
        kv: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ):
        """Apply one Transformer layer with pre-norm and residual connections.

        Returns:
            (x_updated, new_kv) — updated hidden state and optional KV cache.
        """
        # Pre-norm → attention → residual: x = x + Attention(LayerNorm(x))
        x_att, new_kv = self.attn(
            self.ln1(x), kv=kv, mask=mask, past_kv=past_kv, use_cache=use_cache
        )
        x = x + x_att  # residual connection around attention

        # Pre-norm → MLP → residual: x = x + MLP(LayerNorm(x))
        x = x + self.mlp(self.ln2(x))  # residual connection around MLP
        return x, new_kv


# ---------------------------------------------------------------------------
# Full GPT-style Transformer
# ---------------------------------------------------------------------------

class GPTTransformer(nn.Module):
    """Autoregressive Transformer for character-level protein sequence modeling.

    Stacks N TransformerLayers on top of a token embedding table. At inference
    time the model generates one amino acid at a time; during training it
    computes the average next-token cross-entropy loss over a batch.
    """

    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, dropout_p, mlp_ratio, pad_id):
        """
        Args:
            vocab_size: Number of distinct tokens (amino acids + BOS/EOS + PAD).
            embed_dim:  Hidden state width (n_embd).
            num_heads:  Number of attention heads per layer.
            num_layers: Number of stacked Transformer layers.
            dropout_p:  Dropout rate used in attention and MLP.
            mlp_ratio:  MLP expansion factor (typically 4).
            pad_id:     Token index for the PAD character — ignored in the loss.
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim  = embed_dim
        self.num_heads  = num_heads
        self.num_layers = num_layers
        self.pad_id     = pad_id

        # Token embedding table: maps each token index to a dense vector of size embed_dim
        self.token_emb = nn.Embedding(vocab_size, embed_dim)

        # Stack of N decoder-only Transformer layers
        self.layers = nn.ModuleList(
            [
                TransformerLayer(embed_dim, num_heads, dropout_p, mlp_ratio, is_causal=True)
                for _ in range(num_layers)
            ]
        )

        # Final layer normalisation applied to the output of the last Transformer layer
        self.ln = nn.LayerNorm(embed_dim)

        # Linear projection from hidden dimension to vocabulary size (no bias → weight tying-friendly)
        self.unembed = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.LongTensor,
        targets: torch.LongTensor | None = None,
        past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> dict[str, Any]:
        """Run a forward pass: embed → layers → norm → logits → optional loss.

        Args:
            input_ids: (B, T) token indices.
            targets:   (B, T) next-token ground truth indices (optional).
            past_kv:   Per-layer KV caches (not implemented; pass None).
            use_cache: Whether to return updated KV caches (not implemented).

        Returns:
            dict with keys:
                "logits"   — (B, T, vocab_size) raw unnormalised scores.
                "loss"     — scalar cross-entropy loss if targets were given, else None.
                "past_kv"  — list of updated KV caches, or None when use_cache=False.
        """
        # Initialise per-layer past KV to None if not provided
        if past_kv is None:
            past_kv = [None] * self.num_layers

        # Embed token indices into dense vectors: (B, T) → (B, T, embed_dim)
        x = self.token_emb(input_ids)

        # Pass the hidden state through each Transformer layer in sequence
        for i, layer in enumerate(self.layers):
            x, past_kv[i] = layer(x, past_kv=past_kv[i], use_cache=use_cache)

        # Apply final layer normalisation
        x = self.ln(x)

        # Project to vocabulary: (B, T, embed_dim) → (B, T, vocab_size)
        logits = self.unembed(x)

        loss = None
        if targets is not None:
            # Flatten batch and sequence dims, then compute cross-entropy
            # ignore_index=pad_id: padding positions do not contribute to the loss
            loss = F.cross_entropy(
                logits.view(-1, self.vocab_size),  # (B*T, vocab_size)
                targets.view(-1),                  # (B*T,)
                ignore_index=self.pad_id,
            )

        # Discard KV cache references if caching was not requested
        if not use_cache:
            past_kv = None

        return {"logits": logits, "loss": loss, "past_kv": past_kv}

    @torch.inference_mode()
    def generate(
        self,
        x: torch.LongTensor,
        max_new_tokens: int,
        eos_id: int | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.LongTensor:
        """Autoregressively generate up to max_new_tokens tokens.

        Algorithm:
          For each new position:
            1. Run a forward pass on the current sequence.
            2. Extract logits at the last position and scale by temperature.
            3. (Optional) Zero out all tokens outside the top-k most likely ones.
            4. Softmax → sample one token per batch element.
            5. If EOS was produced, that sequence is marked finished and future
               tokens are forced to PAD.
            6. Append the sampled token and continue until all sequences are
               finished or max_new_tokens is reached.

        Args:
            x:              (B, T_start) prompt token IDs.
            max_new_tokens: Maximum number of tokens to append.
            eos_id:         Token index that signals end-of-sequence (optional).
            temperature:    Sampling temperature (1.0 = unmodified, <1 = sharper).
            top_k:          If set, restrict sampling to the top-k logits.
            generator:      Optional torch.Generator for reproducibility.

        Returns:
            (B, T_start + new_length) tensor of token IDs.
        """
        B = x.shape[0]  # batch size

        # Track which sequences have already emitted EOS (only needed when eos_id is set)
        mask_completed = (
            torch.zeros(B, dtype=torch.bool, device=x.device) if eos_id is not None else None
        )

        for _ in range(max_new_tokens):
            # Forward pass on the full current sequence (no KV caching)
            output = self.forward(x, past_kv=None, use_cache=False)

            # Take logits only at the last time step and apply temperature scaling
            logits = output["logits"][:, -1, :] / temperature

            if top_k is not None:
                # Find the k-th largest logit per batch element and mask everything below it
                topk_vals, _ = torch.topk(logits, top_k)
                logits[logits < topk_vals[:, [-1]]] = -float("inf")

            if eos_id is not None and mask_completed.any():
                # Force already-finished sequences to only sample PAD
                logits[mask_completed, :] = -float("inf")
                logits[mask_completed, self.pad_id] = 0.0

            # Convert logits to probabilities and draw one sample per batch element
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1, generator=generator)  # (B, 1)

            if eos_id is not None:
                # Update finished mask: any sequence that just emitted EOS is now done
                mask_completed = mask_completed | (next_token.squeeze(-1) == eos_id)
                if mask_completed.all():
                    # Early exit once every sequence in the batch has finished
                    break

            # Concatenate the new token to the running sequence
            x = torch.cat((x, next_token), dim=1)

        return x
