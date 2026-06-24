"""
Standard autoregressive sampling from a trained protein-gpt checkpoint.

WHAT IT DOES:
    Loads a saved GPTTransformer checkpoint and generates new protein sequences
    by sampling autoregressively from the model's learned distribution.
    After generation, it also computes the log-likelihood of every generated
    sequence under the same model, providing a quality score.
    Results are saved as a FASTA file, a CSV spreadsheet, and a plain-text
    run log.

ALGORITHM:
    1. Build vocabulary (20 AAs + BOS/EOS + PAD) — must match training vocab.
    2. Load model weights from the checkpoint.
    3. Sampling loop (batched):
         a. Initialise each sequence in the batch with the BOS token.
         b. For each autoregressive step:
              - Forward pass → logits at last position.
              - Apply temperature scaling and optional top-k truncation.
              - Softmax → sample one token per batch element.
              - Mark sequences that produced EOS/PAD as finished.
              - Early-exit when all batch elements are finished.
         c. Decode token IDs back to amino acid strings.
    4. Log-likelihood scoring (batched):
         a. Re-encode each generated sequence as BOS + sequence + EOS.
         b. Forward pass → log-softmax → gather target token log-probs.
         c. Sum over non-PAD positions to get the total log-likelihood.
    5. Write outputs (FASTA, CSV, run_log.txt).

CALLED VIA:
    protein-gpt sample -json sample_config.json
"""

from __future__ import annotations

import csv
import datetime
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .model import GPTTransformer
from .train import (
    BOS_EOS_TOKEN,
    DEFAULT_ALPHABET,
    PAD_TOKEN,
    extract_model_state_dict,
    strip_module_prefix,
    validate_checkpoint_dimensions,
)

# Fields that must be present in the JSON config
_REQUIRED_FIELDS = {"n_sequences", "checkpoint", "n_embd", "n_head", "n_layer", "output_dir"}

# Default values for optional config fields
_SAMPLE_DEFAULTS: dict[str, Any] = {
    "temperature":        1.0,    # 1.0 = no scaling; <1 = sharper; >1 = flatter
    "top_k":              None,   # None = sample from full vocabulary
    "seed":               1337,
    "batch_size":         256,    # number of sequences generated in parallel
    "max_sequence_length": 261,   # maximum number of amino acids (excluding BOS/EOS)
    "block_size":         262,    # model context window size
    "mlp_ratio":          4,      # MLP expansion factor (must match the trained model)
}


def sample_from_config(config: dict[str, Any]) -> None:
    """Run a complete sampling job from a JSON configuration dictionary.

    Validates required fields, loads the model, generates sequences,
    scores them, and saves all outputs to disk.
    """
    # Validate that all required fields are present
    missing = _REQUIRED_FIELDS - set(config)
    if missing:
        sys.exit(f"Sample config is missing required fields: {', '.join(sorted(missing))}")

    # Merge defaults with user-provided values (user values take priority)
    cfg = dict(_SAMPLE_DEFAULTS)
    cfg.update(config)

    # ---- Parse config values into typed variables ----
    checkpoint_path   = Path(cfg["checkpoint"])
    output_dir        = Path(cfg["output_dir"])
    n_sequences       = int(cfg["n_sequences"])
    n_embd            = int(cfg["n_embd"])
    n_head            = int(cfg["n_head"])
    n_layer           = int(cfg["n_layer"])
    batch_size        = int(cfg["batch_size"])
    max_sequence_length = int(cfg["max_sequence_length"])
    block_size        = int(cfg["block_size"])
    temperature       = float(cfg["temperature"])
    top_k             = int(cfg["top_k"]) if cfg["top_k"] is not None else None
    seed              = int(cfg["seed"])
    mlp_ratio         = int(cfg["mlp_ratio"])

    if not checkpoint_path.is_file():
        sys.exit(f"Checkpoint not found: {checkpoint_path}")

    # ---- Build the character vocabulary (same order as training) ----
    chars      = sorted(set(DEFAULT_ALPHABET) | {BOS_EOS_TOKEN}) + [PAD_TOKEN]
    stoi       = {ch: idx for idx, ch in enumerate(chars)}   # char → int
    itos       = {idx: ch for ch, idx in stoi.items()}        # int → char
    pad_id     = stoi[PAD_TOKEN]
    bos_eos_id = stoi[BOS_EOS_TOKEN]
    vocab_size = len(chars)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Instantiate the model and load checkpoint weights ----
    model = GPTTransformer(
        vocab_size=vocab_size,
        embed_dim=n_embd,
        num_layers=n_layer,
        num_heads=n_head,
        mlp_ratio=mlp_ratio,
        dropout_p=0.0,    # no dropout during inference
        pad_id=pad_id,
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state_dict = strip_module_prefix(extract_model_state_dict(checkpoint, checkpoint_path))
    validate_checkpoint_dimensions(model, state_dict, checkpoint_path)
    model.load_state_dict(state_dict, strict=True)
    model.eval()   # switch to inference mode (disables dropout, batch norm running stats, etc.)

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Sampling {n_sequences} sequences from {checkpoint_path} on {device}...")

    # ---- Seeded random number generator for reproducibility ----
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    t_start = time.monotonic()   # start timing

    # ---- Generation loop (process in batches) ----
    sequences: list[str] = []
    for start in tqdm(range(0, n_sequences, batch_size), desc="Sampling"):
        # Clamp batch size at the number of sequences remaining
        bs = min(batch_size, n_sequences - start)
        tokens = _sample_batch(
            model, bs, max_sequence_length, block_size,
            pad_id, bos_eos_id, device, temperature, top_k, generator,
        )
        # Decode token ID tensors back into amino acid strings
        sequences.extend(_decode_tokens(tokens, bos_eos_id, pad_id, itos))

    # ---- Log-likelihood scoring ----
    print("Computing sequence likelihoods...")
    ll_results = _compute_likelihoods(
        model, sequences, stoi, pad_id, bos_eos_id, block_size, device, batch_size,
    )

    elapsed = time.monotonic() - t_start   # total wall-clock time

    # ---- Write outputs ----
    fasta_path = output_dir / "samples.fasta"
    csv_path   = output_dir / "samples.csv"

    lengths:       list[int]   = []
    log_lls:       list[float] = []
    ll_per_tokens: list[float] = []

    with (
        fasta_path.open("w", encoding="utf-8") as fasta_f,
        csv_path.open("w", newline="", encoding="utf-8") as csv_f,
    ):
        writer = csv.writer(csv_f)
        writer.writerow(["header", "sequence", "length", "log_likelihood", "log_likelihood_per_token"])

        for i, (seq, (ll, n_tokens)) in enumerate(zip(sequences, ll_results), start=1):
            length     = len(seq)
            ll_per_token = ll / n_tokens if n_tokens > 0 else float("nan")
            lengths.append(length)
            log_lls.append(ll)
            ll_per_tokens.append(ll_per_token)

            # FASTA header encodes all metadata inline
            fasta_header = (
                f"sequence_{i} length={length} "
                f"log_likelihood={ll:.6f} log_likelihood_per_token={ll_per_token:.6f}"
            )
            fasta_f.write(f">{fasta_header}\n")
            # Wrap sequence at 80 characters (standard FASTA line width)
            for pos in range(0, max(length, 1), 80):
                fasta_f.write(seq[pos : pos + 80] + "\n")
            writer.writerow([f"sequence_{i}", seq, length, f"{ll:.6f}", f"{ll_per_token:.6f}"])

    # Write a human-readable summary of the run
    _write_log(
        output_dir=output_dir,
        command="sample",
        cfg=cfg,
        device=device,
        elapsed=elapsed,
        lengths=lengths,
        log_lls=log_lls,
        ll_per_tokens=ll_per_tokens,
    )

    print(f"Saved {n_sequences} sequences to:")
    print(f"  {fasta_path}")
    print(f"  {csv_path}")


@torch.inference_mode()
def _sample_batch(
    model: GPTTransformer,
    batch_size: int,
    max_sequence_length: int,
    block_size: int,
    pad_id: int,
    bos_eos_id: int,
    device: torch.device,
    temperature: float,
    top_k: int | None,
    generator: torch.Generator,
) -> torch.Tensor:
    """Generate one batch of sequences autoregressively.

    Sequences are generated left-to-right, one token per step.
    Finished sequences (those that emitted EOS or PAD) are locked and
    subsequent positions receive PAD tokens.

    Returns:
        tokens: (batch_size, max_sequence_length + 1) tensor of token IDs,
                where column 0 is BOS and subsequent columns are generated tokens.
    """
    # Allocate token buffer; fill with PAD, then place BOS at column 0
    tokens   = torch.full(
        (batch_size, max_sequence_length + 1), pad_id, dtype=torch.long, device=device
    )
    tokens[:, 0] = bos_eos_id   # all sequences start with BOS

    # Boolean mask: True = this sequence has already finished
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for step in range(max_sequence_length):
        end   = step + 1            # the column we want to predict (1-indexed)
        start = max(0, end - block_size)    # sliding window: only keep the last block_size tokens

        # Forward pass on the context window; take logits at the final position
        logits = model(tokens[:, start:end])["logits"][:, -1, :]

        # Temperature scaling: lower temperature → more concentrated distribution
        if temperature != 1.0:
            logits = logits / temperature

        # Top-k truncation: zero probability for all tokens outside the top k
        if top_k is not None:
            values, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
            logits = logits.masked_fill(logits < values[:, [-1]], -float("inf"))

        # For already-finished sequences, force sampling of PAD (no-op continuation)
        if finished.any():
            logits = logits.clone()           # avoid in-place modification of a leaf
            logits[finished, :] = -float("inf")  # mask out all tokens
            logits[finished, pad_id] = 0.0    # only PAD has nonzero logit

        # Sample one token per sequence from the resulting probability distribution
        probs       = F.softmax(logits, dim=-1)
        next_tokens = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(1)

        # Write the new tokens into the buffer
        tokens[:, step + 1] = next_tokens

        # Update finished mask: EOS or PAD terminates a sequence
        finished = finished | (next_tokens == bos_eos_id) | (next_tokens == pad_id)

        if finished.all():
            break   # all sequences finished early → stop generating

    return tokens


def _decode_tokens(
    tokens: torch.Tensor, bos_eos_id: int, pad_id: int, itos: dict[int, str]
) -> list[str]:
    """Convert a batch of token ID tensors into amino acid strings.

    Strips the leading BOS token (column 0) and stops at the first EOS or PAD.

    Args:
        tokens:    (B, L) tensor of token IDs (column 0 is BOS).
        bos_eos_id: token index for the newline BOS/EOS character.
        pad_id:    token index for the PAD character.
        itos:      integer-to-character mapping.

    Returns:
        List of B decoded amino acid strings (BOS/EOS/PAD stripped).
    """
    sequences: list[str] = []
    for row in tokens.cpu().tolist():
        chars: list[str] = []
        for token in row[1:]:          # skip column 0 (BOS)
            if token in (bos_eos_id, pad_id):
                break                  # stop at first EOS or PAD
            chars.append(itos[token])  # convert ID to amino acid character
        sequences.append("".join(chars))
    return sequences


@torch.inference_mode()
def _compute_likelihoods(
    model: GPTTransformer,
    sequences: list[str],
    stoi: dict[str, int],
    pad_id: int,
    bos_eos_id: int,
    block_size: int,
    device: torch.device,
    batch_size: int,
) -> list[tuple[float, int]]:
    """Return (total_log_likelihood, n_scored_tokens) for each sequence.

    Scores the amino acid tokens AND the final EOS token; PAD tokens are excluded.

    Algorithm per batch:
        1. Encode each sequence as [BOS, aa_1, ..., aa_N, EOS], zero-padded.
        2. x = input[:-1], y = input[1:]  (next-token prediction format).
        3. Forward pass → log-softmax → gather log-prob of the target token.
        4. Zero out log-probs at PAD positions using a boolean mask.
        5. Sum to get total log-likelihood and count scored tokens.

    Returns:
        List of (log_likelihood, n_tokens) tuples, one per sequence.
    """
    results: list[tuple[float, int]] = []
    max_len = block_size + 1   # maximum token buffer length (BOS + sequence + EOS + possible PAD)

    for start in tqdm(range(0, len(sequences), batch_size), desc="Likelihoods"):
        batch_seqs = sequences[start : start + batch_size]
        bs = len(batch_seqs)

        # Initialise token buffer with PAD
        input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)

        for i, seq in enumerate(batch_seqs):
            # Encode: BOS + amino acids + EOS; truncate if necessary
            encoded = [bos_eos_id] + [stoi[ch] for ch in seq if ch in stoi] + [bos_eos_id]
            encoded = encoded[:max_len]
            input_ids[i, : len(encoded)] = torch.tensor(encoded, dtype=torch.long, device=device)

        x = input_ids[:, :-1]   # input to model: all tokens except the last
        y = input_ids[:, 1:]    # targets:        all tokens except the first (shifted by 1)

        # Compute log-softmax over the vocabulary for every position
        logits    = model(x)["logits"]
        log_probs = F.log_softmax(logits, dim=-1)   # (B, T, vocab_size)

        # Gather the log-prob assigned to each actual target token
        target_log_probs = log_probs.gather(2, y.unsqueeze(-1)).squeeze(-1)   # (B, T)

        # Mask out PAD positions (they should not contribute to the likelihood)
        mask  = (y != pad_id)                                    # True where token is real
        seq_ll    = (target_log_probs * mask.float()).sum(dim=-1) # sum per sequence
        n_tokens  = mask.sum(dim=-1)                              # number of scored tokens

        for ll, n in zip(seq_ll.cpu().tolist(), n_tokens.cpu().tolist()):
            results.append((ll, int(n)))

    return results


def _write_log(
    output_dir: Path,
    command: str,
    cfg: dict,
    device: torch.device,
    elapsed: float,
    lengths: list[int],
    log_lls: list[float],
    ll_per_tokens: list[float],
    extra_lines: list[str] | None = None,
) -> None:
    """Write a human-readable run summary to output_dir/run_log.txt.

    Includes configuration, timing, and summary statistics (mean, std, min, max)
    for sequence length and log-likelihood metrics.
    """
    import statistics as _stats

    n         = len(lengths)
    seq_per_s = n / elapsed if elapsed > 0 else float("nan")

    def _fmt(vals: list[float]) -> str:
        """Format a list of floats as 'mean= std= min= max='."""
        if not vals:
            return "n/a"
        return (
            f"mean={_stats.mean(vals):.4f}  "
            f"std={(_stats.pstdev(vals) if len(vals) > 1 else 0.0):.4f}  "
            f"min={min(vals):.4f}  "
            f"max={max(vals):.4f}"
        )

    lines = [
        f"=== protein-gpt {command} ===",
        f"Date:       {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Device:     {device}",
        "",
        "--- Config ---",
        f"Checkpoint:            {cfg.get('checkpoint', 'n/a')}",
        f"n_sequences:           {cfg.get('n_sequences', n)}",
        f"batch_size:            {cfg.get('batch_size', 'n/a')}",
        f"seed:                  {cfg.get('seed', 'n/a')}",
        f"temperature:           {cfg.get('temperature', 'n/a')}",
        f"top_k:                 {cfg.get('top_k', 'n/a')}",
        f"max_sequence_length:   {cfg.get('max_sequence_length', 'n/a')}",
        "",
        "--- Results ---",
        f"Sequences generated:   {n}",
        f"Elapsed:               {elapsed:.1f}s  ({seq_per_s:.2f} seq/s)",
        "",
        "--- Sequence statistics ---",
        f"length:                    {_fmt([float(l) for l in lengths])}",
        f"log_likelihood:            {_fmt(log_lls)}",
        f"log_likelihood_per_token:  {_fmt(ll_per_tokens)}",
    ]
    if extra_lines:
        lines += [""] + extra_lines   # append any caller-provided extra lines

    (output_dir / "run_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
