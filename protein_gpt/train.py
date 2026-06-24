"""
Train a GPT-style autoregressive Transformer on protein sequences from FASTA files.

WHAT IT DOES:
    Reads protein sequences from one or more FASTA files, builds a character-level
    vocabulary over the 20 standard amino acids plus BOS/EOS and PAD tokens,
    then trains a GPTTransformer model to predict the next amino acid at each
    position.  Training loss and validation loss are logged and plotted after
    every evaluation checkpoint.  Model weights are saved periodically.

ALGORITHM:
    1. Parse FASTA files into (cluster, header, sequence) records.
    2. Build a fixed vocabulary: 20 AAs + newline (BOS/EOS) + '?' (PAD).
    3. Encode each sequence as BOS + amino-acids + EOS, zero-padded to block_size+1.
    4. Split into train / validation / validation2 datasets.
    5. Wrap datasets in infinite-loop DataLoaders for gradient steps.
    6. Instantiate GPTTransformer; optionally load a pre-trained checkpoint.
    7. Optionally compile the model with torch.compile for speed.
    8. For max_iters iterations:
         a. Sample a batch (x, y) where y = x shifted by one position.
         b. Forward pass → cross-entropy loss (PAD positions ignored).
         c. Backward pass with AMP gradient scaling.
         d. AdamW optimiser step + StepLR scheduler step.
         e. Every eval_interval iters: evaluate on validation loaders,
            append losses to history, save a checkpoint, update loss plot.
    9. Write a training log to the checkpoint directory.

PREFERRED USAGE:
    Called programmatically via train_from_config(config_dict), or from the
    command line (see _parse_args / main) with FASTA file paths and hyperparams.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import math
import random
import re
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")   # use non-interactive backend so plots work on headless servers
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from .model import GPTTransformer


# ---------------------------------------------------------------------------
# Tokenisation constants
# ---------------------------------------------------------------------------

PAD_TOKEN     = "?"        # padding character (always the last token in the vocabulary)
BOS_EOS_TOKEN = "\n"       # newline used for both beginning- and end-of-sequence
DEFAULT_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"  # the 20 standard amino acids

# ---------------------------------------------------------------------------
# Default hyperparameters (can all be overridden via JSON config or CLI args)
# ---------------------------------------------------------------------------

_DEFAULTS: dict[str, Any] = {
    "train_files":           None,          # explicit FASTA file list (takes priority over dir)
    "validation_files":      None,
    "validation2_files":     None,
    "train_dir":             Path("data"),  # directory to scan for *_train.fasta files
    "validation_dir":        Path("data"),
    "validation2_dir":       Path("data"),
    "train_clusters":        None,          # optional cluster name filter
    "validation_clusters":   None,
    "validation2_clusters":  None,
    "validation2_suffix":    "remaining",   # filename suffix for the second validation set
    "train_sample_size":     None,          # subsample training set to N sequences
    "train_sample_fraction": None,          # subsample training set to a fraction
    "model_name":            "NTR_GPT",
    "checkpoint_root":       Path("checkpoints"),
    "input_checkpoint":      None,          # warm-start from an existing checkpoint
    "max_iters":             10_000,        # total gradient update steps
    "batch_size":            1024,
    "eval_interval":         100,           # evaluate every N iterations
    "eval_batches":          100,           # number of batches used per evaluation (-1 = full)
    "log_interval":          100,           # print training loss every N iterations
    "learning_rate":         1e-3,
    "scheduler_step_size":   10_000,        # LR drops by gamma every N steps
    "block_size":            262,           # maximum context window (tokens)
    "dropout":               0.1,
    "n_embd":                64,            # embedding dimension
    "n_head":                4,             # number of attention heads
    "n_layer":               4,             # number of Transformer layers
    "dtype":                 "bfloat16",    # mixed-precision type (falls back to float32 if needed)
    "seed":                  1337,
    "num_workers":           4,             # DataLoader worker processes
    "no_compile":            False,         # set True to skip torch.compile
    "save_every_eval":       True,          # save a checkpoint at every eval interval
    "use_flash_attn_if_available":        True,
    "use_mem_efficient_attn_if_available": False,
    "write_aggregated_fastas": False,       # optionally dump aggregated FASTA files
}

# Keys in the JSON config that map to different argument names
_JSON_TO_ARGS: dict[str, str] = {
    "torch_compile": "no_compile",
}

# JSON fields that are metadata, not model hyperparameters
_JSON_SKIP = {"enabled", "name", "time", "conda_env"}

# Fields that should be converted from string to Path objects
_PATH_FIELDS = {"train_files", "validation_files", "validation2_files", "checkpoint_root", "input_checkpoint"}


# ---------------------------------------------------------------------------
# Public entry point for JSON-driven runs (called by cli.py)
# ---------------------------------------------------------------------------

def train_from_config(config: dict[str, Any]) -> None:
    """Run a single training job from a JSON job dictionary.

    Merges the JSON config with _DEFAULTS, converts path fields,
    and delegates to _run_training.
    """
    merged: dict[str, Any] = dict(_DEFAULTS)  # start from defaults

    for key, value in config.items():
        if key in _JSON_SKIP:            # skip metadata-only fields
            continue
        if key == "torch_compile":
            # JSON uses torch_compile=true; CLI uses --no-compile flag (inverted)
            merged["no_compile"] = not bool(value)
            continue
        if key in merged or key in _PATH_FIELDS:
            merged[key] = value          # override default with JSON value

    # Convert string path fields to Path objects
    for field in _PATH_FIELDS:
        val = merged.get(field)
        if val is None:
            continue
        if isinstance(val, list):
            merged[field] = [Path(p) for p in val]   # list of paths
        else:
            merged[field] = Path(val)                 # single path

    # -1 means "use all validation data" — normalise to None for the rest of the code
    if merged.get("eval_batches") is not None and merged["eval_batches"] < 0:
        merged["eval_batches"] = None

    _run_training(argparse.Namespace(**merged))  # delegate to the actual training loop


# ---------------------------------------------------------------------------
# FASTA I/O helpers
# ---------------------------------------------------------------------------

def parse_fasta(path: Path) -> list[tuple[str, str]]:
    """Parse a FASTA file and return a list of (header, sequence) pairs.

    Handles multi-line sequences and skips blank lines.
    """
    records: list[tuple[str, str]] = []
    header = None
    chunks: list[str] = []       # accumulate sequence lines for the current record
    with path.open("rt", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue             # skip empty lines
            if line.startswith(">"):
                if header is not None:
                    # Save the completed previous record
                    records.append((header, "".join(chunks)))
                header = line[1:]    # strip the leading '>'
                chunks = []          # reset sequence accumulator
            else:
                chunks.append(line)  # accumulate sequence line
    if header is not None:
        records.append((header, "".join(chunks)))  # save the last record
    return records


def cluster_from_fasta(path: Path, suffix: str | None = None) -> str:
    """Extract a cluster name from a FASTA filename.

    Strips a known suffix (e.g. '_train', '_validation') and returns
    the base cluster identifier.
    """
    name = path.stem  # filename without extension
    if suffix is not None:
        expected = f"_{suffix}"
        if name.endswith(expected):
            return name[: -len(expected)]   # strip the suffix
    # Fallback: strip any standard split suffix using a regex
    return re.sub(r"_(train|validation|remaining|all)$", "", name)


def validate_fasta_paths(paths: list[Path], label: str) -> list[Path]:
    """Raise SystemExit if any FASTA path in the list does not exist."""
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise SystemExit(f"Missing {label} FASTA files: " + ", ".join(str(path) for path in missing))
    return paths


def resolve_cluster_fastas(directory: Path, suffix: str, clusters: list[str] | None) -> list[Path]:
    """Find all FASTA files matching *_{suffix}.fasta in directory.

    If a cluster filter list is given, return only FASTA files whose cluster
    name is in the list; raise SystemExit if any requested cluster is missing.
    """
    fastas = sorted(directory.glob(f"*_{suffix}.fasta"))  # all matching files
    if clusters is None:
        return fastas  # no filter → return everything

    wanted = set(clusters)
    # Select only files whose derived cluster name is in the wanted set
    selected = [path for path in fastas if cluster_from_fasta(path, suffix) in wanted]
    found = {cluster_from_fasta(path, suffix) for path in selected}
    missing = sorted(wanted - found)
    if missing:
        available = ", ".join(available_clusters(directory, suffix)) or "none"
        raise SystemExit(
            f"Missing {suffix} FASTA files for clusters: {', '.join(missing)}. "
            f"Available clusters for suffix '{suffix}': {available}"
        )
    return selected


def available_clusters(directory: Path, suffix: str) -> list[str]:
    """Return the list of cluster names available in directory for a given suffix."""
    return [cluster_from_fasta(path, suffix) for path in sorted(directory.glob(f"*_{suffix}.fasta"))]


# ---------------------------------------------------------------------------
# Training data helpers
# ---------------------------------------------------------------------------

def sample_training_records(
    records: list[tuple[str, str, str]],
    sample_size: int | None,
    sample_fraction: float | None,
    rng: random.Random,
) -> list[tuple[str, str, str]]:
    """Optionally downsample the training records.

    Exactly one of sample_size / sample_fraction may be set; if neither is set
    all records are returned unchanged.
    """
    if sample_size is not None and sample_fraction is not None:
        raise SystemExit("Use only one of --train-sample-size or --train-sample-fraction, not both.")
    if sample_fraction is not None:
        if not 0 < sample_fraction <= 1:
            raise SystemExit("--train-sample-fraction must be in the interval (0, 1].")
        # Convert fraction to an absolute count, at least 1
        sample_size = max(1, round(len(records) * sample_fraction))
    if sample_size is None:
        return records  # no subsampling
    if sample_size <= 0:
        raise SystemExit("--train-sample-size must be positive.")
    if sample_size >= len(records):
        return records  # requested more than available → return all
    return rng.sample(records, sample_size)  # random sample without replacement


def read_sequences_from_fastas(fastas: list[Path]) -> list[tuple[str, str, str]]:
    """Read all (cluster, header, sequence) triples from a list of FASTA files.

    Raises SystemExit if any sequence contains characters outside the standard
    20-amino-acid alphabet.
    """
    rows: list[tuple[str, str, str]] = []
    allowed_tokens = set(DEFAULT_ALPHABET)
    invalid_records: list[str] = []

    for fasta in fastas:
        cluster = cluster_from_fasta(fasta)   # derive cluster name from filename
        for record_idx, (header, seq) in enumerate(parse_fasta(fasta), start=1):
            invalid_tokens = sorted({token for token in seq if token not in allowed_tokens})
            if invalid_tokens:
                # Collect all bad records before raising, to give a complete error message
                invalid_records.append(
                    f"{fasta} record={record_idx} cluster={cluster} "
                    f"tokens={''.join(invalid_tokens)} header={header}"
                )
            rows.append((cluster, header, seq))

    if invalid_records:
        # Show up to 20 bad records, then a count of the remainder
        preview = "\n".join(invalid_records[:20])
        remaining = len(invalid_records) - 20
        suffix = f"\n... and {remaining} more invalid records" if remaining > 0 else ""
        raise SystemExit(
            "Found non-standard protein tokens while reading FASTA files. "
            f"Allowed tokens are: {DEFAULT_ALPHABET}\n{preview}{suffix}"
        )
    return rows


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

def build_vocab(sequence_groups: list[list[tuple[str, str, str]]]):
    """Build a fixed character-level vocabulary from the amino acid alphabet.

    Returns:
        ordered_chars: sorted list of all token characters; PAD is last.
        stoi:          char → int index mapping.
        itos:          int index → char mapping.
        pad_token_id:  integer index of the PAD token.
    """
    chars = set(DEFAULT_ALPHABET)
    chars.add(BOS_EOS_TOKEN)      # include the newline character as a special token
    chars.discard(PAD_TOKEN)      # PAD must go at the end, handled separately
    ordered_chars = sorted(chars) + [PAD_TOKEN]   # PAD always last
    stoi = {ch: idx for idx, ch in enumerate(ordered_chars)}   # char → index
    itos = {idx: ch for ch, idx in stoi.items()}               # index → char
    return ordered_chars, stoi, itos, stoi[PAD_TOKEN]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ProteinSequenceDataset(Dataset):
    """PyTorch Dataset that encodes protein sequences as token ID tensors.

    Each record is stored as: BOS + amino_acid_ids + EOS, then zero-padded
    to block_size + 1 tokens.  __getitem__ returns (x, y) where y = x[1:],
    i.e. the next-token targets.
    """

    def __init__(
        self,
        records: list[tuple[str, str, str]],
        stoi: dict[str, int],
        pad_token: int,
        block_size: int,
    ):
        self.records    = records
        self.stoi       = stoi
        self.pad_token  = pad_token
        self.block_size = block_size
        # Pre-encode all sequences at construction time to avoid repeated work in the DataLoader
        self.encoded = [self._encode(seq) for _cluster, _header, seq in records]

    def _encode(self, seq: str) -> torch.Tensor:
        """Encode a single sequence string into a padded token ID tensor.

        Format: [BOS, aa_1, aa_2, ..., aa_N, EOS, PAD, PAD, ...]
        Length: block_size + 1 (one extra so we can form an (x, y) pair).
        """
        text = f"{BOS_EOS_TOKEN}{seq}{BOS_EOS_TOKEN}"   # wrap with BOS and EOS
        ids = [self.stoi[ch] for ch in text]             # convert chars to IDs
        needed = self.block_size + 1
        if len(ids) < needed:
            # Right-pad with PAD tokens to reach the required length
            ids.extend([self.pad_token] * (needed - len(ids)))
        else:
            # Truncate if the sequence is longer than the context window
            ids = ids[:needed]
        return torch.tensor(ids, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (x, y): input tokens and shifted target tokens.

        x = ids[:-1]  (all tokens except the last)
        y = ids[1:]   (all tokens except the first → next-token targets)
        """
        row = self.encoded[idx]
        return row[:-1], row[1:]   # (x, y) shifted by one position


# ---------------------------------------------------------------------------
# DataLoader helpers
# ---------------------------------------------------------------------------

def infinite_loader(loader: DataLoader):
    """Yield batches from a DataLoader indefinitely, reshuffling each epoch."""
    while True:
        yield from loader  # each iteration restarts from the beginning


def seed_worker(worker_id: int) -> None:
    """Ensure each DataLoader worker uses a distinct, deterministic random seed."""
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed + worker_id)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def set_logger(log_path: Path) -> None:
    """Configure the root logger to write INFO messages to a file and stdout."""
    logger = logging.getLogger("")
    logger.setLevel(logging.INFO)
    if logger.hasHandlers():
        logger.handlers.clear()         # remove any handlers from a previous run

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8"):
        pass                            # truncate / create the log file

    formatter = logging.Formatter("%(message)s")  # plain message, no timestamp prefix

    # Write to log file
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)

    # Also echo to stdout
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)


# ---------------------------------------------------------------------------
# Attention backend selection
# ---------------------------------------------------------------------------

def set_attention_backend(model, dtype, use_flash: bool, use_mem_efficient: bool) -> None:
    """Optionally enable Flash Attention or memory-efficient attention on CUDA.

    By default, disables both if the hardware does not support them, to avoid
    silent fallbacks to a potentially incompatible backend.
    """
    if not torch.cuda.is_available():
        return   # attention backend selection is only relevant on GPU

    device = next(model.parameters()).device
    # Create a small dummy tensor to probe SDPA capability
    x = torch.rand((1, 8, 16, 8), dtype=dtype, device=device)
    params = torch.backends.cuda.SDPAParams(x, x, x, None, 0.0, True, False)

    # Disable Flash Attention if user opted out or hardware doesn't support it
    if not (use_flash and torch.backends.cuda.can_use_flash_attention(params)):
        torch.backends.cuda.enable_flash_sdp(enabled=False)

    # Disable memory-efficient attention similarly
    if not (use_mem_efficient and torch.backends.cuda.can_use_efficient_attention(params)):
        torch.backends.cuda.enable_mem_efficient_sdp(enabled=False)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.inference_mode()
def evaluate_loss(
    model,
    loader: DataLoader,
    device: torch.device,
    ctx,
    eval_batches: int | None,
) -> float:
    """Compute mean cross-entropy loss over the validation loader.

    Args:
        eval_batches: If None, evaluate the whole loader; otherwise evaluate
                      at most this many batches (for speed).

    Returns:
        Mean loss over evaluated batches, or NaN if the loader is empty.
    """
    model.eval()   # turn off dropout, etc.
    total_loss    = 0.0
    total_batches = 0
    iterator = iter(loader)

    # Use islice to cap at eval_batches if specified, otherwise consume everything
    iterable = iterator if eval_batches is None else itertools.islice(iterator, eval_batches)

    for xb, yb in iterable:
        xb = xb.to(device, non_blocking=True)  # move input to GPU asynchronously
        yb = yb.to(device, non_blocking=True)  # move targets to GPU asynchronously
        with ctx:
            loss = model(xb, targets=yb)["loss"]
        total_loss    += float(loss.item())
        total_batches += 1

    if total_batches == 0:
        return math.nan   # empty loader → undefined loss

    return total_loss / total_batches


# ---------------------------------------------------------------------------
# Loss curve plotting
# ---------------------------------------------------------------------------

def update_loss_plot(history: dict[str, list[tuple[int, float]]], path: Path) -> None:
    """Save a PNG loss curve with training and validation losses on a log-x scale."""
    plt.figure(figsize=(9, 5.5))
    styles = {
        "train":       {"label": "training loss",    "color": "#1f77b4", "marker": "o"},
        "validation":  {"label": "validation loss",  "color": "#d62728", "marker": "o"},
        "validation2": {"label": "validation 2 loss","color": "#2ca02c", "marker": "s"},
    }
    for key, values in history.items():
        if not values:
            continue
        xs, ys = zip(*values)    # unzip list of (iter, loss) pairs into two tuples
        plt.plot(xs, ys, linewidth=1.8, markersize=4, **styles[key])
    plt.xscale("log")            # log x-axis makes early training dynamics visible
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Transformer training loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()                  # release memory


# ---------------------------------------------------------------------------
# FASTA aggregation (optional diagnostic output)
# ---------------------------------------------------------------------------

def write_aggregated_fasta(records: list[tuple[str, str, str]], path: Path) -> None:
    """Write all records to a single FASTA file with cluster-prefixed headers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for cluster, header, seq in records:
            out.write(f">{cluster}|{header}\n")
            # Wrap sequence lines at 80 characters (standard FASTA format)
            for start in range(0, len(seq), 80):
                out.write(seq[start : start + 80] + "\n")


# ---------------------------------------------------------------------------
# Checkpoint loading helpers
# ---------------------------------------------------------------------------

def extract_model_state_dict(checkpoint: object, checkpoint_path: Path) -> dict[str, torch.Tensor]:
    """Extract the raw state_dict from a checkpoint object.

    Supports three common checkpoint formats:
    - dict with key 'model_state_dict', 'state_dict', or 'model'
    - a plain state_dict (all values are tensors)
    """
    if isinstance(checkpoint, dict):
        for key in ["model_state_dict", "state_dict", "model"]:
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value         # found a nested state_dict
        # If every value is a tensor, assume the checkpoint IS the state_dict
        if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
            return checkpoint
    raise SystemExit(
        f"Checkpoint {checkpoint_path} is not a supported model checkpoint. "
        "Expected a state_dict or a dict containing model_state_dict/state_dict/model."
    )


def strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Remove '_orig_mod.' or 'module.' prefixes added by torch.compile / DataParallel."""
    prefixes = ("_orig_mod.", "module.")
    stripped = state_dict
    for prefix in prefixes:
        # Only strip if EVERY key has the prefix (avoids partial stripping)
        if stripped and all(key.startswith(prefix) for key in stripped):
            stripped = {key.removeprefix(prefix): value for key, value in stripped.items()}
    return stripped


def validate_checkpoint_dimensions(
    model: GPTTransformer,
    state_dict: dict[str, torch.Tensor],
    checkpoint_path: Path,
) -> None:
    """Check that the checkpoint is compatible with the model architecture.

    Raises SystemExit with a detailed diff if keys or tensor shapes mismatch.
    """
    expected = model.state_dict()
    missing   = sorted(set(expected) - set(state_dict))      # keys in model but not in checkpoint
    unexpected = sorted(set(state_dict) - set(expected))     # keys in checkpoint but not in model
    shape_mismatches = [
        (key, tuple(state_dict[key].shape), tuple(expected[key].shape))
        for key in sorted(set(expected) & set(state_dict))
        if state_dict[key].shape != expected[key].shape       # shape mismatch for common keys
    ]
    if not missing and not unexpected and not shape_mismatches:
        return   # everything matches → nothing to report

    lines = [
        f"Checkpoint {checkpoint_path} is not compatible with the JSON model dimensions.",
        "Check n_embd, n_head, n_layer, block_size/vocab settings and the checkpoint path.",
    ]
    if shape_mismatches:
        lines.append("Shape mismatches:")
        for key, found, expected_shape in shape_mismatches[:20]:
            lines.append(f"  {key}: checkpoint={found} expected={expected_shape}")
        if len(shape_mismatches) > 20:
            lines.append(f"  ... and {len(shape_mismatches) - 20} more")
    if missing:
        lines.append("Missing keys: " + ", ".join(missing[:20]))
        if len(missing) > 20:
            lines.append(f"  ... and {len(missing) - 20} more")
    if unexpected:
        lines.append("Unexpected keys: " + ", ".join(unexpected[:20]))
        if len(unexpected) > 20:
            lines.append(f"  ... and {len(unexpected) - 20} more")
    raise SystemExit("\n".join(lines))


# ---------------------------------------------------------------------------
# Core training loop
# ---------------------------------------------------------------------------

def _run_training(args: argparse.Namespace) -> None:
    """Execute the full training loop given a Namespace of hyperparameters."""

    # Normalise eval_batches: negative values mean "evaluate entire dataset"
    if args.eval_batches is not None and args.eval_batches < 0:
        args.eval_batches = None

    # ---- Reproducibility ----
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    # ---- Device and dtype selection ----
    # Fall back to float32 when bfloat16 is requested but not supported
    if not torch.cuda.is_available() or (args.dtype == "bfloat16" and not torch.cuda.is_bf16_supported()):
        args.dtype = "float32"
    torch.backends.cuda.matmul.allow_tf32 = True   # faster matmul on Ampere+ GPUs
    torch.backends.cudnn.allow_tf32 = True          # faster convolutions too

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]

    # Autocast context: enables mixed precision on GPU, no-op on CPU
    ctx    = torch.amp.autocast(device_type=device.type, dtype=ptdtype) if device.type == "cuda" else nullcontext()
    # GradScaler prevents gradient underflow when using float16; disabled for bfloat16/float32
    scaler = torch.amp.GradScaler(device=device.type, enabled=(args.dtype == "float16"))

    # ---- Resolve FASTA file paths ----
    train_clusters = args.train_clusters
    if args.train_files:
        # Explicit file list takes priority over directory scanning
        train_fastas   = validate_fasta_paths(args.train_files, "training")
        train_clusters = [cluster_from_fasta(path) for path in train_fastas]
    else:
        if train_clusters is None:
            train_clusters = available_clusters(args.train_dir, "train")
        train_fastas = resolve_cluster_fastas(args.train_dir, "train", train_clusters)

    validation_clusters = args.validation_clusters or train_clusters
    if args.validation_files:
        validation_fastas   = validate_fasta_paths(args.validation_files, "validation")
        validation_clusters = [cluster_from_fasta(path) for path in validation_fastas]
    else:
        validation_fastas = resolve_cluster_fastas(args.validation_dir, "validation", validation_clusters)

    validation2_clusters = args.validation2_clusters or validation_clusters
    if args.validation2_files:
        validation2_fastas   = validate_fasta_paths(args.validation2_files, "validation2")
        validation2_clusters = [cluster_from_fasta(path) for path in validation2_fastas]
    else:
        validation2_fastas = resolve_cluster_fastas(
            args.validation2_dir, args.validation2_suffix, validation2_clusters
        )

    # ---- Load sequences from FASTA files ----
    train_records      = read_sequences_from_fastas(train_fastas)
    validation_records = read_sequences_from_fastas(validation_fastas)
    validation2_records = read_sequences_from_fastas(validation2_fastas)

    rng = random.Random(args.seed)
    original_train_count = len(train_records)

    # Optionally subsample and then shuffle the training set
    train_records = sample_training_records(
        train_records, args.train_sample_size, args.train_sample_fraction, rng
    )
    rng.shuffle(train_records)
    rng.shuffle(validation_records)
    rng.shuffle(validation2_records)

    # ---- Build vocabulary ----
    chars, stoi, _itos, pad_token = build_vocab(
        [train_records, validation_records, validation2_records]
    )

    # ---- Create datasets ----
    train_dataset      = ProteinSequenceDataset(train_records, stoi, pad_token, args.block_size)
    validation_dataset = ProteinSequenceDataset(validation_records, stoi, pad_token, args.block_size)
    validation2_dataset = ProteinSequenceDataset(validation2_records, stoi, pad_token, args.block_size)

    # Only drop incomplete final batches if the dataset has at least one full batch
    train_drop_last = len(train_dataset) >= args.batch_size

    # ---- Create DataLoaders ----
    generator = torch.Generator()
    generator.manual_seed(args.seed)   # reproducible shuffling

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,                   # shuffle every epoch
        drop_last=train_drop_last,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),   # faster host→GPU transfers
        worker_init_fn=seed_worker,
        generator=generator,
    )

    if len(train_loader) == 0:
        raise SystemExit(
            f"No training batches available: train={len(train_dataset)} batch_size={args.batch_size}. "
            "Reduce --batch-size or allow partial batches."
        )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,   # no shuffling for evaluation (order doesn't matter for loss)
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    validation2_loader = DataLoader(
        validation2_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # ---- Setup checkpoint directory and logger ----
    run_name       = f"{args.model_name}_L{args.n_layer}_H{args.n_head}_E{args.n_embd}"
    checkpoint_dir = args.checkpoint_root / run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path       = checkpoint_dir / "training_log.txt"
    loss_plot_path = checkpoint_dir / "loss_curve.png"
    set_logger(log_path)

    # Optionally dump aggregated FASTA files for inspection
    if args.write_aggregated_fastas:
        write_aggregated_fasta(train_records,      checkpoint_dir / "aggregated_train.fasta")
        write_aggregated_fasta(validation_records, checkpoint_dir / "aggregated_validation.fasta")
        write_aggregated_fasta(validation2_records, checkpoint_dir / "aggregated_validation2.fasta")

    # Log a one-line run summary
    logging.info(
        f"RUN model={run_name} device={device} dtype={args.dtype} "
        f"train_clusters={','.join(train_clusters)} "
        f"validation_clusters={','.join(validation_clusters)} "
        f"validation2_clusters={','.join(validation2_clusters or [])} validation2_suffix={args.validation2_suffix} "
        f"train_files={len(train_fastas)} validation_files={len(validation_fastas)} validation2_files={len(validation2_fastas)} "
        f"train={len(train_dataset)} original_train={original_train_count} "
        f"train_sample_size={args.train_sample_size} train_sample_fraction={args.train_sample_fraction} "
        f"validation={len(validation_dataset)} validation2={len(validation2_dataset)} "
        f"batch={args.batch_size} block_size={args.block_size} max_iters={args.max_iters} "
        f"eval_interval={args.eval_interval} eval_batches={args.eval_batches} lr={args.learning_rate} "
        f"input_checkpoint={args.input_checkpoint if args.input_checkpoint is not None else 'scratch'}"
    )
    logging.info(f"VOCAB size={len(chars)} chars={''.join(chars).replace(chr(10), '<NL>')}")

    # ---- Build model ----
    model = GPTTransformer(
        vocab_size=len(chars),
        embed_dim=args.n_embd,
        num_layers=args.n_layer,
        num_heads=args.n_head,
        mlp_ratio=4,
        dropout_p=args.dropout,
        pad_id=pad_token,
    ).to(device)

    # ---- Optionally warm-start from a pre-trained checkpoint ----
    if args.input_checkpoint is not None:
        if not args.input_checkpoint.is_file():
            raise SystemExit(f"Input checkpoint does not exist: {args.input_checkpoint}")
        checkpoint = torch.load(args.input_checkpoint, map_location=device)
        state_dict = strip_module_prefix(extract_model_state_dict(checkpoint, args.input_checkpoint))
        validate_checkpoint_dimensions(model, state_dict, args.input_checkpoint)
        model.load_state_dict(state_dict, strict=True)
        logging.info(f"LOADED input_checkpoint={args.input_checkpoint}")

    # ---- Optionally compile the model for faster GPU execution ----
    if not args.no_compile:
        model = torch.compile(model)   # requires PyTorch 2.0+; may take ~30 s on first run

    set_attention_backend(model, ptdtype, args.use_flash_attn_if_available, args.use_mem_efficient_attn_if_available)

    num_params = sum(param.numel() for param in model.parameters()) / 1e6
    logging.info(f"MODEL params_M={num_params:.3f}")

    # ---- Optimiser and LR scheduler ----
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    # StepLR drops the learning rate by factor gamma every scheduler_step_size steps
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.scheduler_step_size, gamma=0.1
    )

    # Wrap the train loader in an infinite generator so we never run out of batches
    train_iter = infinite_loader(train_loader)

    # Track loss history for plotting: lists of (iteration, loss) tuples
    history = {"train": [], "validation": [], "validation2": []}

    # ---- Main training loop ----
    progress = tqdm(range(1, args.max_iters + 1), desc="Training transformer", dynamic_ncols=True)
    for iteration in progress:
        model.train()   # re-enable dropout (was turned off during evaluation)

        # Fetch next training batch
        xb, yb = next(train_iter)
        xb = xb.to(device, non_blocking=True)   # (B, block_size) input tokens
        yb = yb.to(device, non_blocking=True)   # (B, block_size) target tokens (shifted by 1)

        # Zero gradients (set_to_none=True is faster than zero_grad())
        optimizer.zero_grad(set_to_none=True)

        # Forward pass under mixed-precision autocast
        with ctx:
            loss = model(xb, targets=yb)["loss"]

        # Backward pass: scale loss to prevent underflow with float16, then unscale for the step
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Advance the learning-rate schedule by one step
        scheduler.step()

        train_loss = float(loss.item())
        progress.set_postfix(loss=f"{train_loss:.4f}")

        # Periodically log the training loss to the log file
        if iteration % args.log_interval == 0:
            logging.info(
                f"TRAIN iter={iteration} train_loss={train_loss:.6f} lr={scheduler.get_last_lr()[0]:.6g}"
            )

        # ---- Evaluation checkpoint ----
        if iteration % args.eval_interval == 0 or iteration == args.max_iters:
            val_loss  = evaluate_loss(model, validation_loader,  device, ctx, args.eval_batches)
            val2_loss = evaluate_loss(model, validation2_loader, device, ctx, args.eval_batches)

            # Record losses for the plot
            history["train"].append((iteration, train_loss))
            history["validation"].append((iteration, val_loss))
            history["validation2"].append((iteration, val2_loss))
            update_loss_plot(history, loss_plot_path)

            # Save a numbered checkpoint and always overwrite the 'latest' checkpoint
            checkpoint_path = checkpoint_dir / f"{args.model_name}_iter{iteration}.pt"
            # Unwrap the compiled model to get access to the original state_dict
            original_model = model._orig_mod if hasattr(model, "_orig_mod") else model
            if args.save_every_eval or iteration == args.max_iters:
                torch.save(original_model.state_dict(), checkpoint_path)
            torch.save(original_model.state_dict(), checkpoint_dir / f"{args.model_name}_latest.pt")

            logging.info(
                f"EVAL iter={iteration} train_loss={train_loss:.6f} "
                f"validation_loss={val_loss:.6f} validation2_loss={val2_loss:.6f} "
                f"loss_plot={loss_plot_path} latest_ckpt={checkpoint_dir / f'{args.model_name}_latest.pt'}"
            )

    logging.info("DONE")


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for running training directly from the terminal."""
    parser = argparse.ArgumentParser(description="Train GPTTransformer on aggregated cluster FASTA splits.")
    parser.add_argument("--train-files",      nargs="+", type=Path, default=None)
    parser.add_argument("--validation-files", nargs="+", type=Path, default=None)
    parser.add_argument("--validation2-files",nargs="+", type=Path, default=None)
    parser.add_argument("--train-dir",        type=Path, default=_DEFAULTS["train_dir"])
    parser.add_argument("--validation-dir",   type=Path, default=_DEFAULTS["validation_dir"])
    parser.add_argument("--validation2-dir",  type=Path, default=_DEFAULTS["validation2_dir"])
    parser.add_argument("--train-clusters",      nargs="+", default=None)
    parser.add_argument("--validation-clusters", nargs="+", default=None)
    parser.add_argument("--validation2-clusters",nargs="+", default=None)
    parser.add_argument("--validation2-suffix",  default="remaining")
    parser.add_argument("--train-sample-size",     type=int,   default=None)
    parser.add_argument("--train-sample-fraction", type=float, default=None)
    parser.add_argument("--model-name",        default=_DEFAULTS["model_name"])
    parser.add_argument("--checkpoint-root",   type=Path, default=_DEFAULTS["checkpoint_root"])
    parser.add_argument("--input-checkpoint",  type=Path, default=None)
    parser.add_argument("--max-iters",         type=int,   default=_DEFAULTS["max_iters"])
    parser.add_argument("--batch-size",        type=int,   default=_DEFAULTS["batch_size"])
    parser.add_argument("--eval-interval",     type=int,   default=_DEFAULTS["eval_interval"])
    parser.add_argument("--eval-batches",      type=int,   default=_DEFAULTS["eval_batches"],
                        help="Use -1 to evaluate full validation loaders.")
    parser.add_argument("--log-interval",      type=int,   default=_DEFAULTS["log_interval"])
    parser.add_argument("--learning-rate",     type=float, default=_DEFAULTS["learning_rate"])
    parser.add_argument("--scheduler-step-size",type=int,  default=_DEFAULTS["scheduler_step_size"])
    parser.add_argument("--block-size",        type=int,   default=_DEFAULTS["block_size"])
    parser.add_argument("--dropout",           type=float, default=_DEFAULTS["dropout"])
    parser.add_argument("--n-embd",            type=int,   default=_DEFAULTS["n_embd"])
    parser.add_argument("--n-head",            type=int,   default=_DEFAULTS["n_head"])
    parser.add_argument("--n-layer",           type=int,   default=_DEFAULTS["n_layer"])
    parser.add_argument("--dtype",             choices=["float32", "bfloat16", "float16"],
                        default=_DEFAULTS["dtype"])
    parser.add_argument("--seed",              type=int, default=_DEFAULTS["seed"])
    parser.add_argument("--num-workers",       type=int, default=_DEFAULTS["num_workers"])
    parser.add_argument("--no-compile",        action="store_true", default=_DEFAULTS["no_compile"])
    parser.add_argument("--save-every-eval",   action="store_true", default=_DEFAULTS["save_every_eval"])
    parser.add_argument("--use-flash-attn-if-available",
                        action="store_true", default=_DEFAULTS["use_flash_attn_if_available"])
    parser.add_argument("--use-mem-efficient-attn-if-available",
                        action="store_true", default=_DEFAULTS["use_mem_efficient_attn_if_available"])
    parser.add_argument("--write-aggregated-fastas",
                        action="store_true", default=_DEFAULTS["write_aggregated_fastas"])
    return parser.parse_args()


def main() -> None:
    """CLI entry point: parse arguments and launch training."""
    _run_training(_parse_args())


if __name__ == "__main__":
    main()
