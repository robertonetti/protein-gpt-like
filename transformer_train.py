#!/usr/bin/env python3
"""
Train a GPT-style autoregressive Transformer from explicit FASTA inputs.

Preferred usage is file-based:
  --train-files file1.fasta file2.fasta ...
  --validation-files file1.fasta file2.fasta ...
  --validation2-files file1.fasta file2.fasta ...
  --checkpoint-root checkpoints/my_run

The listed train files are merged into one training set, validation files into
one validation set, and validation2 files into one additional held-out set.
Cluster/directory arguments are still available as backward-compatible helpers,
but the training code itself does not require a specific data directory layout.
Training is logged by iteration, not by epoch.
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from transformer import GPTTransformer


PAD_TOKEN = "?"
BOS_EOS_TOKEN = "\n"
DEFAULT_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


# -----------------------------------------------------------------------------
# Editable run configuration
# -----------------------------------------------------------------------------
# Change these values directly, then run:
#   python3 transformer/transformer_train.py
#
# Command-line arguments still exist as optional overrides, but the defaults now
# come from this block.
DEFAULT_DATA_DIR = Path("data/filtered_per_special_tokens/train_validation_remaining")
TRAIN_DIR = DEFAULT_DATA_DIR
VALIDATION_DIR = DEFAULT_DATA_DIR
VALIDATION2_DIR = DEFAULT_DATA_DIR

# None means use every cluster found in TRAIN_DIR. Otherwise list cluster names,
# for example: ["BluB", "NfsA", "NfsB"].
TRAIN_CLUSTERS = ["BluB", "Frm2", "MhqN", "NfsA", "NfsB", "PnbA", "RutE", "SagB", "TdsD", "unk1"]  # Example cluster list
# ["unk1"] #

# None means use the same cluster names as TRAIN_CLUSTERS. You can set a
# different list to validate on clusters not used for training.
VALIDATION_CLUSTERS = ["BluB", "Frm2", "MhqN", "NfsA", "NfsB", "PnbA", "RutE", "SagB", "TdsD", "unk1"]
# ["unk1"] #
# None means use the same cluster names as VALIDATION_CLUSTERS. These are read
# from VALIDATION2_DIR and kept as the additional held-out validation set.
VALIDATION2_CLUSTERS = ["Hub"]

MODEL_NAME = "NTR_GPT"
CHECKPOINT_ROOT = Path("checkpoints")
INPUT_CHECKPOINT: Path | None = None

# Training loop.
MAX_ITERS = 10_000
BATCH_SIZE = 1024
EVAL_INTERVAL = 100
EVAL_BATCHES = 100  # None evaluates the full validation loaders.
LOG_INTERVAL = 100
LEARNING_RATE = 1e-3
SCHEDULER_STEP_SIZE = 10_000
SEED = 1337
NUM_WORKERS = 4
SAVE_EVERY_EVAL = True
WRITE_AGGREGATED_FASTAS = False

# Model and sequence encoding.
BLOCK_SIZE = 262
DROPOUT = 0.1
N_EMBD = 64
N_HEAD = 4
N_LAYER = 4

# Runtime.
DTYPE = "bfloat16"  # "float32", "bfloat16", or "float16".
USE_TORCH_COMPILE = True
USE_FLASH_ATTN_IF_AVAILABLE = True
USE_MEM_EFFICIENT_ATTN_IF_AVAILABLE = False


def parse_fasta(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    header = None
    chunks: list[str] = []
    with path.open("rt", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks)))
                header = line[1:]
                chunks = []
            else:
                chunks.append(line)
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


def cluster_from_fasta(path: Path, suffix: str | None = None) -> str:
    name = path.stem
    if suffix is not None:
        expected = f"_{suffix}"
        if name.endswith(expected):
            return name[: -len(expected)]
    return re.sub(r"_(train|validation|remaining|all)$", "", name)


def validate_fasta_paths(paths: list[Path], label: str) -> list[Path]:
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise SystemExit(f"Missing {label} FASTA files: " + ", ".join(str(path) for path in missing))
    return paths


def resolve_cluster_fastas(directory: Path, suffix: str, clusters: list[str] | None) -> list[Path]:
    fastas = sorted(directory.glob(f"*_{suffix}.fasta"))
    if clusters is None:
        return fastas
    wanted = set(clusters)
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
    return [cluster_from_fasta(path, suffix) for path in sorted(directory.glob(f"*_{suffix}.fasta"))]


def sample_training_records(
    records: list[tuple[str, str, str]],
    sample_size: int | None,
    sample_fraction: float | None,
    rng: random.Random,
) -> list[tuple[str, str, str]]:
    if sample_size is not None and sample_fraction is not None:
        raise SystemExit("Use only one of --train-sample-size or --train-sample-fraction, not both.")
    if sample_fraction is not None:
        if not 0 < sample_fraction <= 1:
            raise SystemExit("--train-sample-fraction must be in the interval (0, 1].")
        sample_size = max(1, round(len(records) * sample_fraction))
    if sample_size is None:
        return records
    if sample_size <= 0:
        raise SystemExit("--train-sample-size must be positive.")
    if sample_size >= len(records):
        return records
    return rng.sample(records, sample_size)


def read_sequences_from_fastas(fastas: list[Path]) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    allowed_tokens = set(DEFAULT_ALPHABET)
    invalid_records: list[str] = []
    for fasta in fastas:
        cluster = cluster_from_fasta(fasta)
        for record_idx, (header, seq) in enumerate(parse_fasta(fasta), start=1):
            invalid_tokens = sorted({token for token in seq if token not in allowed_tokens})
            if invalid_tokens:
                invalid_records.append(
                    f"{fasta} record={record_idx} cluster={cluster} "
                    f"tokens={''.join(invalid_tokens)} header={header}"
                )
            rows.append((cluster, header, seq))
    if invalid_records:
        preview = "\n".join(invalid_records[:20])
        remaining = len(invalid_records) - 20
        suffix = f"\n... and {remaining} more invalid records" if remaining > 0 else ""
        raise SystemExit(
            "Found non-standard protein tokens while reading FASTA files. "
            f"Allowed tokens are: {DEFAULT_ALPHABET}\n{preview}{suffix}"
        )
    return rows


def build_vocab(sequence_groups: list[list[tuple[str, str, str]]]):
    chars = set(DEFAULT_ALPHABET)
    chars.add(BOS_EOS_TOKEN)
    chars.discard(PAD_TOKEN)
    ordered_chars = sorted(chars) + [PAD_TOKEN]
    stoi = {ch: idx for idx, ch in enumerate(ordered_chars)}
    itos = {idx: ch for ch, idx in stoi.items()}
    return ordered_chars, stoi, itos, stoi[PAD_TOKEN]


class ProteinSequenceDataset(Dataset):
    def __init__(
        self,
        records: list[tuple[str, str, str]],
        stoi: dict[str, int],
        pad_token: int,
        block_size: int,
    ):
        self.records = records
        self.stoi = stoi
        self.pad_token = pad_token
        self.block_size = block_size
        self.encoded = [self._encode(seq) for _cluster, _header, seq in records]

    def _encode(self, seq: str) -> torch.Tensor:
        text = f"{BOS_EOS_TOKEN}{seq}{BOS_EOS_TOKEN}"
        ids = [self.stoi[ch] for ch in text]
        needed = self.block_size + 1
        if len(ids) < needed:
            ids.extend([self.pad_token] * (needed - len(ids)))
        else:
            ids = ids[:needed]
        return torch.tensor(ids, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.encoded[idx]
        return row[:-1], row[1:]


def infinite_loader(loader: DataLoader):
    while True:
        yield from loader


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed + worker_id)


def set_logger(log_path: Path) -> None:
    logger = logging.getLogger("")
    logger.setLevel(logging.INFO)
    if logger.hasHandlers():
        logger.handlers.clear()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8"):
        pass
    formatter = logging.Formatter("%(message)s")
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)


def set_attention_backend(model, dtype, use_flash: bool, use_mem_efficient: bool) -> None:
    if not torch.cuda.is_available():
        return
    device = next(model.parameters()).device
    x = torch.rand((1, 8, 16, 8), dtype=dtype, device=device)
    params = torch.backends.cuda.SDPAParams(x, x, x, None, 0.0, True, False)
    if not (use_flash and torch.backends.cuda.can_use_flash_attention(params)):
        torch.backends.cuda.enable_flash_sdp(enabled=False)
    if not (use_mem_efficient and torch.backends.cuda.can_use_efficient_attention(params)):
        torch.backends.cuda.enable_mem_efficient_sdp(enabled=False)


@torch.inference_mode()
def evaluate_loss(
    model,
    loader: DataLoader,
    device: torch.device,
    ctx,
    eval_batches: int | None,
) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    iterator = iter(loader)
    if eval_batches is None:
        iterable = iterator
    else:
        iterable = itertools.islice(iterator, eval_batches)
    for xb, yb in iterable:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with ctx:
            loss = model(xb, targets=yb)["loss"]
        total_loss += float(loss.item())
        total_batches += 1
    if total_batches == 0:
        return math.nan
    return total_loss / total_batches


def update_loss_plot(history: dict[str, list[tuple[int, float]]], path: Path) -> None:
    plt.figure(figsize=(9, 5.5))
    styles = {
        "train": {"label": "training loss", "color": "#1f77b4", "marker": "o"},
        "validation": {"label": "validation loss", "color": "#d62728", "marker": "o"},
        "validation2": {"label": "validation 2 loss", "color": "#2ca02c", "marker": "s"},
    }
    for key, values in history.items():
        if not values:
            continue
        xs, ys = zip(*values)
        plt.plot(xs, ys, linewidth=1.8, markersize=4, **styles[key])
    plt.xscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Transformer training loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def write_aggregated_fasta(records: list[tuple[str, str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for cluster, header, seq in records:
            out.write(f">{cluster}|{header}\n")
            for start in range(0, len(seq), 80):
                out.write(seq[start : start + 80] + "\n")




def extract_model_state_dict(checkpoint: object, checkpoint_path: Path) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ["model_state_dict", "state_dict", "model"]:
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
        if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
            return checkpoint
    raise SystemExit(
        f"Checkpoint {checkpoint_path} is not a supported model checkpoint. "
        "Expected a state_dict or a dict containing model_state_dict/state_dict/model."
    )


def strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    prefixes = ("_orig_mod.", "module.")
    stripped = state_dict
    for prefix in prefixes:
        if stripped and all(key.startswith(prefix) for key in stripped):
            stripped = {key.removeprefix(prefix): value for key, value in stripped.items()}
    return stripped


def validate_checkpoint_dimensions(
    model: GPTTransformer,
    state_dict: dict[str, torch.Tensor],
    checkpoint_path: Path,
) -> None:
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state_dict))
    unexpected = sorted(set(state_dict) - set(expected))
    shape_mismatches = [
        (key, tuple(state_dict[key].shape), tuple(expected[key].shape))
        for key in sorted(set(expected) & set(state_dict))
        if state_dict[key].shape != expected[key].shape
    ]
    if not missing and not unexpected and not shape_mismatches:
        return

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GPTTransformer on aggregated cluster FASTA splits.")
    parser.add_argument("--train-files", nargs="+", type=Path, default=None, help="Explicit training FASTA files to merge.")
    parser.add_argument("--validation-files", nargs="+", type=Path, default=None, help="Explicit validation FASTA files to merge.")
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--validation-dir", type=Path, default=VALIDATION_DIR)
    parser.add_argument(
        "--validation2-dir",
        type=Path,
        default=VALIDATION2_DIR,
        help="Additional held-out validation directory.",
    )
    parser.add_argument(
        "--train-clusters",
        nargs="+",
        default=TRAIN_CLUSTERS,
        help="Training cluster names. Default comes from TRAIN_CLUSTERS in this file.",
    )
    parser.add_argument(
        "--validation-clusters",
        nargs="+",
        default=VALIDATION_CLUSTERS,
        help="Validation cluster names. Default: same as training clusters.",
    )
    parser.add_argument(
        "--validation2-clusters",
        nargs="+",
        default=VALIDATION2_CLUSTERS,
        help="Additional validation cluster names. Default: same as validation clusters.",
    )
    parser.add_argument(
        "--validation2-suffix",
        default="remaining",
        help="Suffix for validation2 FASTA files, e.g. 'remaining' for Hub_remaining.fasta or 'all' for Hub_all.fasta.",
    )
    parser.add_argument(
        "--validation2-files",
        nargs="+",
        type=Path,
        default=None,
        help="Explicit validation2 FASTA file paths. If set, these override --validation2-dir/--validation2-clusters/--validation2-suffix.",
    )
    parser.add_argument("--train-sample-size", type=int, default=None, help="Randomly sample this many training sequences before training.")
    parser.add_argument("--train-sample-fraction", type=float, default=None, help="Randomly sample this fraction of training sequences before training.")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--checkpoint-root", type=Path, default=CHECKPOINT_ROOT)
    parser.add_argument(
        "--input-checkpoint",
        type=Path,
        default=INPUT_CHECKPOINT,
        help="Optional checkpoint state_dict to initialize training from. Omit or pass null in JSON to train from scratch.",
    )
    parser.add_argument("--max-iters", type=int, default=MAX_ITERS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--eval-interval", type=int, default=EVAL_INTERVAL)
    parser.add_argument("--eval-batches", type=int, default=EVAL_BATCHES, help="Use -1 to evaluate full validation loaders.")
    parser.add_argument("--log-interval", type=int, default=LOG_INTERVAL, help="Training loss logging frequency in iterations.")
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--scheduler-step-size", type=int, default=SCHEDULER_STEP_SIZE)
    parser.add_argument("--block-size", type=int, default=BLOCK_SIZE)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--n-embd", type=int, default=N_EMBD)
    parser.add_argument("--n-head", type=int, default=N_HEAD)
    parser.add_argument("--n-layer", type=int, default=N_LAYER)
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default=DTYPE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument(
        "--no-compile",
        action="store_true",
        default=not USE_TORCH_COMPILE,
        help="Disable torch.compile. Default comes from USE_TORCH_COMPILE in this file.",
    )
    parser.add_argument(
        "--save-every-eval",
        action="store_true",
        default=SAVE_EVERY_EVAL,
        help="Save a checkpoint at every eval interval.",
    )
    parser.add_argument("--use-flash-attn-if-available", action="store_true", default=USE_FLASH_ATTN_IF_AVAILABLE)
    parser.add_argument(
        "--use-mem-efficient-attn-if-available",
        action="store_true",
        default=USE_MEM_EFFICIENT_ATTN_IF_AVAILABLE,
    )
    parser.add_argument(
        "--write-aggregated-fastas",
        action="store_true",
        default=WRITE_AGGREGATED_FASTAS,
        help="Write the aggregated shuffled train/validation/validation2 FASTA files into the run directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.eval_batches is not None and args.eval_batches < 0:
        args.eval_batches = None

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if not torch.cuda.is_available() or (args.dtype == "bfloat16" and not torch.cuda.is_bf16_supported()):
        args.dtype = "float32"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    ctx = torch.amp.autocast(device_type=device.type, dtype=ptdtype) if device.type == "cuda" else nullcontext()
    scaler = torch.amp.GradScaler(device=device.type, enabled=(args.dtype == "float16"))

    train_clusters = args.train_clusters
    if args.train_files:
        train_fastas = validate_fasta_paths(args.train_files, "training")
        train_clusters = [cluster_from_fasta(path) for path in train_fastas]
    else:
        if train_clusters is None:
            train_clusters = available_clusters(args.train_dir, "train")
        train_fastas = resolve_cluster_fastas(args.train_dir, "train", train_clusters)

    validation_clusters = args.validation_clusters or train_clusters
    if args.validation_files:
        validation_fastas = validate_fasta_paths(args.validation_files, "validation")
        validation_clusters = [cluster_from_fasta(path) for path in validation_fastas]
    else:
        validation_fastas = resolve_cluster_fastas(args.validation_dir, "validation", validation_clusters)

    validation2_clusters = args.validation2_clusters or validation_clusters
    if args.validation2_files:
        validation2_fastas = validate_fasta_paths(args.validation2_files, "validation2")
        validation2_clusters = [cluster_from_fasta(path) for path in validation2_fastas]
    else:
        validation2_fastas = resolve_cluster_fastas(args.validation2_dir, args.validation2_suffix, validation2_clusters)

    train_records = read_sequences_from_fastas(train_fastas)
    validation_records = read_sequences_from_fastas(validation_fastas)
    validation2_records = read_sequences_from_fastas(validation2_fastas)
    rng = random.Random(args.seed)
    original_train_count = len(train_records)
    train_records = sample_training_records(train_records, args.train_sample_size, args.train_sample_fraction, rng)
    rng.shuffle(train_records)
    rng.shuffle(validation_records)
    rng.shuffle(validation2_records)

    chars, stoi, _itos, pad_token = build_vocab([train_records, validation_records, validation2_records])
    train_dataset = ProteinSequenceDataset(train_records, stoi, pad_token, args.block_size)
    validation_dataset = ProteinSequenceDataset(validation_records, stoi, pad_token, args.block_size)
    validation2_dataset = ProteinSequenceDataset(validation2_records, stoi, pad_token, args.block_size)
    train_drop_last = len(train_dataset) >= args.batch_size

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=train_drop_last,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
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
        shuffle=False,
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

    run_name = f"{args.model_name}_L{args.n_layer}_H{args.n_head}_E{args.n_embd}"
    checkpoint_dir = args.checkpoint_root / run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path = checkpoint_dir / "training_log.txt"
    loss_plot_path = checkpoint_dir / "loss_curve.png"
    set_logger(log_path)

    if args.write_aggregated_fastas:
        write_aggregated_fasta(train_records, checkpoint_dir / "aggregated_train.fasta")
        write_aggregated_fasta(validation_records, checkpoint_dir / "aggregated_validation.fasta")
        write_aggregated_fasta(validation2_records, checkpoint_dir / "aggregated_validation2.fasta")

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

    model = GPTTransformer(
        vocab_size=len(chars),
        embed_dim=args.n_embd,
        num_layers=args.n_layer,
        num_heads=args.n_head,
        mlp_ratio=4,
        dropout_p=args.dropout,
        pad_id=pad_token,
    ).to(device)
    if args.input_checkpoint is not None:
        if not args.input_checkpoint.is_file():
            raise SystemExit(f"Input checkpoint does not exist: {args.input_checkpoint}")
        checkpoint = torch.load(args.input_checkpoint, map_location=device)
        state_dict = strip_module_prefix(extract_model_state_dict(checkpoint, args.input_checkpoint))
        validate_checkpoint_dimensions(model, state_dict, args.input_checkpoint)
        model.load_state_dict(state_dict, strict=True)
        logging.info(f"LOADED input_checkpoint={args.input_checkpoint}")
    if not args.no_compile:
        model = torch.compile(model)
    set_attention_backend(model, ptdtype, args.use_flash_attn_if_available, args.use_mem_efficient_attn_if_available)
    num_params = sum(param.numel() for param in model.parameters()) / 1e6
    logging.info(f"MODEL params_M={num_params:.3f}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.scheduler_step_size, gamma=0.1)
    train_iter = infinite_loader(train_loader)
    history = {"train": [], "validation": [], "validation2": []}

    progress = tqdm(range(1, args.max_iters + 1), desc="Training transformer", dynamic_ncols=True)
    for iteration in progress:
        model.train()
        xb, yb = next(train_iter)
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with ctx:
            loss = model(xb, targets=yb)["loss"]
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        train_loss = float(loss.item())
        progress.set_postfix(loss=f"{train_loss:.4f}")
        if iteration % args.log_interval == 0:
            logging.info(f"TRAIN iter={iteration} train_loss={train_loss:.6f} lr={scheduler.get_last_lr()[0]:.6g}")

        if iteration % args.eval_interval == 0 or iteration == args.max_iters:
            val_loss = evaluate_loss(model, validation_loader, device, ctx, args.eval_batches)
            val2_loss = evaluate_loss(model, validation2_loader, device, ctx, args.eval_batches)
            history["train"].append((iteration, train_loss))
            history["validation"].append((iteration, val_loss))
            history["validation2"].append((iteration, val2_loss))
            update_loss_plot(history, loss_plot_path)

            checkpoint_path = checkpoint_dir / f"{args.model_name}_iter{iteration}.pt"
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


if __name__ == "__main__":
    main()
