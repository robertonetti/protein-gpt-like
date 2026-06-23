# protein-gpt

A GPT-style autoregressive Transformer for protein sequence modelling. The package
trains one or more models defined in a JSON config file, saves checkpoints and a
loss curve automatically, and works both locally and on SLURM clusters.

---

## Installation

```bash
# From the repo root (editable mode — changes to the source are picked up immediately)
pip install -e .

# Or as a regular install
pip install .
```

**Dependencies** (installed automatically): `torch`, `matplotlib`, `tqdm`.
Python ≥ 3.10 is required.

---

## Quick start

```bash
protein-gpt -train -json my_jobs.json
```

That is all that is needed to run training locally. See `example_jobs.json` in this
folder for a fully annotated config.

---

## Input data format

Training, validation, and validation2 sets are provided as FASTA files. Sequences
must contain only the 20 canonical amino acids:

```
A C D E F G H I K L M N P Q R S T V W Y
```

The model adds BOS/EOS (`\n`) and padding (`?`) tokens internally — do **not**
include them in the FASTA sequences.

---

## JSON config

The config file must have a top-level `"jobs"` list. Each object in the list
describes one independent training run.

### Minimal required fields

| Field | Type | Description |
|-------|------|-------------|
| `name` | string | Unique identifier for this run. Used to name checkpoints and SLURM job. |
| `train_files` | array of strings | Paths to one or more training FASTA files. They are merged into one dataset. |
| `validation_files` | array of strings | Paths to one or more validation FASTA files. |
| `validation2_files` | array of strings | Paths to one or more held-out validation FASTA files (second evaluation set). |
| `checkpoint_root` | string | Root directory where the checkpoint folder will be created. |

### Training hyperparameters (all optional — defaults shown)

| Field | Default | Description |
|-------|---------|-------------|
| `max_iters` | `10000` | Total number of training iterations. |
| `batch_size` | `1024` | Number of sequences per batch. |
| `learning_rate` | `0.001` | Initial learning rate for AdamW. |
| `scheduler_step_size` | `10000` | Step size (in iterations) for the StepLR scheduler (gamma = 0.1). |
| `eval_interval` | `100` | Evaluate and save a checkpoint every N iterations. |
| `eval_batches` | `100` | Number of batches used for each evaluation pass. Set to `-1` to use the full validation set. |
| `log_interval` | `100` | Log training loss to file every N iterations. |
| `seed` | `1337` | Random seed for reproducibility. |
| `num_workers` | `4` | DataLoader worker processes. |

### Model architecture (all optional — defaults shown)

| Field | Default | Description |
|-------|---------|-------------|
| `block_size` | `262` | Maximum sequence length (including BOS/EOS tokens). |
| `n_embd` | `64` | Embedding dimension. |
| `n_head` | `4` | Number of attention heads. `n_embd` must be divisible by `n_head`. |
| `n_layer` | `4` | Number of Transformer layers. |
| `dropout` | `0.1` | Dropout probability applied in attention and MLP blocks. |

### Runtime options (all optional — defaults shown)

| Field | Default | Description |
|-------|---------|-------------|
| `dtype` | `"bfloat16"` | Floating-point precision: `"float32"`, `"bfloat16"`, or `"float16"`. Falls back to `float32` automatically on CPUs or GPUs that do not support bfloat16. |
| `torch_compile` | `true` | Whether to call `torch.compile()` on the model (requires PyTorch ≥ 2.0). |
| `write_aggregated_fastas` | `false` | If `true`, write the merged and shuffled train/validation/validation2 FASTA files into the checkpoint folder for inspection. |

### Fine-tuning from a checkpoint (optional)

| Field | Default | Description |
|-------|---------|-------------|
| `input_checkpoint` | `null` | Path to a `.pt` checkpoint to initialise weights from before training starts. Set to `null` to train from scratch. The model architecture must match the checkpoint dimensions exactly. |

### Training subsampling (optional — mutually exclusive)

| Field | Default | Description |
|-------|---------|-------------|
| `train_sample_size` | `null` | Randomly sample exactly N sequences from the merged training set. Sampling is deterministic for a fixed `seed`. |
| `train_sample_fraction` | `null` | Randomly sample a fraction of the merged training set (e.g. `0.25` for 25%). Must be in `(0, 1]`. |

### Run control

| Field | Default | Description |
|-------|---------|-------------|
| `enabled` | `true` | Set to `false` to skip this job without removing it from the file. |
| `model_name` | `"NTR_GPT"` | Prefix used in checkpoint file names. |

### SLURM-only fields (ignored in local mode)

| Field | Default | Description |
|-------|---------|-------------|
| `time` | `"5:00:00"` | Wall-clock time limit passed to `#SBATCH --time`. |
| `conda_env` | `""` | Conda environment name to activate inside the batch script. |
| `gpus` | `"a100_3g.40gb:1"` | GPU request passed to `#SBATCH --gpus`. **Required for GPU training** — without it the job runs on CPU and the first batch exhausts host RAM (OOM at iteration 0). Override per cluster as needed. |
| `cpus_per_task` | `2` | CPUs per task, passed to `#SBATCH --cpus-per-task`. |
| `gres` | `""` | Alternative GPU request via `#SBATCH --gres` (e.g. `"gpu:a100:1"`). If set, it is used instead of `gpus`. |
| `mem` | `""` | Host RAM allocation passed to `#SBATCH --mem` (e.g. `"32G"`). If omitted, the cluster default is used. |

> **OOM at iteration 0?** Almost always means the job got no GPU and fell back to
> CPU. Make sure `gpus` (or `gres`) requests a GPU — the default already does.

---

## Running locally

Jobs in the JSON are executed **sequentially** in the current process. No SLURM
required — works on any laptop or workstation with PyTorch installed.

```bash
# Run all enabled jobs
protein-gpt -train -json my_jobs.json

# Equivalent long-form
protein-gpt train --json my_jobs.json
```

---

## Running on a SLURM cluster

Add `--slurm` to submit each enabled job as an **independent batch job**. All jobs
land on the cluster at once and run in parallel.

```bash
# Submit (GPU + 2 CPUs are requested by default — see the gpus/cpus_per_task fields)
protein-gpt -train -json my_jobs.json --slurm

# Override GPU / CPUs / memory / partition for all jobs from the command line
protein-gpt -train -json my_jobs.json --slurm --gpus a100:1 --cpus-per-task 4 --mem 32G --partition gpu

# Preview the generated sbatch scripts without submitting
protein-gpt -train -json my_jobs.json --slurm --dry-run
```

The generated batch script for each job:
1. Sets `#SBATCH --job-name`, `--time`, `--cpus-per-task`, `--gpus`, `--output`,
   `--error` (and `--mem`/`--partition`/`--gres` when provided) from the JSON
   fields, with CLI flags taking precedence over JSON values.
2. Sources the conda init script and activates `conda_env` (if set in the JSON).
3. Calls `protein-gpt train --json <abs_path> --job-name <name>` to run exactly
   that one job.

Resource precedence for `gpus`, `cpus_per_task`, `gres`, `mem`, `partition`:
**CLI flag > JSON job field > built-in default**.

SLURM logs are written to `slurm_output/<name>_<job_id>.out` and `.err`.

If the conda init script is at a non-standard path on your cluster, override it:

```bash
protein-gpt -train -json my_jobs.json --slurm \
  --conda-init /opt/conda/etc/profile.d/conda.sh
```

---

## Checkpoint output

Each job writes to:

```
<checkpoint_root>/<model_name>_L<n_layer>_H<n_head>_E<n_embd>/
    training_log.txt          — full iteration-level log
    loss_curve.png            — train / validation / validation2 loss curves
    NTR_GPT_latest.pt         — weights from the most recent eval checkpoint
    NTR_GPT_iter<N>.pt        — weights saved at every eval interval
```

All paths in the JSON are resolved relative to the **working directory** from which
the command is run.

---

## Package layout

```
protein_gpt/
    __init__.py       — exports GPTTransformer and train_from_config
    model.py          — GPTTransformer architecture
    train.py          — training loop and train_from_config(dict)
    cli.py            — protein-gpt entry point
    README.md         — this file
    example_jobs.json — annotated example config
```

The package can also be used as a Python library:

```python
from protein_gpt import train_from_config

train_from_config({
    "name": "my_run",
    "train_files": ["data/train.fasta"],
    "validation_files": ["data/val.fasta"],
    "validation2_files": ["data/held_out.fasta"],
    "checkpoint_root": "checkpoints/my_run",
    "max_iters": 50000,
    "n_embd": 96,
    "n_head": 4,
    "n_layer": 4,
})
```
