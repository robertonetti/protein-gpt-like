"""
Command-line interface (CLI) entry point for the protein-gpt package.

WHAT IT DOES:
    Provides a unified `protein-gpt` command with subcommands for all major
    operations: training, sampling, ILMC sampling, steered ILMC, and scoring.
    Each subcommand reads a JSON config file that lists one or more jobs.
    Jobs can be run locally (sequentially) or submitted to a SLURM cluster
    as independent batch jobs.

SUBCOMMANDS:
    train      — Train a GPTTransformer from FASTA files.
    sample     — Generate sequences autoregressively from a checkpoint.
    sample_mc  — Generate sequences via Iterative Lookback Monte Carlo (ILMC).
    steer      — Generate sequences via steered ILMC (two-model mode).
    score      — Score sequences from FASTA files with a checkpoint.

LOCAL USAGE:
    protein-gpt train      -json training_jobs.json
    protein-gpt sample     -json sample_jobs.json
    protein-gpt sample_mc  -json sample_mc_jobs.json
    protein-gpt steer      -json steer_jobs.json
    protein-gpt score      -json score_jobs.json

SLURM USAGE (each enabled job is submitted as a separate sbatch job):
    protein-gpt train  -json training_jobs.json --slurm
    protein-gpt sample -json sample_jobs.json   --slurm --gpus a100:1 --cpus-per-task 2

ALGORITHM:
    1. Parse the subcommand and any flags (--slurm, --gpus, etc.) from argv.
    2. Load the JSON file and extract the "jobs" list.
    3. For each enabled job:
         Local mode:  call the corresponding *_from_config() function directly.
         SLURM mode:  generate an sbatch shell script and submit via `sbatch`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .train     import train_from_config
from .sample    import sample_from_config
from .sample_mc import sample_mc_from_config
from .steer     import steer_from_config
from .score     import score_from_config

# Default GPU and CPU counts for SLURM submissions.
# Without a GPU request the job falls back to CPU only, which causes OOM on large batches.
DEFAULT_GPUS          = "a100_3g.40gb:1"
DEFAULT_CPUS_PER_TASK = 2


# ---------------------------------------------------------------------------
# Argument parser construction
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with one subparser per subcommand."""
    parser = argparse.ArgumentParser(
        prog="protein-gpt",
        description="GPT-style autoregressive protein language model trainer.",
    )
    subparsers = parser.add_subparsers(dest="command")

    # ---- train subcommand ----
    train_parser = subparsers.add_parser("train", help="Run training jobs from a JSON config file.")
    train_parser.add_argument(
        "-json", "--json",
        type=Path,
        required=True,
        metavar="CONFIG",
        help="Path to training_jobs.json with one or more job definitions.",
    )
    train_parser.add_argument(
        "--job-name",
        type=str,
        default=None,
        metavar="NAME",
        help="Run only the named job from the JSON. Used internally by --slurm.",
    )
    _add_slurm_group(train_parser)

    # ---- sample subcommand ----
    sample_parser = subparsers.add_parser("sample", help="Sample sequences from trained checkpoints.")
    sample_parser.add_argument(
        "-json", "--json",
        type=Path,
        required=True,
        metavar="CONFIG",
        help="Path to sample_jobs.json with one or more sampling job definitions.",
    )
    sample_parser.add_argument(
        "--job-name",
        type=str,
        default=None,
        metavar="NAME",
        help="Run only the named job from the JSON. Used internally by --slurm.",
    )
    _add_slurm_group(sample_parser)

    # ---- sample_mc subcommand ----
    sample_mc_parser = subparsers.add_parser(
        "sample_mc",
        help="Sample sequences via Iterative Lookback Monte Carlo (ILMC).",
    )
    sample_mc_parser.add_argument(
        "-json", "--json",
        type=Path,
        required=True,
        metavar="CONFIG",
        help="Path to sample_mc_jobs.json with one or more ILMC sampling job definitions.",
    )
    sample_mc_parser.add_argument(
        "--job-name",
        type=str,
        default=None,
        metavar="NAME",
        help="Run only the named job from the JSON. Used internally by --slurm.",
    )
    _add_slurm_group(sample_mc_parser)

    # ---- steer subcommand ----
    steer_parser = subparsers.add_parser(
        "steer",
        help="Sample via ILMC with a second checkpoint as steering potential.",
    )
    steer_parser.add_argument(
        "-json", "--json",
        type=Path,
        required=True,
        metavar="CONFIG",
        help="Path to steer_jobs.json with one or more steered ILMC job definitions.",
    )
    steer_parser.add_argument(
        "--job-name",
        type=str,
        default=None,
        metavar="NAME",
        help="Run only the named job from the JSON. Used internally by --slurm.",
    )
    _add_slurm_group(steer_parser)

    # ---- score subcommand ----
    score_parser = subparsers.add_parser(
        "score",
        help="Score sequences from FASTA files with a trained checkpoint.",
    )
    score_parser.add_argument(
        "-json", "--json",
        type=Path,
        required=True,
        metavar="CONFIG",
        help="Path to score_jobs.json with one or more scoring job definitions.",
    )
    score_parser.add_argument(
        "--job-name",
        type=str,
        default=None,
        metavar="NAME",
        help="Run only the named job from the JSON. Used internally by --slurm.",
    )
    _add_slurm_group(score_parser)

    return parser


def _add_slurm_group(subparser: argparse.ArgumentParser) -> None:
    """Attach a shared SLURM argument group to a subparser.

    These flags control how jobs are submitted to the cluster when --slurm is used.
    """
    g = subparser.add_argument_group("SLURM options")
    g.add_argument(
        "--slurm",
        action="store_true",
        help="Submit each enabled job as an independent SLURM batch job instead of running locally.",
    )
    g.add_argument(
        "--partition",
        type=str,
        default="",
        metavar="NAME",
        help="SLURM partition (--partition). Leave empty to use cluster default.",
    )
    g.add_argument(
        "--gres",
        type=str,
        default=None,
        metavar="SPEC",
        help="SLURM generic resources (--gres), e.g. 'gpu:a100:1'. Overrides the JSON 'gres' field.",
    )
    g.add_argument(
        "--gpus",
        type=str,
        default=None,
        metavar="SPEC",
        help=(
            f"SLURM GPU request (--gpus), e.g. 'a100:1'. Overrides the JSON 'gpus' field. "
            f"Default when neither is set: '{DEFAULT_GPUS}'."
        ),
    )
    g.add_argument(
        "--cpus-per-task",
        type=int,
        default=None,
        metavar="N",
        help=(
            f"SLURM CPUs per task (--cpus-per-task). Overrides the JSON 'cpus_per_task' field. "
            f"Default when neither is set: {DEFAULT_CPUS_PER_TASK}."
        ),
    )
    g.add_argument(
        "--mem",
        type=str,
        default=None,
        metavar="SIZE",
        help="SLURM host RAM request (--mem), e.g. '32G'. Overrides the JSON 'mem' field.",
    )
    g.add_argument(
        "--conda-init",
        type=str,
        default="/software/python/anaconda3/etc/profile.d/conda.sh",
        metavar="PATH",
        help="Path to conda.sh to source before activating the environment in the batch script.",
    )
    g.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the sbatch scripts without actually submitting them.",
    )


# ---------------------------------------------------------------------------
# JSON config loading
# ---------------------------------------------------------------------------

def _load_jobs(json_path: Path) -> list[dict]:
    """Parse a JSON config file and return the list of job definitions.

    Expected format:
        { "jobs": [ { "name": "...", "enabled": true, ... }, ... ] }
    """
    if not json_path.exists():
        sys.exit(f"Config file not found: {json_path}")
    config = json.loads(json_path.read_text(encoding="utf-8"))
    jobs   = config.get("jobs")
    if not isinstance(jobs, list):
        sys.exit("JSON config must contain a top-level 'jobs' list.")
    return jobs


# ---------------------------------------------------------------------------
# Local job runners
# ---------------------------------------------------------------------------

def _run_local_train(json_path: Path, jobs: list[dict], job_name: str | None) -> None:
    """Run all enabled training jobs locally, in the current process."""
    ran = 0
    for idx, job in enumerate(jobs, start=1):
        name = job.get("name", f"<job {idx}>")
        if job_name is not None and name != job_name:
            continue   # skip jobs that don't match the requested name
        if not job.get("enabled", True):
            if job_name is None:
                print(f"Skipping disabled job #{idx}: {name}")
            continue
        print(f"[{idx}/{len(jobs)}] Starting training job: {name}")
        train_from_config(job)   # delegate to the actual training logic
        ran += 1

    if job_name is not None and ran == 0:
        sys.exit(f"No training job named '{job_name}' found (or it is disabled).")
    if job_name is None:
        print(f"Done. Ran {ran} training job(s).")


def _run_local_sample_mc(json_path: Path, jobs: list[dict], job_name: str | None) -> None:
    """Run all enabled ILMC sampling jobs locally."""
    ran = 0
    for idx, job in enumerate(jobs, start=1):
        name = job.get("name", f"<job {idx}>")
        if job_name is not None and name != job_name:
            continue
        if not job.get("enabled", True):
            if job_name is None:
                print(f"Skipping disabled job #{idx}: {name}")
            continue
        print(f"[{idx}/{len(jobs)}] Starting ILMC sampling job: {name}")
        sample_mc_from_config(job)   # delegate to the ILMC sampling logic
        ran += 1

    if job_name is not None and ran == 0:
        sys.exit(f"No ILMC sampling job named '{job_name}' found (or it is disabled).")
    if job_name is None:
        print(f"Done. Ran {ran} ILMC sampling job(s).")


def _run_local_steer(json_path: Path, jobs: list[dict], job_name: str | None) -> None:
    """Run all enabled steered ILMC jobs locally."""
    ran = 0
    for idx, job in enumerate(jobs, start=1):
        name = job.get("name", f"<job {idx}>")
        if job_name is not None and name != job_name:
            continue
        if not job.get("enabled", True):
            if job_name is None:
                print(f"Skipping disabled job #{idx}: {name}")
            continue
        print(f"[{idx}/{len(jobs)}] Starting steered ILMC job: {name}")
        steer_from_config(job)   # delegate to the steered ILMC logic
        ran += 1

    if job_name is not None and ran == 0:
        sys.exit(f"No steered ILMC job named '{job_name}' found (or it is disabled).")
    if job_name is None:
        print(f"Done. Ran {ran} steered ILMC job(s).")


def _run_local_score(json_path: Path, jobs: list[dict], job_name: str | None) -> None:
    """Run all enabled scoring jobs locally."""
    ran = 0
    for idx, job in enumerate(jobs, start=1):
        name = job.get("name", f"<job {idx}>")
        if job_name is not None and name != job_name:
            continue
        if not job.get("enabled", True):
            if job_name is None:
                print(f"Skipping disabled job #{idx}: {name}")
            continue
        print(f"[{idx}/{len(jobs)}] Starting scoring job: {name}")
        score_from_config(job)   # delegate to the scoring logic
        ran += 1

    if job_name is not None and ran == 0:
        sys.exit(f"No scoring job named '{job_name}' found (or it is disabled).")
    if job_name is None:
        print(f"Done. Ran {ran} scoring job(s).")


def _run_local_sample(json_path: Path, jobs: list[dict], job_name: str | None) -> None:
    """Run all enabled standard sampling jobs locally."""
    ran = 0
    for idx, job in enumerate(jobs, start=1):
        name = job.get("name", f"<job {idx}>")
        if job_name is not None and name != job_name:
            continue
        if not job.get("enabled", True):
            if job_name is None:
                print(f"Skipping disabled job #{idx}: {name}")
            continue
        print(f"[{idx}/{len(jobs)}] Starting sampling job: {name}")
        sample_from_config(job)   # delegate to the sampling logic
        ran += 1

    if job_name is not None and ran == 0:
        sys.exit(f"No sampling job named '{job_name}' found (or it is disabled).")
    if job_name is None:
        print(f"Done. Ran {ran} sampling job(s).")


# ---------------------------------------------------------------------------
# SLURM submission helpers
# ---------------------------------------------------------------------------

def _resolve(cli_value, job: dict, key: str, default=None):
    """Resolve a configuration value with priority: CLI > JSON job field > default.

    Args:
        cli_value: Value passed from the CLI (None if not given).
        job:       The JSON job dictionary.
        key:       Key to look up in the job dict.
        default:   Fallback value if neither CLI nor JSON provides one.
    """
    if cli_value is not None:
        return cli_value                     # CLI overrides everything
    if job.get(key) not in (None, ""):
        return job[key]                      # JSON job field is second priority
    return default                           # fall back to hardcoded default


def _build_sbatch_script(
    job:        dict,
    json_path:  Path,
    args:       argparse.Namespace,
    subcommand: str,
) -> str:
    """Generate an sbatch shell script string for a single job.

    The script:
    1. Sets SLURM directives (#SBATCH) for resources, time limit, etc.
    2. Optionally activates a conda environment.
    3. Calls `protein-gpt <subcommand> -json <path> --job-name <name>` to run
       only the specific job from the JSON file.

    Args:
        job:        The JSON job dictionary.
        json_path:  Path to the JSON config file (resolved to absolute path).
        args:       Parsed CLI namespace (for SLURM override flags).
        subcommand: The protein-gpt subcommand string (e.g. "train", "sample").

    Returns:
        The full bash script as a string (suitable for passing to sbatch via stdin).
    """
    name       = job.get("name", "unnamed")
    time_limit = job.get("time", "5:00:00")   # default wall time
    conda_env  = job.get("conda_env", "")     # conda environment to activate (optional)
    conda_init = args.conda_init

    # Resolve resource requests: CLI flag > JSON field > hardcoded default
    partition     = _resolve(args.partition or None, job, "partition")
    mem           = _resolve(args.mem, job, "mem")
    cpus_per_task = _resolve(args.cpus_per_task, job, "cpus_per_task", DEFAULT_CPUS_PER_TASK)

    # gres and gpus are two different ways to request a GPU on SLURM.
    # If gres is specified (CLI or JSON), use it; otherwise fall back to --gpus.
    gres = _resolve(args.gres, job, "gres")
    gpus = _resolve(args.gpus, job, "gpus", None if gres else DEFAULT_GPUS)

    # Build the SLURM directive lines
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name=NTR_{name}",
        f"#SBATCH --output=slurm_output/{name}_%j.out",   # stdout: job_name_<jobid>.out
        f"#SBATCH --error=slurm_output/{name}_%j.err",    # stderr: job_name_<jobid>.err
        "#SBATCH --nodes=1",
        f"#SBATCH --cpus-per-task={cpus_per_task}",
        f"#SBATCH --time={time_limit}",
    ]
    if gres:
        lines.append(f"#SBATCH --gres={gres}")    # generic resource (e.g. GPU via gres)
    if gpus:
        lines.append(f"#SBATCH --gpus={gpus}")    # GPU request via --gpus
    if mem:
        lines.append(f"#SBATCH --mem={mem}")      # host RAM
    if partition:
        lines.append(f"#SBATCH --partition={partition}")

    # Script body
    lines += [
        "",
        "set -euo pipefail",   # exit on error, undefined variable, or pipe failure
        "",
        # Change to the submission directory if running under SLURM
        '[ -n "${SLURM_SUBMIT_DIR:-}" ] && cd "$SLURM_SUBMIT_DIR"',
        "",
    ]

    # Optionally activate a conda environment
    if conda_env:
        lines += [
            f'if [ -f "{conda_init}" ]; then',
            f'  source "{conda_init}"',
            f'  conda activate "{conda_env}"',
            "fi",
            "",
        ]

    # The actual protein-gpt command, using an absolute JSON path for portability
    abs_json = json_path.resolve()
    lines.append(f'protein-gpt {subcommand} -json "{abs_json}" --job-name "{name}"')

    return "\n".join(lines) + "\n"


def _submit_slurm(
    json_path:  Path,
    jobs:       list[dict],
    args:       argparse.Namespace,
    dry_run:    bool,
    subcommand: str,
) -> None:
    """Submit all enabled jobs to SLURM via `sbatch`.

    Creates the slurm_output/ directory if it doesn't exist.
    In dry-run mode, prints the scripts without submitting.
    """
    Path("slurm_output").mkdir(exist_ok=True)   # ensure log directory exists
    submitted = 0

    for idx, job in enumerate(jobs, start=1):
        name = job.get("name", f"<job {idx}>")
        if not job.get("enabled", True):
            print(f"Skipping disabled job #{idx}: {name}")
            continue

        # Generate the sbatch script for this job
        script = _build_sbatch_script(job, json_path, args, subcommand)

        if dry_run:
            # Print the script instead of submitting (useful for debugging)
            print(f"--- DRY RUN: job #{idx} '{name}' ---")
            print(script)
            continue

        # Submit the script to SLURM by piping it to sbatch's stdin
        result = subprocess.run(
            ["sbatch"],
            input=script,
            text=True,
            capture_output=True,
        )
        if result.returncode != 0:
            print(f"ERROR submitting '{name}': {result.stderr.strip()}", file=sys.stderr)
        else:
            print(f"Submitted '{name}': {result.stdout.strip()}")
            submitted += 1

    if not dry_run:
        print(f"Done. Submitted {submitted} job(s).")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse command-line arguments and dispatch to the appropriate handler.

    Supports two syntaxes for specifying the subcommand:
        protein-gpt train  -json ...    (canonical form)
        protein-gpt -train -json ...    (legacy alias form, for backward compat)
    """
    # Map legacy flag-style aliases (e.g. -train) to the canonical subcommand string
    _ALIASES = {
        "--train":     "train",
        "-train":      "train",
        "--sample":    "sample",
        "-sample":     "sample",
        "--sample_mc": "sample_mc",
        "-sample_mc":  "sample_mc",
        "--sample-mc": "sample_mc",
        "-sample-mc":  "sample_mc",
        "--steer":     "steer",
        "-steer":      "steer",
        "--score":     "score",
        "-score":      "score",
    }
    _SUBCOMMANDS = ("train", "sample", "sample_mc", "steer", "score")

    raw = sys.argv[1:]
    normalized: list[str] = []

    # Translate any legacy alias to the canonical subcommand and prepend it
    for tok in raw:
        if tok in _ALIASES:
            normalized.insert(0, _ALIASES[tok])   # subcommand must come first
        else:
            normalized.append(tok)

    # If no recognized subcommand is found, show help and exit
    if not normalized or normalized[0] not in _SUBCOMMANDS:
        _build_parser().print_help()
        sys.exit(0)

    sys.argv[1:] = normalized   # rewrite argv so argparse sees the canonical form
    args = _build_parser().parse_args()

    # ---- Dispatch to the correct local runner or SLURM submitter ----
    if args.command == "train":
        jobs = _load_jobs(args.json)
        if args.slurm:
            _submit_slurm(args.json, jobs, args, args.dry_run, subcommand="train")
        else:
            _run_local_train(args.json, jobs, args.job_name)

    elif args.command == "sample":
        jobs = _load_jobs(args.json)
        if args.slurm:
            _submit_slurm(args.json, jobs, args, args.dry_run, subcommand="sample")
        else:
            _run_local_sample(args.json, jobs, args.job_name)

    elif args.command == "sample_mc":
        jobs = _load_jobs(args.json)
        if args.slurm:
            _submit_slurm(args.json, jobs, args, args.dry_run, subcommand="sample_mc")
        else:
            _run_local_sample_mc(args.json, jobs, args.job_name)

    elif args.command == "steer":
        jobs = _load_jobs(args.json)
        if args.slurm:
            _submit_slurm(args.json, jobs, args, args.dry_run, subcommand="steer")
        else:
            _run_local_steer(args.json, jobs, args.job_name)

    elif args.command == "score":
        jobs = _load_jobs(args.json)
        if args.slurm:
            _submit_slurm(args.json, jobs, args, args.dry_run, subcommand="score")
        else:
            _run_local_score(args.json, jobs, args.job_name)


if __name__ == "__main__":
    main()
