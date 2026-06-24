# Monte Carlo Sampling and Steering — Technical Implementation

This document describes the Iterative Lookback Monte Carlo (ILMC) algorithm and the
steering-by-checkpoint method implemented in `protein_gpt/mc.py`, `sample_mc.py`, and `steer.py`.
The approach is adapted from the [pLM-steer-ILMC](https://github.com/FrancescoCalvanese/pLM-steer-ILMC)
framework.

---

## 1. Standard autoregressive sampling (baseline)

In ordinary sampling (`-sample`), tokens are drawn left-to-right from:

```
q(xᵢ | x<i) = softmax(logits / T)_xᵢ
```

where `T` is the temperature and `logits = model([BOS, x₁, …, xᵢ₋₁])[-1]`.
The model generates BOS → aa₁ → aa₂ → … → EOS sequentially. There is no correction
step: the first draw is accepted unconditionally.

---

## 2. Iterative Lookback Monte Carlo (ILMC)

### 2.1 Motivation

Ordinary sampling produces sequences distributed as `q^β(x) ∝ p(x)^β` (with β=1/T).
ILMC targets a corrected distribution without the partition-function distortion
introduced by temperature scaling, while still allowing the sampler to explore by
choosing a β ≠ 1.

### 2.2 Token representation

```
Column layout of MCMCState.tokens  (shape B × max_col):
  col 0          = BOS  (fixed, never resampled)
  col 1 .. N    = generated amino acids  (N = len(sequence))
  col N+1        = EOS  (when sequence finishes; counted in lengths[i])
  col N+2 ..    = PAD   (zero everywhere)

lengths[i]  = total tokens placed at cols 1..lengths[i], INCLUDING EOS
finished[i] = True once EOS appears
```

### 2.3 Two probability distributions

At every step the model is queried for **two** probability distributions:

| Symbol | Formula | Role |
|--------|---------|------|
| `p(xᵢ\|x<i)` | `softmax(logits)` | base model distribution (β = 1) |
| `q(xᵢ\|x<i)` | `softmax(β · logits)` | sampling distribution (β-scaled) |

Tokens are **sampled from q**, but both log-probabilities are stored.

### 2.4 State

```python
@dataclass
class MCMCState:
    tokens:      Tensor  # (B, max_col) token IDs
    legacy_lp:   Tensor  # (B, max_col) log p(xᵢ|x<i) under β=1
    sampling_lp: Tensor  # (B, max_col) log q(xᵢ|x<i) under β-scaled
    lengths:     Tensor  # (B,) long — total tokens placed (incl. EOS)
    finished:    Tensor  # (B,) bool  — True once EOS generated
```

Positions with no generated token carry `lp = 0`, so summing over the entire row
automatically gives the correct marginal.

### 2.5 Energy function

```
E(x) = -β · Σᵢ log p(xᵢ | x<i)   +   Σᵢ log q(xᵢ | x<i)
       ─────────────────────────────   ──────────────────────
         likelihood term (β=1)          importance correction
```

The importance correction accounts for the fact that tokens were drawn from q, not p.
Together the two terms implement a proper statistical correction so that the stationary
distribution of the chain is proportional to `p(x)`, regardless of β.

Without the importance correction the chain would converge to `q(x) ∝ p(x)^β`.

### 2.6 Algorithm

```
Initialise:  state ← { BOS }  for all B sequences

for iter = 1 … num_iters:
    ┌── Phase 1: Block generation ──────────────────────────────────────────┐
    │  for step = 1 … mc_block_size:                                         │
    │      next_tok ~ q(· | x<current)     for each unfinished sequence      │
    │      record legacy_lp and sampling_lp for next_tok                     │
    │      append next_tok to sequence                                        │
    └───────────────────────────────────────────────────────────────────────┘
    ┌── Phase 2: MCMC resampling ────────────────────────────────────────────┐
    │  e_current ← E(state)                                                   │
    │  for resample = 1 … num_resamples:                                      │
    │      m ~ Uniform{1, …, window_size}                                     │
    │      proposal ← resample_last_m_tokens(state, m)                       │
    │      e_proposal ← E(proposal)                                           │
    │      log α ← clamp(e_current − e_proposal, max=0)                      │
    │      u ~ Uniform(0,1)                                                   │
    │      if u < exp(log α):  state ← proposal ;  e_current ← e_proposal    │
    └───────────────────────────────────────────────────────────────────────┘
    if all sequences finished: break

return state
```

`num_iters = ceil(max_sequence_length / mc_block_size)`.

### 2.7 Lookback resampling (key operation)

For each sequence i with `lengths[i]` tokens generated:

```
resample_start[i] = max(1, lengths[i] + 1 − m)
```

- Columns `1 … resample_start[i] − 1` are **kept** unchanged.
- Columns `resample_start[i] … lengths[i]` are **cleared** and **regenerated**
  autoregressively from the base model (β-scaled).

The per-sequence start position varies (shorter sequences look back further relative
to their length). The implementation processes positions column-by-column in ascending
order, gating generation with an `active` boolean mask so inactive sequences keep
their original tokens at each column.

### 2.8 Metropolis-Hastings acceptance

```
log α = clamp(E_current − E_proposal,  max = 0)
accept with probability  min(1, exp(log α))
```

- If `E_proposal < E_current` (proposal has lower energy = higher target
  probability): always accept (`log α ≥ 0`, clamped to 0 → prob = 1).
- If `E_proposal > E_current`: accept with probability `exp(E_current − E_proposal) < 1`.

The MH step guarantees detailed balance with respect to the target distribution
`π(x) ∝ exp(−E(x)) ∝ p(x)`.

### 2.9 Hyperparameters

| Parameter | Typical range | Effect |
|-----------|--------------|--------|
| `beta` (β) | 0.5 – 2.6 | Sharpness of sampling distribution. β > 1 concentrates mass near high-likelihood sequences; β < 1 broadens it. β = 1 recovers ordinary sampling. |
| `mc_block_size` | 1 – 5 | Tokens generated before each resampling phase. Smaller = finer-grained MCMC but more overhead. |
| `window_size` | 1 – 50 | Maximum lookback depth m. Larger = more exploratory proposals but potentially lower acceptance rates. |
| `num_resamples` | 5 – 30 | MH iterations per block. More = better mixing at the cost of compute. |

---

## 3. Steering by a second checkpoint

### 3.1 Concept

A second (steering) model `p_steer` is used as an additional **potential** in the
energy function. Tokens are still sampled from the base model only; the steering model
biases which proposals are accepted.

Energy with steering:

```
E_steer(x) = −β · Σᵢ log p_base(xᵢ | x<i)
            +      Σᵢ log q_base(xᵢ | x<i)
            − λ  · Σᵢ log p_steer(xᵢ | x<i)
            ─────────────────────────────────
               steering potential (maximised)
```

The MH acceptance ratio becomes:

```
log α = clamp(E_steer_current − E_steer_proposal,  max = 0)
```

Sequences with higher log-likelihood under the steering model have lower energy →
they are accepted more often → the chain converges toward sequences that are likely
under **both** models.

### 3.2 Interpretation

`λ = 0`  → plain ILMC (steering model ignored).  
`λ = 1`  → equal weight on base and steering likelihoods.  
`λ >> 1` → strong steering; sequences close to the steering model's distribution are
           strongly favoured. High λ reduces acceptance rates and diversity.

The base and steering models may have different architectures (separate `n_embd`,
`n_head`, `n_layer` fields in the JSON config).

### 3.3 Algorithm differences from plain ILMC

During **block generation**, for every new token at position `col`:
1. Run forward pass of the **base** model → sample `next_tok ~ q_base`.
2. Run forward pass of the **steering** model (same context) → record `log p_steer(next_tok | x<col)`.
3. Store `legacy_lp`, `sampling_lp`, and `steer_lp` for the position.

During **lookback resampling**, for the regenerated tail:
- Both models are queried at every position.
- Proposal `steer_lp` is updated for resampled positions, kept for unchanged positions.

The MH step uses `energy_steered(state, beta, steer_lp, lambda_steer)` for both
current and proposal energies, then selects from `(state, steer_lp)` accordingly.

---

## 4. Output format

Both `sample_mc` and `steer` write two files to `output_dir/`:

### `samples.fasta`

```
>sequence_1 length=183 log_likelihood=-312.847291 log_likelihood_per_token=-1.698624
MKLVTARQNLV...
```

For `steer`, the header additionally contains:
```
steer_log_likelihood=-298.112345 steer_log_likelihood_per_token=-1.628480
```

### `samples.csv`

| Column | Description |
|--------|-------------|
| `header` | `sequence_N` |
| `sequence` | Amino acid string (no BOS/EOS) |
| `length` | Number of amino acids |
| `log_likelihood` | `Σ log p_base(xᵢ | x<i)` under β=1, including EOS |
| `log_likelihood_per_token` | Above ÷ (length + 1) |
| `steer_log_likelihood` | *(steer only)* `Σ log p_steer(xᵢ | x<i)` |
| `steer_log_likelihood_per_token` | *(steer only)* Above ÷ (length + 1) |

`log_likelihood` is the **base model** log-likelihood at β=1, computed from the
`legacy_lp` tensor tracked during MCMC. It is directly comparable to the
`log_likelihood` column from plain `-sample` output.

---

## 5. Implementation files

| File | Role |
|------|------|
| `protein_gpt/mc.py` | Core ILMC engine: `MCMCState`, energy functions, `_gen_one_token`, `_build_proposal`, `_mh_step`, `run_ilmc_batch`, `run_ilmc_steered_batch`, `decode_state` |
| `protein_gpt/sample_mc.py` | Config parsing, model loading, batch loop, output writing for `-sample_mc` |
| `protein_gpt/steer.py` | Same as above for `-steer`; loads two models, adds `steer_log_likelihood` columns |
| `protein_gpt/example_sample_mc.json` | Annotated multi-job example for `-sample_mc` |
| `protein_gpt/example_steer.json` | Annotated multi-job example for `-steer` |

---

## 6. Relationship to pLM-steer-ILMC

The algorithm is a re-implementation of the ILMC method from
[pLM-steer-ILMC](https://github.com/FrancescoCalvanese/pLM-steer-ILMC), adapted to:

- The `GPTTransformer` architecture used in this package (decoder-only, rotary embeddings).
- The package's character-level vocabulary (`ACDEFGHIKLMNPQRSTVWY` + `\n` BOS/EOS + `?` PAD).
- PyTorch batched computation throughout (no per-sequence Python loops during generation).
- JSON-driven multi-job configuration compatible with the existing SLURM submission pipeline.

The steering potential in pLM-steer-ILMC can take many forms (sequence alignment scores,
thermostability enrichment ratios, classifier outputs). Here we implement the simplest
and most general form: **the log-likelihood of a second language model checkpoint**,
which can represent any family or property encoded in that model.
