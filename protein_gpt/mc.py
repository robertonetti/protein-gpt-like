"""
Iterative Lookback Monte Carlo (ILMC) engine.

Energy function:
    E(x) = -β · Σ log p(xᵢ | x<i)      base model (β=1), summed over generated tokens
           + Σ log q(xᵢ | x<i)           importance correction (q is β-scaled)
           - λ · Σ log p_steer(xᵢ | x<i) optional steering model potential

Metropolis-Hastings acceptance:
    α = min(1, exp(E_current - E_proposal))

Algorithm (one outer iteration):
  1. Generate mc_block_size tokens autoregressively (β-scaled sampling).
  2. For num_resamples steps:
       a. Draw lookback depth m ~ Uniform(1, window_size).
       b. Resample the last m tokens of each sequence.
       c. Accept/reject proposal via MH criterion.
  3. Repeat until max_seq_len tokens generated.

Column layout inside MCMCState.tokens  (shape B × max_col):
    col 0          = BOS token (fixed)
    col 1..N       = generated tokens (amino acids, then EOS at col N for finished seqs)
    col N+1..      = PAD (unused)
  lengths[i]      = N  (total generated tokens, INCLUDING EOS if sequence has finished)
  finished[i]     = True once EOS has been generated at col lengths[i]
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .model import GPTTransformer


@dataclass
class MCMCState:
    tokens:      torch.LongTensor   # (B, max_col)
    legacy_lp:   torch.Tensor       # (B, max_col)  log p under β=1;     0 at BOS/PAD
    sampling_lp: torch.Tensor       # (B, max_col)  log q under β-scaled; 0 at BOS/PAD
    lengths:     torch.LongTensor   # (B,)  generated tokens placed (incl. EOS if any)
    finished:    torch.BoolTensor   # (B,)  True once EOS was placed


# ---------------------------------------------------------------------------
# Energy functions
# ---------------------------------------------------------------------------

def energy(state: MCMCState, beta: float) -> torch.Tensor:
    """E = -β·Σlog_p + Σlog_q   shape (B,)"""
    return -beta * state.legacy_lp.sum(1) + state.sampling_lp.sum(1)


def energy_steered(
    state: MCMCState,
    beta: float,
    steer_lp: torch.Tensor,
    lambda_steer: float,
) -> torch.Tensor:
    """E = -β·Σlog_p + Σlog_q - λ·Σlog_p_steer   shape (B,)"""
    return energy(state, beta) - lambda_steer * steer_lp.sum(1)


# ---------------------------------------------------------------------------
# State initialisation
# ---------------------------------------------------------------------------

def _init_state(B: int, max_col: int, bos_eos_id: int, pad_id: int, device: torch.device) -> MCMCState:
    tokens = torch.full((B, max_col), pad_id, dtype=torch.long, device=device)
    tokens[:, 0] = bos_eos_id
    return MCMCState(
        tokens      = tokens,
        legacy_lp   = torch.zeros(B, max_col, device=device),
        sampling_lp = torch.zeros(B, max_col, device=device),
        lengths     = torch.zeros(B, dtype=torch.long, device=device),
        finished    = torch.zeros(B, dtype=torch.bool, device=device),
    )


# ---------------------------------------------------------------------------
# Single-token generation
# ---------------------------------------------------------------------------

@torch.inference_mode()
def _gen_one_token(
    model: GPTTransformer,
    state: MCMCState,
    beta: float,
    pad_id: int,
    bos_eos_id: int,
    ctx_size: int,
    device: torch.device,
    generator: torch.Generator,
) -> MCMCState:
    """Append one token to every unfinished sequence."""
    B, max_col = state.tokens.shape
    col = int(state.lengths.max().item()) + 1
    if col >= max_col:
        return state

    ctx_start = max(0, col - ctx_size)
    x = state.tokens[:, ctx_start:col]

    logits = model(x)["logits"][:, -1, :]
    p_leg  = F.softmax(logits, dim=-1)
    p_smp  = F.softmax(beta * logits, dim=-1)

    new_tok = torch.multinomial(p_smp, 1, generator=generator).squeeze(1)
    ll = p_leg.gather(1, new_tok.unsqueeze(1)).squeeze(1).clamp(min=1e-40).log()
    sl = p_smp.gather(1, new_tok.unsqueeze(1)).squeeze(1).clamp(min=1e-40).log()

    pad_t = new_tok.new_full(new_tok.shape, pad_id)
    zero  = torch.zeros_like(ll)
    new_tok = torch.where(state.finished, pad_t,  new_tok)
    ll      = torch.where(state.finished, zero,   ll)
    sl      = torch.where(state.finished, zero,   sl)

    new_tokens   = state.tokens.clone();      new_tokens[:, col]   = new_tok
    new_legacy   = state.legacy_lp.clone();   new_legacy[:, col]   = ll
    new_sampling = state.sampling_lp.clone(); new_sampling[:, col] = sl
    new_lengths  = state.lengths + (~state.finished).long()
    new_finished = state.finished | (new_tok == bos_eos_id) | (new_tok == pad_id)

    return MCMCState(new_tokens, new_legacy, new_sampling, new_lengths, new_finished)


@torch.inference_mode()
def _gen_one_token_steered(
    base_model:  GPTTransformer,
    steer_model: GPTTransformer,
    state:       MCMCState,
    steer_lp:    torch.Tensor,
    beta:        float,
    pad_id:      int,
    bos_eos_id:  int,
    ctx_size:    int,
    device:      torch.device,
    generator:   torch.Generator,
) -> tuple[MCMCState, torch.Tensor]:
    """Like _gen_one_token but also updates steer_lp for the new position."""
    B, max_col = state.tokens.shape
    col = int(state.lengths.max().item()) + 1
    if col >= max_col:
        return state, steer_lp

    ctx_start = max(0, col - ctx_size)
    x = state.tokens[:, ctx_start:col]

    logits = base_model(x)["logits"][:, -1, :]
    p_leg  = F.softmax(logits, dim=-1)
    p_smp  = F.softmax(beta * logits, dim=-1)

    new_tok = torch.multinomial(p_smp, 1, generator=generator).squeeze(1)
    ll = p_leg.gather(1, new_tok.unsqueeze(1)).squeeze(1).clamp(min=1e-40).log()
    sl = p_smp.gather(1, new_tok.unsqueeze(1)).squeeze(1).clamp(min=1e-40).log()

    steer_logits = steer_model(x)["logits"][:, -1, :]
    steer_p = F.softmax(steer_logits, dim=-1)
    steer_l = steer_p.gather(1, new_tok.unsqueeze(1)).squeeze(1).clamp(min=1e-40).log()

    pad_t = new_tok.new_full(new_tok.shape, pad_id)
    zero  = torch.zeros_like(ll)
    new_tok = torch.where(state.finished, pad_t, new_tok)
    ll      = torch.where(state.finished, zero,  ll)
    sl      = torch.where(state.finished, zero,  sl)
    steer_l = torch.where(state.finished, zero,  steer_l)

    new_tokens   = state.tokens.clone();      new_tokens[:, col]   = new_tok
    new_legacy   = state.legacy_lp.clone();   new_legacy[:, col]   = ll
    new_sampling = state.sampling_lp.clone(); new_sampling[:, col] = sl
    new_slp      = steer_lp.clone();          new_slp[:, col]      = steer_l
    new_lengths  = state.lengths + (~state.finished).long()
    new_finished = state.finished | (new_tok == bos_eos_id) | (new_tok == pad_id)

    return (
        MCMCState(new_tokens, new_legacy, new_sampling, new_lengths, new_finished),
        new_slp,
    )


# ---------------------------------------------------------------------------
# Proposal construction (lookback resampling)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def _build_proposal(
    model:          GPTTransformer,
    state:          MCMCState,
    m:              int,
    beta:           float,
    pad_id:         int,
    bos_eos_id:     int,
    ctx_size:       int,
    device:         torch.device,
    generator:      torch.Generator,
    steer_model:    GPTTransformer | None = None,
    curr_steer_lp:  torch.Tensor  | None = None,
) -> tuple[MCMCState, torch.Tensor | None]:
    """
    Create an MCMC proposal by resampling the last m tokens of each sequence.

    For sequence i with lengths[i] generated tokens at cols 1..lengths[i]:
      resample_start[i] = max(1, lengths[i] + 1 - m)
      cols < resample_start[i] are kept unchanged
      cols >= resample_start[i] are regenerated from the base model
    """
    B, max_col = state.tokens.shape

    resample_start = (state.lengths + 1 - m).clamp(min=1)                  # (B,)
    cur_end   = min(int((state.lengths + 1).max().item()), max_col)
    min_start = int(resample_start.min().item())

    # --- vectorised tail clear ---
    col_idx   = torch.arange(max_col, device=device).unsqueeze(0)           # (1, C)
    tail_mask = col_idx >= resample_start.unsqueeze(1)                      # (B, C)

    prop_tokens   = state.tokens.masked_fill(tail_mask, pad_id)
    prop_legacy   = state.legacy_lp.masked_fill(tail_mask, 0.0)
    prop_sampling = state.sampling_lp.masked_fill(tail_mask, 0.0)
    prop_steer    = curr_steer_lp.masked_fill(tail_mask, 0.0) if curr_steer_lp is not None else None

    # --- proposal initial finished / lengths ---
    prop_lengths  = (resample_start - 1).clone()
    prop_finished = torch.zeros(B, dtype=torch.bool, device=device)

    # sequences whose EOS already lives BEFORE the resample window stay finished
    eos_before    = state.finished & (state.lengths < resample_start)
    prop_finished = prop_finished | eos_before
    prop_lengths  = torch.where(eos_before, state.lengths, prop_lengths)

    # --- regenerate tail column by column ---
    for col in range(min_start, cur_end):
        active = (col >= resample_start) & ~prop_finished
        if not active.any():
            break

        ctx_start = max(0, col - ctx_size)
        x = prop_tokens[:, ctx_start:col]

        base_logits = model(x)["logits"][:, -1, :]
        p_leg = F.softmax(base_logits, dim=-1)
        p_smp = F.softmax(beta * base_logits, dim=-1)

        new_tok = torch.multinomial(p_smp, 1, generator=generator).squeeze(1)
        new_ll  = p_leg.gather(1, new_tok.unsqueeze(1)).squeeze(1).clamp(1e-40).log()
        new_sl  = p_smp.gather(1, new_tok.unsqueeze(1)).squeeze(1).clamp(1e-40).log()

        prop_tokens[:, col]   = torch.where(active, new_tok, state.tokens[:, col])
        prop_legacy[:, col]   = torch.where(active, new_ll,  state.legacy_lp[:, col])
        prop_sampling[:, col] = torch.where(active, new_sl,  state.sampling_lp[:, col])

        if steer_model is not None and prop_steer is not None:
            s_logits = steer_model(x)["logits"][:, -1, :]
            s_p      = F.softmax(s_logits, dim=-1)
            new_sl_s = s_p.gather(1, new_tok.unsqueeze(1)).squeeze(1).clamp(1e-40).log()
            prop_steer[:, col] = torch.where(active, new_sl_s, curr_steer_lp[:, col])

        just_done     = active & ((prop_tokens[:, col] == bos_eos_id) | (prop_tokens[:, col] == pad_id))
        prop_finished = prop_finished | just_done
        prop_lengths  = prop_lengths + active.long()

    prop_state = MCMCState(
        tokens      = prop_tokens,
        legacy_lp   = prop_legacy,
        sampling_lp = prop_sampling,
        lengths     = prop_lengths,
        finished    = prop_finished,
    )
    return prop_state, prop_steer


# ---------------------------------------------------------------------------
# Metropolis-Hastings step
# ---------------------------------------------------------------------------

def _mh_step(
    current:  MCMCState,
    proposal: MCMCState,
    e_curr:   torch.Tensor,
    e_prop:   torch.Tensor,
) -> tuple[MCMCState, torch.BoolTensor]:
    log_alpha = (e_curr - e_prop).clamp(max=0.0)
    accept    = torch.rand(log_alpha.shape, device=log_alpha.device) < log_alpha.exp()
    acc       = accept.unsqueeze(1)

    new_state = MCMCState(
        tokens      = torch.where(acc, proposal.tokens,      current.tokens),
        legacy_lp   = torch.where(acc, proposal.legacy_lp,  current.legacy_lp),
        sampling_lp = torch.where(acc, proposal.sampling_lp, current.sampling_lp),
        lengths     = torch.where(accept, proposal.lengths,  current.lengths),
        finished    = torch.where(accept, proposal.finished, current.finished),
    )
    return new_state, accept


# ---------------------------------------------------------------------------
# Full ILMC loops
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_ilmc_batch(
    model:        GPTTransformer,
    B:            int,
    max_seq_len:  int,
    beta:         float,
    mc_block_size: int,
    window_size:  int,
    num_resamples: int,
    pad_id:       int,
    bos_eos_id:   int,
    ctx_size:     int,
    device:       torch.device,
    generator:    torch.Generator,
    verbose:      bool = False,
) -> MCMCState:
    """Run ILMC for B sequences. Returns final MCMCState."""
    max_col   = max_seq_len + 2
    state     = _init_state(B, max_col, bos_eos_id, pad_id, device)
    num_iters = math.ceil(max_seq_len / mc_block_size)

    n_accepts = 0
    n_mh      = 0
    pbar = tqdm(
        range(num_iters), desc="  ILMC", unit="blk",
        disable=not verbose, leave=False, mininterval=2.0,
    )
    for _ in pbar:
        # Phase 1: generate mc_block_size tokens
        for __ in range(mc_block_size):
            state = _gen_one_token(model, state, beta, pad_id, bos_eos_id, ctx_size, device, generator)

        # Phase 2: MCMC resampling
        e_curr = energy(state, beta)
        for __ in range(num_resamples):
            m        = int(torch.randint(1, window_size + 1, (1,)).item())
            proposal, _ = _build_proposal(model, state, m, beta, pad_id, bos_eos_id, ctx_size, device, generator)
            e_prop   = energy(proposal, beta)
            state, accept = _mh_step(state, proposal, e_curr, e_prop)
            e_curr   = torch.where(accept, e_prop, e_curr)
            n_accepts += int(accept.sum().item())
            n_mh      += B

        if verbose:
            acc_rate = n_accepts / n_mh if n_mh > 0 else 0.0
            pbar.set_postfix(
                tok=f"{int(state.lengths.float().mean())}/{max_seq_len}",
                done=f"{int(state.finished.sum())}/{B}",
                acc=f"{acc_rate:.2f}",
            )

        if state.finished.all():
            break

    return state


@torch.inference_mode()
def run_ilmc_steered_batch(
    base_model:   GPTTransformer,
    steer_model:  GPTTransformer,
    B:            int,
    max_seq_len:  int,
    beta:         float,
    lambda_steer: float,
    mc_block_size: int,
    window_size:  int,
    num_resamples: int,
    pad_id:       int,
    bos_eos_id:   int,
    ctx_size:     int,
    device:       torch.device,
    generator:    torch.Generator,
    verbose:      bool = False,
) -> tuple[MCMCState, torch.Tensor]:
    """Run steered ILMC for B sequences. Returns (state, steer_lp)."""
    max_col   = max_seq_len + 2
    state     = _init_state(B, max_col, bos_eos_id, pad_id, device)
    steer_lp  = torch.zeros(B, max_col, device=device)
    num_iters = math.ceil(max_seq_len / mc_block_size)

    n_accepts = 0
    n_mh      = 0
    pbar = tqdm(
        range(num_iters), desc="  ILMC", unit="blk",
        disable=not verbose, leave=False, mininterval=2.0,
    )
    for _ in pbar:
        # Phase 1: generate mc_block_size tokens (tracking steer log-probs)
        for __ in range(mc_block_size):
            state, steer_lp = _gen_one_token_steered(
                base_model, steer_model, state, steer_lp,
                beta, pad_id, bos_eos_id, ctx_size, device, generator,
            )

        # Phase 2: MCMC resampling with steered energy
        e_curr = energy_steered(state, beta, steer_lp, lambda_steer)
        for __ in range(num_resamples):
            m = int(torch.randint(1, window_size + 1, (1,)).item())
            proposal, prop_steer_lp = _build_proposal(
                base_model, state, m, beta, pad_id, bos_eos_id, ctx_size, device, generator,
                steer_model=steer_model, curr_steer_lp=steer_lp,
            )
            e_prop = energy_steered(proposal, beta, prop_steer_lp, lambda_steer)
            state, accept = _mh_step(state, proposal, e_curr, e_prop)
            acc      = accept.unsqueeze(1)
            steer_lp = torch.where(acc, prop_steer_lp, steer_lp)
            e_curr   = torch.where(accept, e_prop, e_curr)
            n_accepts += int(accept.sum().item())
            n_mh      += B

        if verbose:
            acc_rate = n_accepts / n_mh if n_mh > 0 else 0.0
            pbar.set_postfix(
                tok=f"{int(state.lengths.float().mean())}/{max_seq_len}",
                done=f"{int(state.finished.sum())}/{B}",
                acc=f"{acc_rate:.2f}",
            )

        if state.finished.all():
            break

    return state, steer_lp


# ---------------------------------------------------------------------------
# Shared decode helper
# ---------------------------------------------------------------------------

def decode_state(
    state:      MCMCState,
    itos:       dict[int, str],
    pad_id:     int,
    bos_eos_id: int,
) -> list[str]:
    """Decode token IDs to amino acid strings (strips BOS/EOS/PAD)."""
    sequences = []
    for i in range(state.tokens.shape[0]):
        length = int(state.lengths[i].item())
        chars  = []
        for col in range(1, length + 1):
            tok = int(state.tokens[i, col].item())
            if tok == bos_eos_id or tok == pad_id:
                break
            chars.append(itos.get(tok, ""))
        sequences.append("".join(chars))
    return sequences
