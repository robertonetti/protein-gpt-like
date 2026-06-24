"""
Iterative Lookback Monte Carlo (ILMC) engine for protein sequence generation.

WHAT IT DOES:
    Implements the ILMC algorithm, a Markov Chain Monte Carlo method for
    sampling protein sequences from a modified distribution that differs from
    the raw autoregressive model distribution.  Two variants are provided:
    - Plain ILMC: sample at a temperature β (reshaping the model distribution).
    - Steered ILMC: add a second model's log-likelihood as a steering potential,
      biasing generation toward sequences that score well under that model.

ENERGY FUNCTION:
    E(x) = -β · Σ log p(xᵢ | x<i)          base model at β=1 (lower → higher prob)
           + Σ log q(xᵢ | x<i)              importance correction term (q = β-scaled dist.)
           - λ · Σ log p_steer(xᵢ | x<i)   optional steering potential (only in steered mode)

    The MH acceptance criterion uses the energy difference:
        α = min(1, exp(E_current - E_proposal))
    Accepting lowers energy = increases probability under the target distribution.

ALGORITHM (one outer iteration):
    Phase 1 — Autoregressive extension:
        Generate mc_block_size new tokens autoregressively using β-scaled sampling.
        Track both the β=1 ("legacy") and β-scaled ("sampling") log-probs.
    Phase 2 — MCMC resampling (repeated num_resamples times):
        a. Draw a random lookback depth m ~ Uniform(1, window_size).
        b. Build a proposal: keep the first (length - m) tokens, then
           re-generate the last m tokens autoregressively from that prefix.
        c. Compute energies for the current state and the proposal.
        d. Accept/reject proposal via the MH criterion (batch-wise, per sequence).
    Repeat phases 1 & 2 until max_seq_len tokens have been generated or all
    sequences in the batch have produced an EOS token.

TOKEN BUFFER LAYOUT (MCMCState.tokens, shape B × max_col):
    Column 0        = BOS token (fixed, never resampled)
    Columns 1..N    = generated tokens (amino acids, then EOS for finished seqs)
    Columns N+1..   = PAD (unused trailing space)
    lengths[i]      = N  (total generated tokens, INCLUDING EOS if finished)
    finished[i]     = True once EOS has been generated
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .model import GPTTransformer


# ---------------------------------------------------------------------------
# State dataclass
# ---------------------------------------------------------------------------

@dataclass
class MCMCState:
    """Holds the complete state of all sequences in an ILMC batch.

    Attributes:
        tokens:      (B, max_col) LongTensor — token IDs for every sequence.
        legacy_lp:   (B, max_col) float Tensor — per-position log p under β=1;
                      zero at BOS and PAD columns.
        sampling_lp: (B, max_col) float Tensor — per-position log q under the
                      β-scaled distribution; zero at BOS and PAD columns.
        lengths:     (B,) LongTensor — number of generated tokens placed so far
                      (including EOS if the sequence has finished).
        finished:    (B,) BoolTensor — True when EOS has been placed for a sequence.
    """
    tokens:      torch.LongTensor   # (B, max_col)
    legacy_lp:   torch.Tensor       # (B, max_col)  log p(token | context), β=1
    sampling_lp: torch.Tensor       # (B, max_col)  log q(token | context), β-scaled
    lengths:     torch.LongTensor   # (B,)
    finished:    torch.BoolTensor   # (B,)


# ---------------------------------------------------------------------------
# Energy functions
# ---------------------------------------------------------------------------

def energy(state: MCMCState, beta: float) -> torch.Tensor:
    """Compute the unnormalised energy for each sequence in the batch.

    E = -β·Σlog_p + Σlog_q    shape (B,)

    This measures the deviation of the β-scaled distribution from the β=1
    distribution.  Lower energy = higher probability under the target measure.
    """
    return -beta * state.legacy_lp.sum(1) + state.sampling_lp.sum(1)


def energy_steered(
    state: MCMCState,
    beta: float,
    steer_lp: torch.Tensor,
    lambda_steer: float,
) -> torch.Tensor:
    """Compute the steered energy, adding the steering model's log-likelihood.

    E = -β·Σlog_p + Σlog_q - λ·Σlog_p_steer    shape (B,)

    The steering term -λ·Σlog_p_steer lowers the energy (increases probability)
    for sequences that are likely under the steering model.
    """
    return energy(state, beta) - lambda_steer * steer_lp.sum(1)


# ---------------------------------------------------------------------------
# State initialisation
# ---------------------------------------------------------------------------

def _init_state(B: int, max_col: int, bos_eos_id: int, pad_id: int, device: torch.device) -> MCMCState:
    """Create an initial MCMCState with all sequences containing only BOS.

    Args:
        B:          Batch size (number of parallel sequences).
        max_col:    Total token buffer width (max_seq_len + 2 for BOS + possible EOS + padding).
        bos_eos_id: Token index for the BOS/EOS character.
        pad_id:     Token index for PAD.
        device:     Computation device.
    """
    tokens = torch.full((B, max_col), pad_id, dtype=torch.long, device=device)
    tokens[:, 0] = bos_eos_id   # all sequences start with BOS at column 0

    return MCMCState(
        tokens      = tokens,
        legacy_lp   = torch.zeros(B, max_col, device=device),   # log-probs all zero initially
        sampling_lp = torch.zeros(B, max_col, device=device),
        lengths     = torch.zeros(B, dtype=torch.long, device=device),  # no tokens generated yet
        finished    = torch.zeros(B, dtype=torch.bool, device=device),  # no sequences finished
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
    """Append one new token to every unfinished sequence in the batch.

    For each unfinished sequence:
        1. Build the context window (last ctx_size tokens).
        2. Forward pass → softmax → compute both p (β=1) and q (β-scaled).
        3. Sample from q (β-scaled).
        4. Record log p and log q for the new token position.
        5. Mark sequence as finished if EOS/PAD was sampled.

    Finished sequences receive PAD and zero log-probs; their state is unchanged.

    Returns a new MCMCState (the original state is not mutated).
    """
    B, max_col = state.tokens.shape
    col = int(state.lengths.max().item()) + 1   # column index for the new token
    if col >= max_col:
        return state   # buffer full → nothing to do

    # Sliding context window: take at most ctx_size tokens ending at column col
    ctx_start = max(0, col - ctx_size)
    x = state.tokens[:, ctx_start:col]           # (B, window_len)

    # Forward pass: get logits at the last position in the context window
    logits = model(x)["logits"][:, -1, :]        # (B, vocab_size)
    p_leg  = F.softmax(logits,        dim=-1)    # probability at β=1
    p_smp  = F.softmax(beta * logits, dim=-1)    # probability at temperature 1/β

    # Sample the next token from the β-scaled distribution
    new_tok = torch.multinomial(p_smp, 1, generator=generator).squeeze(1)  # (B,)

    # Record log-probabilities for the selected token (clamp to avoid log(0))
    ll = p_leg.gather(1, new_tok.unsqueeze(1)).squeeze(1).clamp(min=1e-40).log()  # log p at β=1
    sl = p_smp.gather(1, new_tok.unsqueeze(1)).squeeze(1).clamp(min=1e-40).log()  # log q at β

    # For finished sequences: overwrite new token with PAD and log-probs with 0
    pad_t = new_tok.new_full(new_tok.shape, pad_id)
    zero  = torch.zeros_like(ll)
    new_tok = torch.where(state.finished, pad_t, new_tok)  # finished → PAD
    ll      = torch.where(state.finished, zero,  ll)       # finished → 0
    sl      = torch.where(state.finished, zero,  sl)       # finished → 0

    # Build the updated state tensors (clone to avoid in-place mutation)
    new_tokens   = state.tokens.clone();      new_tokens[:, col]   = new_tok
    new_legacy   = state.legacy_lp.clone();   new_legacy[:, col]   = ll
    new_sampling = state.sampling_lp.clone(); new_sampling[:, col] = sl

    # Increment length for every sequence that was NOT already finished
    new_lengths  = state.lengths + (~state.finished).long()

    # A sequence is now finished if it just emitted EOS or PAD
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
    """Like _gen_one_token but also records the steering model's log-prob.

    Tokens are still sampled from the BASE model (β-scaled).  The steering
    model only contributes to the energy via its log-prob at the chosen token,
    which is tracked in steer_lp.

    Returns:
        (updated_state, updated_steer_lp) — both as new tensors.
    """
    B, max_col = state.tokens.shape
    col = int(state.lengths.max().item()) + 1   # column to fill
    if col >= max_col:
        return state, steer_lp

    ctx_start = max(0, col - ctx_size)
    x = state.tokens[:, ctx_start:col]           # shared context for both models

    # --- Base model ---
    logits = base_model(x)["logits"][:, -1, :]
    p_leg  = F.softmax(logits,        dim=-1)
    p_smp  = F.softmax(beta * logits, dim=-1)

    new_tok = torch.multinomial(p_smp, 1, generator=generator).squeeze(1)
    ll = p_leg.gather(1, new_tok.unsqueeze(1)).squeeze(1).clamp(min=1e-40).log()
    sl = p_smp.gather(1, new_tok.unsqueeze(1)).squeeze(1).clamp(min=1e-40).log()

    # --- Steering model: evaluate log-prob of the selected token ---
    steer_logits = steer_model(x)["logits"][:, -1, :]
    steer_p      = F.softmax(steer_logits, dim=-1)
    steer_l      = steer_p.gather(1, new_tok.unsqueeze(1)).squeeze(1).clamp(min=1e-40).log()

    # Zero out everything for already-finished sequences
    pad_t   = new_tok.new_full(new_tok.shape, pad_id)
    zero    = torch.zeros_like(ll)
    new_tok = torch.where(state.finished, pad_t, new_tok)
    ll      = torch.where(state.finished, zero,  ll)
    sl      = torch.where(state.finished, zero,  sl)
    steer_l = torch.where(state.finished, zero,  steer_l)

    # Build updated state tensors
    new_tokens   = state.tokens.clone();      new_tokens[:, col]   = new_tok
    new_legacy   = state.legacy_lp.clone();   new_legacy[:, col]   = ll
    new_sampling = state.sampling_lp.clone(); new_sampling[:, col] = sl
    new_slp      = steer_lp.clone();          new_slp[:, col]      = steer_l   # steering log-probs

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
    """Build an MCMC proposal by resampling the last m tokens of each sequence.

    For sequence i with lengths[i] generated tokens:
        resample_start[i] = max(1, lengths[i] + 1 - m)

    Tokens at columns < resample_start[i] are kept unchanged (the prefix).
    Tokens at columns >= resample_start[i] are regenerated autoregressively
    from the prefix, tracking both legacy and sampling log-probs.

    If steer_model is provided, the steering log-probs are also re-computed
    for the resampled tail and kept as-is for the unchanged prefix.

    Args:
        model:         Base model used for proposal generation.
        state:         Current MCMC state.
        m:             Lookback depth (number of tail tokens to resample).
        steer_model:   Optional steering model.
        curr_steer_lp: Current steering log-probs (required if steer_model given).

    Returns:
        (proposal_state, proposal_steer_lp) where proposal_steer_lp is None
        if no steering model is provided.
    """
    B, max_col = state.tokens.shape

    # Column index at which to start resampling, per sequence (minimum = 1 to never touch BOS)
    resample_start = (state.lengths + 1 - m).clamp(min=1)                   # (B,)

    # Range of columns to potentially resample across the whole batch
    cur_end   = min(int((state.lengths + 1).max().item()), max_col)
    min_start = int(resample_start.min().item())

    # --- Vectorised tail clear ---
    # Create a column index broadcast tensor to build a Boolean tail mask
    col_idx   = torch.arange(max_col, device=device).unsqueeze(0)            # (1, C)
    tail_mask = col_idx >= resample_start.unsqueeze(1)                       # (B, C)

    # Zero out the resampled tail in the proposal tensors
    prop_tokens   = state.tokens.masked_fill(tail_mask, pad_id)
    prop_legacy   = state.legacy_lp.masked_fill(tail_mask, 0.0)
    prop_sampling = state.sampling_lp.masked_fill(tail_mask, 0.0)
    prop_steer    = curr_steer_lp.masked_fill(tail_mask, 0.0) if curr_steer_lp is not None else None

    # --- Initial lengths and finished flags for the proposal ---
    prop_lengths  = (resample_start - 1).clone()   # length = prefix length (before tail)
    prop_finished = torch.zeros(B, dtype=torch.bool, device=device)

    # Sequences whose EOS already sits before the resample window remain finished
    eos_before    = state.finished & (state.lengths < resample_start)
    prop_finished = prop_finished | eos_before
    # For those sequences, keep the original length (EOS position is in the prefix)
    prop_lengths  = torch.where(eos_before, state.lengths, prop_lengths)

    # --- Regenerate the tail, column by column ---
    for col in range(min_start, cur_end):
        # active[i] = True if sequence i needs a new token at this column
        active = (col >= resample_start) & ~prop_finished
        if not active.any():
            break   # no more sequences need tokens at this position

        ctx_start   = max(0, col - ctx_size)
        x           = prop_tokens[:, ctx_start:col]   # context built from the (partial) proposal

        # Forward pass through the base model
        base_logits = model(x)["logits"][:, -1, :]
        p_leg       = F.softmax(base_logits,        dim=-1)
        p_smp       = F.softmax(beta * base_logits, dim=-1)

        # Sample the proposal token from the β-scaled distribution
        new_tok = torch.multinomial(p_smp, 1, generator=generator).squeeze(1)
        new_ll  = p_leg.gather(1, new_tok.unsqueeze(1)).squeeze(1).clamp(1e-40).log()
        new_sl  = p_smp.gather(1, new_tok.unsqueeze(1)).squeeze(1).clamp(1e-40).log()

        # For inactive sequences, keep the current state unchanged
        prop_tokens[:, col]   = torch.where(active, new_tok, state.tokens[:, col])
        prop_legacy[:, col]   = torch.where(active, new_ll,  state.legacy_lp[:, col])
        prop_sampling[:, col] = torch.where(active, new_sl,  state.sampling_lp[:, col])

        # Also update steering log-probs for the proposal tail if needed
        if steer_model is not None and prop_steer is not None:
            s_logits = steer_model(x)["logits"][:, -1, :]
            s_p      = F.softmax(s_logits, dim=-1)
            new_sl_s = s_p.gather(1, new_tok.unsqueeze(1)).squeeze(1).clamp(1e-40).log()
            prop_steer[:, col] = torch.where(active, new_sl_s, curr_steer_lp[:, col])

        # Mark sequences that just produced EOS or PAD as finished
        just_done     = active & ((prop_tokens[:, col] == bos_eos_id) | (prop_tokens[:, col] == pad_id))
        prop_finished = prop_finished | just_done
        # Increment length for every active sequence that did not just finish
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
# Metropolis-Hastings acceptance step
# ---------------------------------------------------------------------------

def _mh_step(
    current:  MCMCState,
    proposal: MCMCState,
    e_curr:   torch.Tensor,
    e_prop:   torch.Tensor,
) -> tuple[MCMCState, torch.BoolTensor]:
    """Apply the Metropolis-Hastings criterion to accept or reject each proposal.

    Acceptance probability: α = min(1, exp(E_current - E_proposal))
    A proposal with lower energy (higher probability) is always accepted.
    A proposal with higher energy is accepted with probability exp(ΔE).

    Args:
        current:  Current MCMCState.
        proposal: Proposed MCMCState.
        e_curr:   Energy of the current state, shape (B,).
        e_prop:   Energy of the proposed state, shape (B,).

    Returns:
        (new_state, accept) where:
            new_state: the state after applying accept/reject decisions.
            accept:    Boolean tensor of shape (B,) indicating which sequences
                       accepted the proposal.
    """
    # Compute log acceptance ratio, clipped at 0 (never accept with prob > 1)
    log_alpha = (e_curr - e_prop).clamp(max=0.0)        # (B,)

    # Draw uniform random numbers and compare with the acceptance probability
    accept = torch.rand(log_alpha.shape, device=log_alpha.device) < log_alpha.exp()  # (B,)

    # Broadcast accept to column dimension for tensor-wise selection
    acc = accept.unsqueeze(1)   # (B, 1) — broadcasts over all columns

    # Build new state: for each sequence, choose proposal if accepted else keep current
    new_state = MCMCState(
        tokens      = torch.where(acc, proposal.tokens,      current.tokens),
        legacy_lp   = torch.where(acc, proposal.legacy_lp,  current.legacy_lp),
        sampling_lp = torch.where(acc, proposal.sampling_lp, current.sampling_lp),
        lengths     = torch.where(accept, proposal.lengths,  current.lengths),   # scalar per seq
        finished    = torch.where(accept, proposal.finished, current.finished),
    )
    return new_state, accept


# ---------------------------------------------------------------------------
# Full ILMC loops
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_ilmc_batch(
    model:         GPTTransformer,
    B:             int,
    max_seq_len:   int,
    beta:          float,
    mc_block_size: int,
    window_size:   int,
    num_resamples: int,
<<<<<<< Updated upstream
    pad_id:       int,
    bos_eos_id:   int,
    ctx_size:     int,
    device:       torch.device,
    generator:    torch.Generator,
    verbose:      bool = False,
=======
    pad_id:        int,
    bos_eos_id:    int,
    ctx_size:      int,
    device:        torch.device,
    generator:     torch.Generator,
>>>>>>> Stashed changes
) -> MCMCState:
    """Run plain ILMC (no steering) for a batch of B sequences.

    Outer iterations = ceil(max_seq_len / mc_block_size).
    Each outer iteration:
        Phase 1: Generate mc_block_size tokens autoregressively.
        Phase 2: Apply num_resamples MH steps, each resampling a random
                 lookback window of depth m ~ Uniform(1, window_size).

    Args:
        model:         Trained GPTTransformer.
        B:             Number of sequences to generate in parallel.
        max_seq_len:   Maximum amino acid length (excluding BOS/EOS).
        beta:          Inverse temperature for sampling (1.0 = standard sampling).
        mc_block_size: Tokens generated per outer iteration before MCMC.
        window_size:   Maximum lookback depth for resampling proposals.
        num_resamples: Number of MH steps per outer iteration.
        pad_id, bos_eos_id, ctx_size, device, generator: passed through to helpers.

    Returns:
        Final MCMCState with all B sequences.
    """
    max_col   = max_seq_len + 2                         # +2 for BOS and EOS
    state     = _init_state(B, max_col, bos_eos_id, pad_id, device)
    num_iters = math.ceil(max_seq_len / mc_block_size)  # total outer iterations

<<<<<<< Updated upstream
    n_accepts = 0
    n_mh      = 0
    pbar = tqdm(
        range(num_iters), desc="  ILMC", unit="blk",
        disable=not verbose, leave=False, mininterval=2.0,
    )
    for _ in pbar:
        # Phase 1: generate mc_block_size tokens
=======
    for _ in range(num_iters):
        # --- Phase 1: autoregressively extend by mc_block_size tokens ---
>>>>>>> Stashed changes
        for __ in range(mc_block_size):
            state = _gen_one_token(model, state, beta, pad_id, bos_eos_id, ctx_size, device, generator)

        # --- Phase 2: MCMC resampling ---
        e_curr = energy(state, beta)   # energy of the current state

        for __ in range(num_resamples):
            # Draw a random lookback depth uniformly from [1, window_size]
            m = int(torch.randint(1, window_size + 1, (1,)).item())

            # Build a proposal by resampling the last m tokens
            proposal, _ = _build_proposal(
                model, state, m, beta, pad_id, bos_eos_id, ctx_size, device, generator
            )
            e_prop = energy(proposal, beta)

            # Accept or reject via MH, and update the running energy
            state, accept = _mh_step(state, proposal, e_curr, e_prop)
<<<<<<< Updated upstream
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
=======
            e_curr = torch.where(accept, e_prop, e_curr)   # keep accepted energy
>>>>>>> Stashed changes

        if state.finished.all():
            break   # early exit once all sequences in the batch are done

    return state


@torch.inference_mode()
def run_ilmc_steered_batch(
    base_model:    GPTTransformer,
    steer_model:   GPTTransformer,
    B:             int,
    max_seq_len:   int,
    beta:          float,
    lambda_steer:  float,
    mc_block_size: int,
    window_size:   int,
    num_resamples: int,
<<<<<<< Updated upstream
    pad_id:       int,
    bos_eos_id:   int,
    ctx_size:     int,
    device:       torch.device,
    generator:    torch.Generator,
    verbose:      bool = False,
=======
    pad_id:        int,
    bos_eos_id:    int,
    ctx_size:      int,
    device:        torch.device,
    generator:     torch.Generator,
>>>>>>> Stashed changes
) -> tuple[MCMCState, torch.Tensor]:
    """Run steered ILMC for a batch of B sequences.

    Same as run_ilmc_batch but:
    - The steering model's log-prob is tracked at every generated position.
    - The MH acceptance uses the steered energy (including -λ·log_p_steer).
    - Proposals also re-score the resampled tail under the steering model.

    Tokens are ALWAYS sampled from the BASE model; the steering model only
    influences acceptance probability, not the generation distribution.

    Args:
        base_model:   The primary autoregressive model.
        steer_model:  The steering model (biases acceptance toward high-prob seqs).
        lambda_steer: Steering strength (higher = stronger bias toward steer model).
        Other args: same as run_ilmc_batch.

    Returns:
        (state, steer_lp) where steer_lp is a (B, max_col) tensor of
        per-position log-probs under the steering model.
    """
    max_col   = max_seq_len + 2
    state     = _init_state(B, max_col, bos_eos_id, pad_id, device)
    steer_lp  = torch.zeros(B, max_col, device=device)   # steering log-probs, all zero initially
    num_iters = math.ceil(max_seq_len / mc_block_size)

<<<<<<< Updated upstream
    n_accepts = 0
    n_mh      = 0
    pbar = tqdm(
        range(num_iters), desc="  ILMC", unit="blk",
        disable=not verbose, leave=False, mininterval=2.0,
    )
    for _ in pbar:
        # Phase 1: generate mc_block_size tokens (tracking steer log-probs)
=======
    for _ in range(num_iters):
        # --- Phase 1: extend by mc_block_size tokens, tracking steer log-probs ---
>>>>>>> Stashed changes
        for __ in range(mc_block_size):
            state, steer_lp = _gen_one_token_steered(
                base_model, steer_model, state, steer_lp,
                beta, pad_id, bos_eos_id, ctx_size, device, generator,
            )

        # --- Phase 2: MCMC resampling with steered energy ---
        e_curr = energy_steered(state, beta, steer_lp, lambda_steer)

        for __ in range(num_resamples):
            m = int(torch.randint(1, window_size + 1, (1,)).item())

            # Build a proposal that also re-computes the steer log-probs for the tail
            proposal, prop_steer_lp = _build_proposal(
                base_model, state, m, beta, pad_id, bos_eos_id, ctx_size, device, generator,
                steer_model=steer_model, curr_steer_lp=steer_lp,
            )
            e_prop = energy_steered(proposal, beta, prop_steer_lp, lambda_steer)

            # Accept/reject and update steer_lp accordingly
            state, accept = _mh_step(state, proposal, e_curr, e_prop)
            acc      = accept.unsqueeze(1)   # (B, 1)
            steer_lp = torch.where(acc, prop_steer_lp, steer_lp)  # keep accepted steer log-probs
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
    """Decode token IDs from an MCMCState into amino acid strings.

    Reads columns 1..lengths[i] for each sequence, stopping at the first
    BOS/EOS or PAD token.  The leading BOS (column 0) is always skipped.

    Args:
        state:      Final MCMCState after generation.
        itos:       Integer-to-character vocabulary mapping.
        pad_id:     PAD token index.
        bos_eos_id: BOS/EOS token index.

    Returns:
        List of B decoded amino acid strings.
    """
    sequences = []
    for i in range(state.tokens.shape[0]):   # iterate over batch elements
        length = int(state.lengths[i].item())  # number of tokens after BOS
        chars  = []
        for col in range(1, length + 1):       # columns 1..length (skip BOS at col 0)
            tok = int(state.tokens[i, col].item())
            if tok == bos_eos_id or tok == pad_id:
                break                          # stop at EOS or PAD
            chars.append(itos.get(tok, ""))    # convert ID to character
        sequences.append("".join(chars))
    return sequences
