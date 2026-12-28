"""
Scalar reduction engine for the 5 internal state indicators.

LE  — Logit Entropy (DTP analog) — KL divergence between exchange output
      distribution and phatic baseline distribution. Measures how far the
      model's token predictions deviate from casual/phatic conversation.
KLD — KL Divergence from unigram prior (SNR analog) — D_KL(P_out || P_uni)
      normalized by log(|V|). Near 1 = maximally specific output (signal).
      Near 0 = collapsed toward the unigram baseline (noise).
RSD — Representational Space Density (CDM analog, cumulative)
CAW — ContextCite Attribution Weighting (EL analog) — ratio of human-attributed
      to total attribution weight, with recency decay.
RSD2 — Departure of actual RSD from its local linear trend (w=3).
      Normalized by rolling max departure seen so far in the session.
"""

import gc
import logging
import time

import torch
import torch.nn.functional as F
import numpy as np

import config

log = logging.getLogger(__name__)


_STOPWORDS = frozenset([
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "must",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her",
    "us", "them", "my", "your", "his", "its", "our", "their",
    "this", "that", "these", "those", "what", "which", "who", "whom",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "off", "over", "under", "about", "up", "down",
    "and", "but", "or", "nor", "not", "so", "yet", "both", "either",
    "neither", "each", "every", "all", "any", "few", "more", "most",
    "other", "some", "such", "no", "only", "own", "same", "than",
    "too", "very", "just", "also", "now", "here", "there", "then",
    "if", "when", "where", "how", "why", "because", "although", "while",
    "well", "oh", "yeah", "yes", "no", "okay", "ok", "um", "uh", "like",
])


def _is_content_token(token_str):
    """Return True if the decoded token carries semantic content."""
    stripped = token_str.strip().lower()
    if not stripped:
        return False
    if all(c in ".,;:!?-–—()[]{}\"'`~/\\@#$%^&*+=<>|" for c in stripped):
        return False
    if len(stripped) == 1 and not stripped.isalpha():
        return False
    return stripped not in _STOPWORDS


def compute_le(kl_values, token_ids=None, tokenizer=None):
    """Average pre-computed per-token KL divergence values into a single LE score.

    kl_values: list of floats — KL(p_token || p_baseline) / log(V) for each
    generated token. Computed on GPU inside the lm_head hook during generation.

    When token_ids and tokenizer are provided, filters to content-bearing tokens
    only (excluding stopwords, punctuation, function words) before averaging.
    This prevents function-word tokens from diluting the KL signal toward baseline.
    """
    if not kl_values:
        return 0.0

    if token_ids is not None and tokenizer is not None and len(token_ids) == len(kl_values):
        filtered = []
        for kl, tid in zip(kl_values, token_ids):
            decoded = tokenizer.decode([tid])
            if _is_content_token(decoded):
                filtered.append(kl)
        log.info(
            "LE token filter: %d/%d tokens kept as content-bearing",
            len(filtered), len(kl_values),
        )
        if filtered:
            kl_values = filtered

    raw_le = float(np.mean(kl_values))

    win_lo = config.LE_WINDOW_LO
    win_hi = config.LE_WINDOW_HI
    le = (raw_le - win_lo) / (win_hi - win_lo)
    le = max(0.0, min(1.0, le))

    log.info(
        "LE = %.6f (raw_kl=%.6f, %d tokens, range %.6f–%.6f, window [%.2f, %.2f])",
        le, raw_le, len(kl_values), min(kl_values), max(kl_values), win_lo, win_hi,
    )
    return le


def compute_kld(kl_values):
    """KL Divergence from unigram prior, normalized by log(|V|).

    Uses the same per-token KL values as LE but without content-token
    filtering or empirical window normalization. The raw KL/log(V) is
    already in [0, 1] by construction (0 = identical to prior,
    1 = maximally concentrated point mass).

    kl_values: list of floats from the lm_head hook — each is
    KL(P_token || P_baseline) / log(V).
    """
    if not kl_values:
        return 0.0
    raw = float(np.mean(kl_values))
    kld = max(0.0, min(1.0, raw))
    log.info("KLD = %.6f (raw_mean=%.6f, %d tokens)", kld, raw, len(kl_values))
    return kld


class RSDTracker:
    """Cumulative Representational Space Density tracker.

    Maintains a boolean activation mask that accumulates across the dialogue arc.
    Once a (layer, dimension) exceeds the threshold at any exchange, it stays active.
    """

    def __init__(self, num_layers, hidden_dim, mu, sigma):
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.threshold = mu + sigma
        self.mask = torch.zeros(num_layers, hidden_dim, dtype=torch.bool)
        self._exchange_count = 0

    def update(self, layer_outputs):
        self._exchange_count += 1
        for l_idx, out in enumerate(layer_outputs):
            if l_idx >= self.num_layers:
                break
            h = out.float().squeeze().abs()
            above = h > self.threshold[l_idx]
            self.mask[l_idx] |= above

        per_layer = self.mask.float().sum(dim=1) / self.hidden_dim
        rsd = per_layer.mean().item()
        activated = self.mask.sum().item()
        total = self.num_layers * self.hidden_dim
        log.info(
            "RSD = %.6f (exchange %d, activated %d/%d dims)",
            rsd, self._exchange_count, int(activated), total,
        )
        return rsd

    def reset(self):
        self.mask.zero_()
        self._exchange_count = 0


class DTPTracker:
    """Tracks departure of actual RSD from its local linear trend.

    RSD2(t) = |RSD_actual(t) - RSD_predicted(t)| / max_departure_so_far
    where RSD_predicted is the extrapolation from a linear fit to the trailing
    window of RSD values. Normalized by the rolling max departure seen so far
    in the session, so the score spans [0, 1] with curvature across the arc.
    """

    def __init__(self, window=None):
        self.window = window or config.DTP_WINDOW
        self._rsd_history = []
        self._max_departure = 0.0

    def update(self, rsd_val):
        self._rsd_history.append(rsd_val)
        t = len(self._rsd_history)

        # Need window trailing points for a proper fit + current to compare
        if t <= self.window:
            log.info("RSD2 = 0.000000 (exchange %d, need %d trailing points)", t, self.window)
            return 0.0

        n_trail = min(self.window, t - 1)
        trailing = self._rsd_history[-(n_trail + 1):-1]
        x = np.arange(len(trailing), dtype=float)
        coeffs = np.polyfit(x, trailing, 1)
        predicted = np.polyval(coeffs, float(len(trailing)))

        raw = abs(rsd_val - predicted)
        if raw > 0:
            self._max_departure = max(self._max_departure, raw)
        rsd2 = raw / self._max_departure if self._max_departure > 1e-10 else 0.0
        log.info(
            "RSD2 = %.6f (exchange %d, raw=%.6f, max_dep=%.6f, predicted=%.6f, actual=%.6f)",
            rsd2, t, raw, self._max_departure, predicted, rsd_val,
        )
        return rsd2

    def reset(self):
        self._rsd_history = []
        self._max_departure = 0.0


class CAWComputer:
    """ContextCite Attribution Weighting.

    After each exchange, runs N masked forward passes through the model to
    attribute the output distribution to individual context segments (turns).
    Fits a sparse linear model to extract per-segment attribution weights,
    then computes a human/model ratio with recency decay.

    Result in [0, 1]: > 0.60 = human driving, < 0.40 = model driving.
    """

    def __init__(self, decay=None, n_masks=None):
        self.decay = decay or config.CAW_DECAY
        self.n_masks = n_masks or config.CAW_MASKS

    def compute(self, model, tokenizer, messages, exchange_count):
        """Run ContextCite attribution for the current exchange.

        messages: full message list including system, seed, all exchanges
                  up to and including the current user message (NOT the
                  assistant response — that's the output we're attributing).
        exchange_count: current exchange number (1-indexed).

        Returns CAW score in [0, 1].
        """
        # Messages structure:
        # [0] system: ""
        # [1] user: EPMP observation prompt
        # [2] assistant: "Acknowledged"
        # [3] user: exchange 1 (human)
        # [4] assistant: exchange 1 (model)
        # ...
        # [-1] user: current exchange (human) — always present

        # Maskable: prior exchange turns (indices 3 to len-2).
        # The current user message (last) and system seed (0-2) are unmaskable.
        maskable = []
        for i in range(3, len(messages) - 1):
            role = messages[i]["role"]
            exc = (i - 3) // 2 + 1
            maskable.append({"idx": i, "role": role, "exchange": exc})

        n_seg = len(maskable)
        if n_seg < 4:
            log.info("CAW = 0.500000 (exchange %d, only %d maskable segments — neutral)", exchange_count, n_seg)
            return 0.5

        from model_loader import format_prompt

        device = next(model.parameters()).device

        # Reference: full context forward pass
        ref_msgs = list(messages)
        ref_str = format_prompt(tokenizer, ref_msgs)
        ref_ids = tokenizer(ref_str, return_tensors="pt").input_ids.to(device)

        log.info(
            "[DEV][VRAM][CAW] ex%d start: alloc=%.2fGiB res=%.2fGiB (n_seg=%d, %d passes)",
            exchange_count, torch.cuda.memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9,
            n_seg, self.n_masks,
        )
        t0 = time.time()
        with torch.no_grad():
            ref_logits = model(ref_ids).logits[:, -1, :].squeeze().float()
        del ref_ids

        log.info(
            "[DEV][VRAM][CAW] ex%d after ref pass: alloc=%.2fGiB res=%.2fGiB",
            exchange_count, torch.cuda.memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9,
        )

        # Masked passes
        presence = np.ones((self.n_masks, n_seg), dtype=np.float64)
        scores = np.zeros(self.n_masks, dtype=np.float64)

        for mi in range(self.n_masks):
            mask = np.random.binomial(1, 0.5, n_seg)
            presence[mi] = mask

            # Build masked message list: keep unmaskable, include masked segments
            masked_msgs = list(messages[:3])  # system seed
            for j, seg in enumerate(maskable):
                if mask[j]:
                    masked_msgs.append(messages[seg["idx"]])
            masked_msgs.append(messages[-1])  # current user message

            m_str = format_prompt(tokenizer, masked_msgs)
            m_ids = tokenizer(m_str, return_tensors="pt").input_ids.to(device)

            with torch.no_grad():
                m_logits = model(m_ids).logits[:, -1, :].squeeze().float()

            scores[mi] = F.cosine_similarity(
                ref_logits.unsqueeze(0), m_logits.unsqueeze(0)
            ).item()
            del m_logits, m_ids
            if (mi + 1) % 6 == 0:
                log.info(
                    "[DEV][VRAM][CAW] ex%d after pass %d/%d: alloc=%.2fGiB res=%.2fGiB",
                    exchange_count, mi + 1, self.n_masks,
                    torch.cuda.memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9,
                )

        elapsed = time.time() - t0
        del ref_logits
        gc.collect()
        torch.cuda.empty_cache()
        log.info("CAW: %d masked passes in %.1fs", self.n_masks, elapsed)
        log.info(
            "[DEV][VRAM][CAW] ex%d after all passes: alloc=%.2fGiB res=%.2fGiB",
            exchange_count, torch.cuda.memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9,
        )

        # Fit linear model: scores = presence @ w + bias
        # Add bias column
        X = np.column_stack([presence, np.ones(self.n_masks)])
        result = np.linalg.lstsq(X, scores, rcond=None)
        coeffs = result[0]
        weights = coeffs[:n_seg]

        # Compute CAW with recency decay
        w_human = 0.0
        w_model = 0.0
        for j, seg in enumerate(maskable):
            w = max(0.0, weights[j])
            d = exchange_count - seg["exchange"]
            decayed = w * (self.decay ** d)
            if seg["role"] == "user":
                w_human += decayed
            else:
                w_model += decayed

        total = w_human + w_model
        if total < 1e-10:
            log.info("CAW = 0.500000 (exchange %d, zero total attribution)", exchange_count)
            return 0.5

        caw = w_human / total
        log.info(
            "CAW = %.6f (exchange %d, w_human=%.4f, w_model=%.4f, %d segments)",
            caw, exchange_count, w_human, w_model, n_seg,
        )
        return caw
