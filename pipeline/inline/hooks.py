"""
PyTorch forward hook manager for capturing internal states during generation.

Captures at each forward pass (overwrites buffer so final token is retained):
- Layer output vectors (residual stream) at all decoder layers
- Post-softmax attention weights from the final GatedAttention layer
- Logit distribution from the LM head
"""

import logging
import math

import numpy as np
import torch
import torch.nn.functional as F

import config

log = logging.getLogger(__name__)


class HookManager:
    """Registers and manages forward hooks for internal state extraction."""

    def __init__(self, model):
        self.model = model
        self._handles = []
        self._layer_outputs = {}      # {layer_idx: tensor (1, 1, hidden_dim)}
        self._attn_weights = {}       # {layer_idx: tensor (1, num_heads, 1, seq_len)}
        self._kl_buffer = []          # per-token KL values (floats), computed in-hook on GPU
        self._logit_buffer = []       # raw logit tensors, only during calibration (baseline not set)
        self._capturing = False
        self._log_p_baseline = None   # log(p_baseline), kept on GPU
        self._log_vocab = np.log(config.VOCAB_SIZE)

    def _make_layer_hook(self, layer_idx):
        def hook(module, inp, output):
            if not self._capturing:
                return
            hidden = output[0] if isinstance(output, tuple) else output
            # Keep only last position (final token during generation step)
            self._layer_outputs[layer_idx] = hidden[:, -1:, :].detach().cpu()
        return hook

    def _make_attn_hook(self, layer_idx):
        def hook(module, inp, output):
            if not self._capturing:
                return
            # Attention module returns (attn_output, attn_weights, ...) when output_attentions=True
            if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
                weights = output[1]
                # Keep attention from last query position only
                self._attn_weights[layer_idx] = weights[:, :, -1:, :].detach().cpu()
        return hook

    def _make_layer_prehook_force_attn(self):
        """Pre-hook on the final decoder layer that, during decode steps only
        (seq_len == 1), temporarily switches the model config to eager attention
        and sets output_attentions=True.

        SDPA never returns attention weights — it always returns None.  To get
        the final-layer weights we need for ADS, we switch the config to eager
        for this one layer during decode.  The attention matrix is only
        (heads, 1, seq_len) — a few MB — so no OOM risk.

        During prefill (seq_len >> 1) we leave everything on SDPA so the
        O(seq_len²) eager matrix is never materialized.

        The post-hook restores the config immediately after the layer executes.
        Single-threaded Flask, so no race conditions.
        """
        mgr = self

        def prehook(module, args, kwargs):
            hidden_states = args[0] if args else kwargs.get("hidden_states")
            if hidden_states is not None and hidden_states.shape[1] == 1:
                kwargs["output_attentions"] = True
                mgr._saved_attn_impl = mgr.model.config._attn_implementation
                mgr.model.config._attn_implementation = "eager"
            return args, kwargs
        return prehook

    def _make_layer_posthook_restore_attn(self):
        """Restores config._attn_implementation after the final layer's forward."""
        mgr = self

        def posthook(module, inp, output):
            saved = getattr(mgr, "_saved_attn_impl", None)
            if saved is not None:
                mgr.model.config._attn_implementation = saved
                del mgr._saved_attn_impl
        return posthook

    def set_baseline(self, p_baseline):
        """Pre-compute log(p_baseline) on GPU for fast in-hook KL."""
        device = next(self.model.parameters()).device
        self._log_p_baseline = torch.log(p_baseline.to(device) + 1e-12)

    def _make_lm_head_hook(self):
        mgr = self

        def hook(module, inp, output):
            if not mgr._capturing:
                return
            logits = output[:, -1:, :].detach()
            if mgr._log_p_baseline is None:
                # Calibration mode: store raw logits for baseline computation
                mgr._logit_buffer.append(logits.cpu())
            else:
                # Live mode: compute KL on GPU, store only scalar
                p_ex = F.softmax(logits.squeeze().float(), dim=-1)
                kl = torch.sum(p_ex * (torch.log(p_ex + 1e-12) - mgr._log_p_baseline)).item()
                mgr._kl_buffer.append(kl / mgr._log_vocab)
        return hook

    def register(self):
        """Register hooks on all decoder layers and the LM head.

        Attention weights are only captured on the final layer (for ADS).
        A pre-hook forces output_attentions=True on that layer alone,
        avoiding the OOM from materializing attention on all 64 layers.
        """
        self.remove()

        layers = _get_decoder_layers(self.model)
        final_layer_idx = config.FINAL_ATTN_LAYER

        for i, layer in enumerate(layers):
            h = layer.register_forward_hook(self._make_layer_hook(i))
            self._handles.append(h)

            # Only hook attention on the final layer — full attention matrices
            # on all layers causes OOM with eager attention on 80GB GPUs.
            if i == final_layer_idx:
                h_pre = layer.register_forward_pre_hook(
                    self._make_layer_prehook_force_attn(), with_kwargs=True,
                )
                self._handles.append(h_pre)

                h_post = layer.register_forward_hook(
                    self._make_layer_posthook_restore_attn(),
                )
                self._handles.append(h_post)

                attn_module = _get_attn_module(layer)
                if attn_module is not None:
                    h2 = attn_module.register_forward_hook(self._make_attn_hook(i))
                    self._handles.append(h2)

        lm_head = _get_lm_head(self.model)
        if lm_head is not None:
            h3 = lm_head.register_forward_hook(self._make_lm_head_hook())
            self._handles.append(h3)

        log.info("Registered %d hooks on %d layers", len(self._handles), len(layers))

    def remove(self):
        """Remove all registered hooks."""
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def start_capture(self):
        """Enable capture. Call before model.generate()."""
        self._layer_outputs.clear()
        self._attn_weights.clear()
        self._kl_buffer.clear()
        self._logit_buffer.clear()
        self._capturing = True

    def stop_capture(self):
        """Disable capture. Call after model.generate()."""
        self._capturing = False

    def get_layer_outputs(self):
        """Return list of layer output tensors, ordered by layer index.
        Each tensor: (1, 1, hidden_dim). Represents the residual stream at that depth
        for the final generated token."""
        return [self._layer_outputs[i] for i in sorted(self._layer_outputs.keys())]

    def get_final_layer_attn(self):
        """Return attention weights from the final GatedAttention layer.
        Shape: (1, num_heads, 1, seq_len) or None if not captured."""
        target = config.FINAL_ATTN_LAYER
        if target in self._attn_weights:
            return self._attn_weights[target]
        # Fall back to the highest available attention layer
        if self._attn_weights:
            highest = max(self._attn_weights.keys())
            log.warning(
                "Final layer %d attn not found, using layer %d",
                target, highest,
            )
            return self._attn_weights[highest]
        return None

    def get_logits(self):
        """Return list of raw logit tensors captured during calibration.
        Only populated when _log_p_baseline is None (calibration mode)."""
        return list(self._logit_buffer)

    def get_kl_values(self):
        """Return list of per-token KL divergence values (floats).
        Each value is KL(p_token || p_baseline) / log(vocab_size).
        Computed on GPU during generation, so this is instant."""
        return list(self._kl_buffer)


def _get_decoder_layers(model):
    """Find the list of decoder layers in the model, handling different model classes."""
    # Qwen3NextMoE / Qwen3Moe / Qwen3 / Qwen2
    for attr_path in ["model.layers", "transformer.h", "model.decoder.layers"]:
        obj = model
        try:
            for part in attr_path.split("."):
                obj = getattr(obj, part)
            if hasattr(obj, "__len__") and len(obj) > 0:
                return list(obj)
        except AttributeError:
            continue
    raise RuntimeError("Cannot find decoder layers in model")


def _get_attn_module(layer):
    """Find the self-attention sub-module within a decoder layer."""
    for name in ["self_attn", "attn", "attention"]:
        if hasattr(layer, name):
            return getattr(layer, name)
    return None


def _get_lm_head(model):
    """Find the LM head (final linear projection to vocab)."""
    for name in ["lm_head", "output"]:
        if hasattr(model, name):
            return getattr(model, name)
    return None
