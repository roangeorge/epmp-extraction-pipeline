"""
Model loading and chat template patching.

Handles:
- Loading the model with accelerate for multi-GPU pipeline parallelism
- Patching the chat template to support enable_thinking=False (if needed)
- Tokenizer configuration

Default target: Qwen3-32B (dense, 64 layers, native non-thinking support).
Template patch retained for compatibility with Qwen3.8-2.4T-A95B if used later.
"""

import logging
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

import config

log = logging.getLogger(__name__)


def _patch_template(tokenizer):
    """Remove the hard block on enable_thinking=False and add empty-think-block
    non-thinking support, matching Qwen3.8-27B's official approach."""

    t = tokenizer.chat_template

    t = t.replace(
        """{%- if enable_thinking is defined and enable_thinking is false %}
    {{- raise_exception('Disabling thinking is not supported.') }}
{%- endif %}""",
        ""
    )

    t = t.replace(
        """{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n<think>\\n' }}
{%- endif %}""",
        """{%- if add_generation_prompt %}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}
    {%- else %}
        {{- '<|im_start|>assistant\\n<think>\\n' }}
    {%- endif %}
{%- endif %}"""
    )

    t = t.replace(
        """{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}""",
        """{%- if enable_thinking is defined and enable_thinking is false %}
    {%- set resolved_reasoning_effort = 'none' %}
{%- else %}
    {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}
{%- endif %}"""
    )

    t = t.replace(
        """{%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}""",
        """{%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low', 'none') %}"""
    )

    t = t.replace(
        """{%- if preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\\n' + content }}
        {%- endif %}""",
        """{%- if enable_thinking is defined and enable_thinking is false %}
            {{- '<|im_start|>' + message.role + '\\n' + content }}
        {%- elif preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\\n' + content }}
        {%- endif %}"""
    )

    tokenizer.chat_template = t
    return tokenizer


def load_model_and_tokenizer(model_id=None):
    """Load the model and tokenizer. Returns (model, tokenizer).

    The model is loaded with:
    - BF16 precision
    - device_map="auto" for pipeline parallelism across GPUs
    - attn_implementation="sdpa" for memory-efficient attention (O(seq_len) not O(seq_len^2))
    - hooks.py forces eager fallback on the final layer during decode to capture ADS weights
    """
    model_id = model_id or config.MODEL_ID
    log.info("Loading tokenizer from %s", model_id)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    # Check if template needs patching (2.4T model blocks non-thinking)
    if "Disabling thinking is not supported" in (tokenizer.chat_template or ""):
        log.info("Patching chat template for non-thinking support")
        tokenizer = _patch_template(tokenizer)
    else:
        log.info("Chat template already supports non-thinking, no patch needed")

    log.info("Loading model from %s", model_id)
    # Warm up the CUDA context fully before accelerate's memory probe runs.
    # Without this, mem_get_info() inside from_pretrained can hit "device busy"
    # on fresh containers even when torch.cuda.is_available() returns True.
    if torch.cuda.is_available():
        _warm = torch.zeros(1, device="cuda")
        del _warm
        torch.cuda.synchronize()
    device_map = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        attn_implementation="sdpa",
    )
    # SDPA uses PyTorch's scaled_dot_product_attention which runs the flash
    # kernel on A100s — O(seq_len) memory instead of the O(seq_len^2) eager
    # attention matrices that OOM at ~5500 tokens.  For the ADS scalar we
    # need attention weights from the final layer; hooks.py forces
    # output_attentions=True on that layer during decode steps only, which
    # makes transformers fall back to eager for that single (1, heads, 1, seq)
    # computation — a few MB, trivially safe.
    model.eval()

    num_layers = model.config.num_hidden_layers
    hidden_dim = model.config.hidden_size
    vocab = model.config.vocab_size
    log.info(
        "Model loaded: %d layers, hidden_dim=%d, vocab=%d",
        num_layers, hidden_dim, vocab,
    )

    # Update config with actual model values
    config.NUM_LAYERS = num_layers
    config.HIDDEN_DIM = hidden_dim
    config.VOCAB_SIZE = vocab
    config.FINAL_ATTN_LAYER = num_layers - 1

    return model, tokenizer


def format_prompt(tokenizer, messages, add_generation_prompt=True):
    """Format messages into a prompt string with non-thinking mode."""
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
    )


def tokenize_prompt(tokenizer, messages, add_generation_prompt=True):
    """Format and tokenize messages. Returns input_ids tensor."""
    prompt_str = format_prompt(tokenizer, messages, add_generation_prompt)
    encoded = tokenizer(prompt_str, return_tensors="pt")
    return encoded.input_ids
