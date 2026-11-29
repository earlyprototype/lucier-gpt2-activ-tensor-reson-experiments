"""Shared float64 model loader, math helpers, and prose-hygiene gates for issue #94."""

import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

torch.set_num_threads(1)

BANNED_SUBSTRINGS = (
    "\u2014",  # em dash
    "\u2015",  # horizontal bar
    "\u2013",  # en dash
    "\u2192",  # rightwards arrow
    "->",
    "=>",
)

BANNED_PHRASES = (
    "load-bearing",
    "orthogonal",
    "crucially",
    "actually",
    "genuinely",
    "nuanced",
    "quietly",
    "grounded in",
    "happy to",
    "let me know",
)


def _pick_local_file(local_dir, standard_name, prefixed_name):
    p_std = os.path.join(local_dir, standard_name)
    if os.path.exists(p_std):
        return p_std
    p_pre = os.path.join(local_dir, prefixed_name)
    if os.path.exists(p_pre):
        return p_pre
    raise FileNotFoundError(
        f"Missing {standard_name} (or {prefixed_name}) in {local_dir}"
    )


def load_gpt2_small(dtype=torch.float64, use_attn_result=True):
    """Load GPT-2 Small (124M) on CPU, supporting offline ATR_GPT2_LOCAL caches."""
    local = os.environ.get("ATR_GPT2_LOCAL")
    if local:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import transformer_lens.loading_from_pretrained as lfp
        import transformer_lens.utils as tlu
        from transformer_lens import HookedTransformer
        from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

        cfg_path = _pick_local_file(local, "config.json", "gpt2-config.json")
        bin_path = _pick_local_file(local, "pytorch_model.bin", "gpt2-pytorch_model.bin")
        vocab_path = _pick_local_file(local, "vocab.json", "gpt2-vocab.json")
        merges_path = _pick_local_file(local, "merges.txt", "gpt2-merges.txt")

        _cfg = GPT2Config.from_json_file(cfg_path)
        sd_weights = torch.load(bin_path, map_location="cpu", weights_only=True)
        hf_model = GPT2LMHeadModel.from_pretrained(None, config=_cfg, state_dict=sd_weights)

        tokenizer = GPT2TokenizerFast(
            vocab_file=vocab_path,
            merges_file=merges_path,
            bos_token="<|endoftext|>",
            eos_token="<|endoftext|>",
            unk_token="<|endoftext|>",
        )
        tokenizer.init_kwargs["name_or_path"] = local

        tokenizer_bos = GPT2TokenizerFast(
            vocab_file=vocab_path,
            merges_file=merges_path,
            bos_token="<|endoftext|>",
            eos_token="<|endoftext|>",
            unk_token="<|endoftext|>",
            add_bos_token=True,
        )
        tokenizer_bos.init_kwargs["name_or_path"] = local
        tlu.get_tokenizer_with_bos = lambda tok: tokenizer_bos

        class _Shim:
            @staticmethod
            def from_pretrained(name, *a, **k):
                return _cfg

        lfp.AutoConfig = _Shim
        model = HookedTransformer.from_pretrained(
            "gpt2", hf_model=hf_model, tokenizer=tokenizer, device="cpu"
        )
    else:
        from transformer_lens import HookedTransformer

        model = HookedTransformer.from_pretrained("gpt2", device="cpu")

    model.eval()
    if use_attn_result:
        model.set_use_attn_result(True)
    if dtype is not None:
        model.to(dtype)
    return model


def fcos(a, b):
    """Exact float64 cosine agreement between two arbitrary-shape tensors."""
    af = a.to(torch.float64).flatten()
    bf = b.to(torch.float64).flatten()
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 0.0
    return float((af @ bf).item() / denom)


def svd_rank1_ratio(tensor_2d):
    """Ratio sigma_2 / sigma_1 of a [T, d_model] state tensor in float64."""
    svals = torch.linalg.svdvals(tensor_2d.to(torch.float64))
    if svals.numel() < 2 or float(svals[0]) == 0.0:
        return 0.0
    return float((svals[1] / svals[0]).item())


def row_spread(tensor_2d):
    """Relative spread of rows around their mean vector in float64."""
    x = tensor_2d.to(torch.float64)
    mean_row = x.mean(dim=0)
    denom = float(mean_row.norm().item())
    if denom == 0.0:
        return 0.0
    return float(((x - mean_row).norm().item()) / (math.sqrt(x.shape[0]) * denom))


def concentration_metrics(values):
    """Concentration statistics on absolute magnitudes |v_i| of a 1D array."""
    arr = np.abs(np.asarray(values, dtype=np.float64))
    n = arr.size
    total = float(arr.sum())
    if n == 0 or total == 0.0:
        return {
            "n": int(n),
            "l1_sum": 0.0,
            "top1_share": 0.0,
            "top5_share": 0.0,
            "top10_share": 0.0,
            "pr_l1_l2": 0.0,
            "pr_l2_l4": 0.0,
            "gini": 0.0,
        }
    desc = np.sort(arr)[::-1]
    asc = desc[::-1]
    sq = arr * arr
    sq_sum = float(sq.sum())
    fourth_sum = float((sq * sq).sum())
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = float((2.0 * np.sum(idx * asc)) / (n * total) - (n + 1.0) / n)
    return {
        "n": int(n),
        "l1_sum": total,
        "top1_share": float(desc[0] / total),
        "top5_share": float(desc[: min(5, n)].sum() / total),
        "top10_share": float(desc[: min(10, n)].sum() / total),
        "pr_l1_l2": float((total * total) / sq_sum) if sq_sum > 0 else 0.0,
        "pr_l2_l4": float((sq_sum * sq_sum) / fourth_sum) if fourth_sum > 0 else 0.0,
        "gini": gini,
    }


def empirical_percentile(sample_values, x):
    """Fraction (0 to 100) of sample_values strictly or weakly below x."""
    arr = np.asarray(sample_values, dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    return float(100.0 * np.mean(arr <= float(x)))


def assert_prose_hygiene(text, label="document"):
    """Enforce repository voice and Dewormer rules on generated prose."""
    errors = []
    for bad in BANNED_SUBSTRINGS:
        if bad in text:
            errors.append(f"{label} contains forbidden character sequence {bad!r}")
    if "!" in text:
        errors.append(f"{label} contains exclamation mark")
    lower = text.lower()
    for phrase in BANNED_PHRASES:
        pat = r"\b" + re.escape(phrase) + r"\b"
        if re.search(pat, lower):
            errors.append(f"{label} contains forbidden phrase {phrase!r}")
    if errors:
        raise AssertionError("; ".join(errors))
