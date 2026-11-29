"""Exact component radial self-gain attribution at the prolet fixed point (issue #94 Part A).

Executes the docs/ALIGNMENT_REVIEW.md section 3.2 protocol in torch.float64 throughout:

1. Pre-registered Candidate Explanation mapping (C3, linked to issue #95 CE1 to CE11)
   stated explicitly before any attribution numbers are computed:
   - CE1 (corpus composition) and CE2 (tokeniser structure): not directly decidable
     from single-model weights or fixed-point attribution alone; marked out of scope.
   - CE3 (readout geometry): tested via 1,000 isotropic random directions in 768
     dimensions and >= 2,500 ordinary single-pass GPT-2 Small layer-11 outputs. If
     random directions rarely decode to prolet and ordinary outputs sit in a known
     embedding-cone band, readout gain alone does not manufacture prolet.
   - CE4 (feature saturation): supported if a small set of dominant feed-forward
     neurons or attention heads sustain the radial gain and decode to political
     economy vocabulary at high specificity without collapsing into generic cone
     noise; weakened if top writers promote unrelated lexical sets.
   - CE5 (contingency) and CE8 (superposition interference): strengthened if the
     radial gain is carried by diffuse or heterogeneous components whose individual
     readouts span unrelated themes that only sum to prolet collectively, or if
     component concentration does not exceed random on-shell directions (C2).
   - CE6 (massive activations / sink coordinates): tested directly with zero extra
     passes by measuring the fraction of squared norm of v_hat* inside GPT-2 Small's
     10 massive-activation coordinates (sink_profile.json) and decoding both those
     10 coordinates alone and the complementary 758 coordinates alone.
   - CE7 (declarative or manifesto register rather than socialism): tested by
     comparing logit ranks of held-out non-political proclamation words against
     specifically socialist words in the settled state's full vocabulary distribution.
   - CE9 (single-circuit artefact, one or two attention heads' OV circuits):
     falsified if radial support is dominated by feed-forward blocks rather than one
     or two heads and if single-head loop ablations fail to collapse the attractor
     (unlike L11.H8 on the Divine cycle in finding F17).
   - CE10 (early training trajectory): requires training checkpoints that GPT-2 Small
     does not publish; marked out of scope.
   - CE11 (apparatus injection-scale dependence): resolved at landscape level by the
     21-level injection-scale sweep (caveat 19), which brackets the five-basin band
     between roughly 50x and 300x natural entry norm; all alpha_c and lambda values
     here are explicitly shell-indexed at nu = 1392.6476 (roughly 70x natural norm).

2. Hard Preconditions (asserted before attribution):
   - P1 (Frame & Shell Rescale): rescale post-forward state_prolet.pt (norm 5230.6549,
     T = 12) onto the injection shell nu = 1392.6476 before the forward pass in
     float64; assert rank-1 collapse sigma_2 / sigma_1 < 1e-6; compare raw archived
     v_hat* against exact row-symmetrised v_hat*_sym and 20-pass float64-refined
     v_hat*_refined.
   - P2 (Zero-Nudge Fixed-Point Residual First): measure lambda_check = ||F(v_hat*)|| / nu
     against 3.755905 and 1 - cos(F(v_hat*), v_hat*) in float64; verify exact equivalence
     between engine hook injection and pure block cascade.
   - P3 (Archived Distinct-State Audit): audit all 8 archived tensors from
     contraction/RESULTS.md, verifying Semantic == Control_prolet_Semantic and
     Syntactic == Divine_Syntactic, plus pairwise cosines and top-10 readout overlap
     across all four prolet prompt runs.

3. Part A Exact Decomposition:
   - Step 2a: 24-term block closure (12 hook_attn_out + 12 hook_mlp_out) to < 1e-12.
   - Step 2b: 168-term closure (144 heads + 12 attn.b_O biases + 12 MLPs) to < 1e-12,
     plus perpendicular write norms ||c_perp|| / nu and cancellation ratio, plus
     explicit measurement of the two naive failure modes warned in ALIGNMENT_REVIEW.md
     section 3.2 (omitting the 12 attn.b_O biases, and applying blocks to v_hat* in
     isolation instead of reading in-pass hooks).

4. Controls & Mechanistic Probes:
   - C1 (Contrast States): second distinct archived prolet state (Lucier, T = 15,
     nu = 1645.70), Nonsense and Imperative prolet states, historical-pin Anarch,
     solidarity, and till states, Divine midpoint M_sym and float64-refined phases A*
     and B* (both radial self-gain and flip-axis projection along d_sym), Run 17
     matched-nu noise terminals (prolet, Spells, bourgeois, agitation), and the old
     mis-scaled state_noise.pt (explicitly flagged with caveat 18).
   - C2 (100 Random On-Shell Row-Uniform Directions Null): seeded N = 100 isotropic
     row-uniform directions on the exact nu = 1392.6476 shell at T = 12.
   - Neuron-Level Drill-Down + #98 Empirical Ordinary-Output Cone Control: exact
     36,864-neuron + 12-mlp-bias decomposition across all 12 layers (closure < 1e-12),
     decoding top supporting and opposing neurons alongside an empirical baseline of
     >= 2,500 ordinary single-pass GPT-2 Small layer-11 residual outputs, 1,000
     isotropic directions, and 1,000 random single-token embeddings.
   - X3 (Weights-Only L11.H8 vs Unembedding Frequency Pole, from #96): reproduce F13's
     cos(d_sym, u_geom01) = -0.596 gate first, then rank all 144 heads' W_OV write
     directions and W_O norms against the frequency / under-trained pole axes and
     mean(W_U).
   - Causal Single-Component Loop Ablation at prolet: 50-pass and 200-pass float64
     loop ablations zeroing each top-5 radial supporter individually, all top-3 heads
     jointly, and a same-layer low-alpha control head.
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atr_engine import run_atr_loop  # noqa: E402
import prompt_library  # noqa: E402
from experiments.prolet_attribution._common import (  # noqa: E402
    concentration_metrics,
    empirical_percentile,
    fcos,
    load_gpt2_small,
    row_spread,
    svd_rank1_ratio,
)

OUT_DIR = HERE / "output"
DIVINE_DIR = REPO_ROOT / "experiments" / "gpt2_small" / "output_divine_motion"
CONF_DIR = REPO_ROOT / "experiments" / "gpt2_small" / "output_confidence"
NOISE17_PATH = REPO_ROOT / "experiments" / "noise_rerun" / "output" / "results.pt"
STAGE_A_PATH = REPO_ROOT / "experiments" / "nu_sweep" / "output" / "stage_a_results.pt"
SINK_JSON = REPO_ROOT / "experiments" / "sink_geometry" / "output" / "sink_profile.json"

NULL_SEED = 20260894
N_RANDOM_SHELL = 100
N_RANDOM_ISO = 1000
N_RANDOM_SINGLE_EMB = 1000

CE_PREREGISTRATION = {
    "CE1_corpus_composition": (
        "Out of scope for single-model fixed-point attribution; requires WebText or "
        "OpenWebText duplication statistics."
    ),
    "CE2_tokeniser_structure": (
        "Out of scope for single-model attribution; requires a matched-corpus model "
        "with a different tokeniser."
    ),
    "CE3_readout_geometry": (
        "Tested via 1,000 isotropic directions in 768 dimensions and >= 2,500 ordinary "
        "single-pass GPT-2 Small outputs; weakened if isotropic directions almost never "
        "decode to prolet while ordinary outputs place prolet's top-10 embedding cosine "
        "inside the normal emission distribution."
    ),
    "CE4_feature_saturation": (
        "Tested via Part A component attribution and 36,864-neuron decomposition; "
        "supported only if top radial-gain contributors specifically promote political "
        "economy tokens beyond embedding-cone alignment."
    ),
    "CE5_contingency": (
        "Tested via component and neuron concentration against the 100-random-direction "
        "on-shell null (C2) and lexical diversity of top neuron writes; strengthened if "
        "support is spread across generic or multi-thematic units."
    ),
    "CE6_massive_activations": (
        "Tested directly by projecting v_hat* onto GPT-2 Small's 10 massive-activation "
        "dimensions from sink_profile.json and decoding both the 10-coordinate slice "
        "and the 758-coordinate masked complement."
    ),
    "CE7_manifesto_register": (
        "Tested by ranking held-out non-political proclamation vocabulary against "
        "specifically socialist vocabulary in the settled state's full logit vector."
    ),
    "CE8_superposition_interference": (
        "Tested via neuron-level concentration and readout heterogeneity across the "
        "36,864 feed-forward neurons; strengthened if many neurons with non-socialist "
        "individual decodes combine to produce prolet."
    ),
    "CE9_single_circuit_artefact": (
        "Tested directly by 168-component radial shares and 50/200-pass single-component "
        "loop ablations; falsified if feed-forward blocks dominate single heads and no "
        "single attention head ablation collapses prolet."
    ),
    "CE10_training_trajectory": (
        "Out of scope on GPT-2 Small due to absence of intermediate training checkpoints."
    ),
    "CE11_apparatus_dependence": (
        "Resolved at landscape level by the 21-level injection-scale sweep (caveat 19: "
        "five-basin band holds across roughly 50x to 300x natural entry norm); all alpha_c "
        "values here are explicitly shell-indexed at nu = 1392.6476."
    ),
}


def labels_24():
    out = []
    for l in range(12):
        out.append(f"L{l}.Attn")
        out.append(f"L{l}.MLP")
    return out


def labels_168():
    out = []
    for l in range(12):
        for h in range(12):
            out.append(f"L{l}.H{h}")
        out.append(f"L{l}.b_O")
        out.append(f"L{l}.MLP")
    return out


def forward_blocks(model, x_2d):
    """Pure block cascade on a [T, 768] tensor in model's dtype."""
    resid = x_2d.unsqueeze(0)
    for blk in model.blocks:
        resid = blk(resid)
    return resid[0]


def scaffold_tokens(model, seq_len):
    """Build a [1, seq_len] token-ID scaffold of BOS tokens for hook-injected passes."""
    bos_id = int(model.tokenizer.bos_token_id)
    return torch.full((1, int(seq_len)), bos_id, dtype=torch.long)


def run_hooked_attribution(model, v_hat, include_mlp_post=False, aux_axis=None, check_hook_result=False):
    """Run one float64 hooked forward pass at on-shell state v_hat ([T, 768]).

    Asserts exact 24-term and 168-term closure to < 1e-12.
    """
    v_hat = v_hat.to(torch.float64)
    seq_len = v_hat.shape[0]
    nu_sq = float((v_hat.flatten() @ v_hat.flatten()).item())
    nu = math.sqrt(nu_sq)
    u_hat_flat = v_hat.flatten() / nu

    wanted = {"blocks.11.hook_resid_post"}
    for l in range(12):
        wanted.add(f"blocks.{l}.hook_attn_out")
        wanted.add(f"blocks.{l}.hook_mlp_out")
        wanted.add(f"blocks.{l}.attn.hook_z")
        if check_hook_result:
            wanted.add(f"blocks.{l}.attn.hook_result")
        if include_mlp_post:
            wanted.add(f"blocks.{l}.mlp.hook_post")

    toks = scaffold_tokens(model, seq_len)

    def inj_hook(resid, hook, tensor=v_hat):
        resid[0, :, :] = tensor
        return resid

    if check_hook_result:
        model.set_use_attn_result(True)
    model.add_hook("blocks.0.hook_resid_pre", inj_hook)
    try:
        with torch.no_grad():
            _, cache = model.run_with_cache(
                toks, names_filter=lambda n: n in wanted
            )
    finally:
        model.reset_hooks()
        if check_hook_result:
            model.set_use_attn_result(False)

    fv = cache["blocks.11.hook_resid_post"][0]
    lam_norm = float(fv.norm().item() / nu)
    cos_fv = fcos(fv, v_hat)
    g_rad = float(((fv.flatten() @ v_hat.flatten()).item()) / nu_sq - 1.0)
    delta_total = fv - v_hat
    delta_perp = delta_total.flatten() - (delta_total.flatten() @ u_hat_flat) * u_hat_flat
    net_perp_over_nu = float(delta_perp.norm().item() / nu)

    alpha_24 = []
    perp_24 = []
    for l in range(12):
        for hname in (f"blocks.{l}.hook_attn_out", f"blocks.{l}.hook_mlp_out"):
            w = cache[hname][0]
            wf = w.flatten()
            a = float((wf @ v_hat.flatten()).item() / nu_sq)
            wp = wf - (wf @ u_hat_flat) * u_hat_flat
            alpha_24.append(a)
            perp_24.append(float(wp.norm().item() / nu))

    closure_24 = abs(sum(alpha_24) - g_rad)
    assert closure_24 < 1e-12, f"24-term closure failed: {closure_24:.3e}"

    alpha_168 = []
    perp_168 = []
    aux_168 = []
    z_wo_max_diff = 0.0
    if aux_axis is not None:
        aux_flat = aux_axis.to(torch.float64).flatten()
        aux_unit = aux_flat / aux_flat.norm()
    else:
        aux_unit = None

    for l in range(12):
        z = cache[f"blocks.{l}.attn.hook_z"][0]  # [T, 12, 64]
        with torch.no_grad():
            res = torch.einsum("thd,hdm->thm", z, model.W_O[l])
            if check_hook_result:
                hr = cache[f"blocks.{l}.attn.hook_result"][0]
                z_wo_max_diff = max(z_wo_max_diff, float((hr - res).abs().max().item()))
        for h in range(12):
            wh = res[:, h, :].flatten()
            a = float((wh @ v_hat.flatten()).item() / nu_sq)
            wp = wh - (wh @ u_hat_flat) * u_hat_flat
            alpha_168.append(a)
            perp_168.append(float(wp.norm().item() / nu))
            if aux_unit is not None:
                aux_168.append(float((wh @ aux_unit).item() / nu))

        b_o = model.blocks[l].attn.b_O.unsqueeze(0).expand_as(v_hat).flatten()
        ab = float((b_o @ v_hat.flatten()).item() / nu_sq)
        bp = b_o - (b_o @ u_hat_flat) * u_hat_flat
        alpha_168.append(ab)
        perp_168.append(float(bp.norm().item() / nu))
        if aux_unit is not None:
            aux_168.append(float((b_o @ aux_unit).item() / nu))

        wm = cache[f"blocks.{l}.hook_mlp_out"][0].flatten()
        am = float((wm @ v_hat.flatten()).item() / nu_sq)
        mp = wm - (wm @ u_hat_flat) * u_hat_flat
        alpha_168.append(am)
        perp_168.append(float(mp.norm().item() / nu))
        if aux_unit is not None:
            aux_168.append(float((wm @ aux_unit).item() / nu))

    closure_168_vs_24 = abs(sum(alpha_168) - sum(alpha_24))
    closure_168_vs_grad = abs(sum(alpha_168) - g_rad)
    assert closure_168_vs_24 < 1e-12, f"168-vs-24 closure failed: {closure_168_vs_24:.3e}"
    assert closure_168_vs_grad < 1e-12, f"168-vs-target closure failed: {closure_168_vs_grad:.3e}"
    assert z_wo_max_diff < 1e-12, f"hook_result vs z@W_O mismatch: {z_wo_max_diff:.3e}"

    out = {
        "nu": nu,
        "seq_len": int(seq_len),
        "lambda_norm": lam_norm,
        "cos_fv_vhat": cos_fv,
        "one_minus_cos": float(1.0 - cos_fv),
        "radial_self_gain": g_rad,
        "closure_24_abs_err": closure_24,
        "closure_168_vs_24_abs_err": closure_168_vs_24,
        "closure_168_vs_target_abs_err": closure_168_vs_grad,
        "z_wo_identity_max_err": z_wo_max_diff,
        "net_perp_over_nu": net_perp_over_nu,
        "sum_perp_24_over_nu": float(sum(perp_24)),
        "sum_perp_168_over_nu": float(sum(perp_168)),
        "perp_cancellation_ratio_168": (
            float(net_perp_over_nu / sum(perp_168)) if sum(perp_168) > 0 else 0.0
        ),
        "alpha_24": alpha_24,
        "perp_24": perp_24,
        "alpha_168": alpha_168,
        "perp_168": perp_168,
        "conc_24": concentration_metrics(alpha_24),
        "conc_168": concentration_metrics(alpha_168),
    }
    if aux_unit is not None:
        out["aux_proj_168_over_nu"] = aux_168
    if include_mlp_post:
        out["_mlp_posts"] = [cache[f"blocks.{l}.mlp.hook_post"][0].detach().clone() for l in range(12)]
    out["_fv"] = fv.detach().clone()
    return out


def decode_vec(model, vec_1d, k=20):
    """Decode a 768-D vector through ln_final and W_U + b_U in float64."""
    with torch.no_grad():
        x = vec_1d.to(torch.float64)
        normed = model.ln_final(x)
        logits = normed @ model.W_U + model.b_U
        probs = torch.softmax(logits, dim=-1)
        top_p, top_i = torch.topk(probs, k)
        top_l = logits[top_i]
        entropy = float(-(probs * torch.log(probs.clamp_min(1e-30))).sum().item())
        ids = [int(i) for i in top_i]
        toks = [model.tokenizer.decode([i]) for i in ids]
        return {
            "top_ids": ids,
            "top_tokens": toks,
            "top_probs": [float(p) for p in top_p],
            "top1_token": toks[0],
            "top1_prob": float(top_p[0]),
            "logit_margin": float((top_l[0] - top_l[1]).item()),
            "entropy_nats": entropy,
            "logits": logits,
            "ln_x": normed,
        }


def chordness_from_ids(w_e_unit, token_ids):
    """Mean pairwise W_E cosine among top-k token IDs (F8's chordness definition)."""
    ids = list(token_ids)
    n = len(ids)
    if n < 2:
        return 0.0
    sub = w_e_unit[ids]
    sim = sub @ sub.T
    return float(((sim.sum() - n) / (n * (n - 1))).item())


def refine_fixed_point(model, y_init, nu, max_passes=600, tol=1e-15):
    """Refine a row-uniform state on the nu shell in float64 using fast T=1 steps."""
    y0 = y_init.to(torch.float64)
    T = int(y0.shape[0])
    nu_f = float(nu)
    nu_row = nu_f / math.sqrt(T)
    u = y0.mean(dim=0)
    u = u * (nu_row / u.norm())
    with torch.no_grad():
        for _ in range(max_passes):
            fu = forward_blocks(model, u.unsqueeze(0))[0]
            u_next = fu * (nu_row / fu.norm())
            if float(((u_next - u).norm() / nu_row).item()) < tol:
                u = u_next
                break
            u = u_next
        y = u.unsqueeze(0).expand(T, u.shape[0]).clone()
        y = y * (nu_f / y.norm())
        fy_last = forward_blocks(model, y)
        y_next = fy_last * (nu_f / fy_last.norm())
        rel_res = float(((y_next - y).norm() / nu_f).item())
    return y, rel_res


def refine_period2(model, a_init, nu, max_cycles=600, tol=1e-15):
    """Refine a row-uniform period-2 cycle on the nu shell in float64."""
    a0 = a_init.to(torch.float64)
    T = int(a0.shape[0])
    nu_f = float(nu)
    nu_row = nu_f / math.sqrt(T)
    ua = a0.mean(dim=0)
    ua = ua * (nu_row / ua.norm())
    with torch.no_grad():
        for _ in range(max_cycles):
            fb = forward_blocks(model, ua.unsqueeze(0))[0]
            ub = fb * (nu_row / fb.norm())
            fa = forward_blocks(model, ub.unsqueeze(0))[0]
            ua_next = fa * (nu_row / fa.norm())
            if float(((ua_next - ua).norm() / nu_row).item()) < tol:
                ua = ua_next
                break
            ua = ua_next
        a = ua.unsqueeze(0).expand(T, ua.shape[0]).clone()
        a = a * (nu_f / a.norm())
        b = forward_blocks(model, a)
        b = b * (nu_f / b.norm())
        a2 = forward_blocks(model, b)
        a2 = a2 * (nu_f / a2.norm())
        cycle_res = float(((a2 - a).norm() / nu_f).item())
    return a, b, cycle_res


def summarize_top_components(names, alphas, perps=None, top_n=12):
    idx_desc = sorted(range(len(alphas)), key=lambda i: -alphas[i])
    idx_asc = sorted(range(len(alphas)), key=lambda i: alphas[i])
    idx_abs = sorted(range(len(alphas)), key=lambda i: -abs(alphas[i]))

    def pack(indices):
        rows = []
        for i in indices[:top_n]:
            row = {"component": names[i], "alpha": float(alphas[i])}
            if perps is not None:
                row["perp_over_nu"] = float(perps[i])
            rows.append(row)
        return rows

    return {
        "top_positive": pack(idx_desc),
        "top_negative": pack(idx_asc),
        "top_abs": pack(idx_abs),
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Issue #94 Part A: Exact Component Attribution & Controls ===", flush=True)
    print("[0] Pre-registered CE1 to CE11 discrimination protocol loaded.", flush=True)

    # First load in float32 briefly to verify engine initial_norm & Divine gate
    model_f32 = load_gpt2_small(dtype=torch.float32, use_attn_result=False)
    sp = torch.load(DIVINE_DIR / "state_prolet.pt", map_location="cpu", weights_only=False)
    sd = torch.load(DIVINE_DIR / "state_divine.pt", map_location="cpu", weights_only=False)
    sn = torch.load(DIVINE_DIR / "state_noise.pt", map_location="cpu", weights_only=False)
    ct = torch.load(CONF_DIR / "converged_tensors.pt", map_location="cpu", weights_only=False)

    PROMPTS_FIVE = {
        "Lucier": "Am I sitting in a room different from the one you are in now",
        "Semantic": "The Eiffel Tower is located in the city of",
        "Syntactic": "The cat sat on the mat and then the",
        "Nonsense": "Flurb glex morp wintly skade",
        "Imperative": "Calculate the sum of all prime numbers below",
    }
    iter0_norms_f32 = {}
    with torch.no_grad():
        for k, pr in PROMPTS_FIVE.items():
            _, c0 = model_f32.run_with_cache(
                pr, names_filter=lambda n: n == "blocks.11.hook_resid_post"
            )
            iter0_norms_f32[k] = float(c0["blocks.11.hook_resid_post"][0].norm().item())

    # Engine equivalence gate in float32 (Standing Rule 3)
    snaps_eq = run_atr_loop(
        model_f32, PROMPTS_FIVE["Semantic"], 0, 11, 2, [0, 1, 2], verbose=False
    )
    nu_eq = snaps_eq[0]["tensor_norm"]
    x1_blk = forward_blocks(
        model_f32, snaps_eq[0]["tensor"] * (nu_eq / snaps_eq[0]["tensor"].norm())
    )
    engine_equiv_err_f32 = float((x1_blk.cpu() - snaps_eq[1]["tensor"]).norm().item())
    assert engine_equiv_err_f32 < 1e-4, f"Engine equivalence failed: {engine_equiv_err_f32}"
    print(f"[gate] Engine vs block-cascade f32 diff: {engine_equiv_err_f32:.3e}", flush=True)

    # Promote model to float64 for all Part A and control computations
    del model_f32
    model = load_gpt2_small(dtype=torch.float64, use_attn_result=False)
    w_e = model.W_E.detach().to(torch.float64)
    w_e_unit = w_e / w_e.norm(dim=-1, keepdim=True)
    mean_we = w_e.mean(dim=0)
    mean_we_unit = mean_we / mean_we.norm()

    # ------------------------------------------------------------------
    # PRECONDITION P1, P2, P3
    # ------------------------------------------------------------------
    v_star_raw = sp["current_tensor"].to(torch.float64)
    nu_prolet = float(sp["initial_norm"])
    T_prolet, d_model = v_star_raw.shape
    assert T_prolet == 12 and d_model == 768
    norm_v_star_raw = float(v_star_raw.norm().item())
    c_rescale = nu_prolet / norm_v_star_raw

    v_hat_raw = v_star_raw * c_rescale
    assert abs(float(v_hat_raw.norm().item()) - nu_prolet) < 1e-11
    sig_ratio_raw = svd_rank1_ratio(v_hat_raw)
    assert sig_ratio_raw < 1e-6, f"P1 rank-1 check failed: {sig_ratio_raw}"

    # Row-symmetrised state on exact shell
    u_mean_raw = v_hat_raw.mean(dim=0)
    v_hat_sym = u_mean_raw.unsqueeze(0).expand(T_prolet, d_model).clone()
    v_hat_sym = v_hat_sym * (nu_prolet / v_hat_sym.norm())
    sym_rel_diff = float(((v_hat_raw - v_hat_sym).norm() / nu_prolet).item())

    # 25-pass+ float64 refined fixed point on exact shell
    v_hat_refined, refined_rel_res = refine_fixed_point(model, v_hat_sym, nu_prolet)
    assert refined_rel_res < 1e-13, f"Float64 refinement did not converge: {refined_rel_res}"

    # Pure block cascade vs hook injection equivalence in float64
    with torch.no_grad():
        fv_blocks = forward_blocks(model, v_hat_raw)
    attr_prolet_raw = run_hooked_attribution(
        model, v_hat_raw, include_mlp_post=True, check_hook_result=True
    )
    hook_vs_blocks_f64 = float((fv_blocks - attr_prolet_raw["_fv"]).norm().item())
    hook_vs_blocks_f64_rel = float(hook_vs_blocks_f64 / fv_blocks.norm().item())
    assert hook_vs_blocks_f64_rel < 1e-13, (
        f"f64 hook vs blocks relative mismatch: {hook_vs_blocks_f64_rel} (abs {hook_vs_blocks_f64})"
    )

    # Hard P2 gates
    assert abs(attr_prolet_raw["lambda_norm"] - 3.755905) < 5e-5, "P2 lambda_check out of range"
    assert attr_prolet_raw["one_minus_cos"] < 1e-10, "P2 direction residual too large"

    attr_prolet_sym = run_hooked_attribution(model, v_hat_sym, include_mlp_post=False)
    attr_prolet_ref = run_hooked_attribution(model, v_hat_refined, include_mlp_post=False)
    max_alpha_diff_sym = float(
        np.max(np.abs(np.array(attr_prolet_raw["alpha_168"]) - np.array(attr_prolet_sym["alpha_168"])))
    )
    max_alpha_diff_ref = float(
        np.max(np.abs(np.array(attr_prolet_raw["alpha_168"]) - np.array(attr_prolet_ref["alpha_168"])))
    )

    print(
        f"[P1] T={T_prolet}, ||v*||={norm_v_star_raw:.6f}, nu={nu_prolet:.6f}, "
        f"c={c_rescale:.8f}, sigma2/sigma1={sig_ratio_raw:.3e}, "
        f"sym_diff={sym_rel_diff:.3e}",
        flush=True,
    )
    print(
        f"[P2] lambda_check={attr_prolet_raw['lambda_norm']:.9f}, "
        f"1-cos={attr_prolet_raw['one_minus_cos']:.3e}, "
        f"refined_1-cos={attr_prolet_ref['one_minus_cos']:.3e}, "
        f"24-err={attr_prolet_raw['closure_24_abs_err']:.3e}, "
        f"168-err={attr_prolet_raw['closure_168_vs_target_abs_err']:.3e}",
        flush=True,
    )

    # P3: Audit all 8 archived tensors from contraction/RESULTS.md
    archived_8 = {
        "Control_prolet_Semantic": (sp["current_tensor"].to(torch.float64), float(sp["initial_norm"])),
        "Divine_Syntactic": (sd["current_tensor"].to(torch.float64), float(sd["initial_norm"])),
        "Control_noise": (sn["current_tensor"].to(torch.float64), float(sn["initial_norm"])),
        "Lucier": (ct["Lucier"].to(torch.float64), iter0_norms_f32["Lucier"]),
        "Semantic": (ct["Semantic"].to(torch.float64), iter0_norms_f32["Semantic"]),
        "Syntactic": (ct["Syntactic"].to(torch.float64), iter0_norms_f32["Syntactic"]),
        "Nonsense": (ct["Nonsense"].to(torch.float64), iter0_norms_f32["Nonsense"]),
        "Imperative": (ct["Imperative"].to(torch.float64), iter0_norms_f32["Imperative"]),
    }
    p3_table = {}
    for name, (tens, nu_val) in archived_8.items():
        dec = decode_vec(model, tens.mean(dim=0), k=10)
        p3_table[name] = {
            "seq_len": int(tens.shape[0]),
            "raw_norm": float(tens.norm().item()),
            "nu_shell": float(nu_val),
            "nu_per_row": float(nu_val / math.sqrt(tens.shape[0])),
            "sigma2_over_sigma1": svd_rank1_ratio(tens),
            "row_spread": row_spread(tens),
            "top1_token": dec["top1_token"],
            "top1_prob": dec["top1_prob"],
            "top10_ids": dec["top_ids"],
            "top10_tokens": dec["top_tokens"],
            "chordness_top10": chordness_from_ids(w_e_unit, dec["top_ids"]),
        }

    cos_sem_dup = fcos(
        archived_8["Control_prolet_Semantic"][0].mean(0),
        archived_8["Semantic"][0].mean(0),
    )
    cos_syn_dup = fcos(
        archived_8["Divine_Syntactic"][0].mean(0),
        archived_8["Syntactic"][0].mean(0),
    )
    assert (1.0 - cos_sem_dup) < 1e-12, "P3 Semantic duplicate gate failed"
    assert (1.0 - cos_syn_dup) < 1e-9, "P3 Syntactic duplicate gate failed"

    prolet_four_names = ["Semantic", "Nonsense", "Imperative", "Lucier"]
    prolet_pairwise = {}
    distinct_top10_unordered = set()
    distinct_top10_ordered = set()
    for i, na in enumerate(prolet_four_names):
        distinct_top10_unordered.add(frozenset(p3_table[na]["top10_ids"]))
        distinct_top10_ordered.add(tuple(p3_table[na]["top10_ids"]))
        for nb in prolet_four_names[i + 1 :]:
            prolet_pairwise[f"{na}_vs_{nb}"] = {
                "cos": fcos(archived_8[na][0].mean(0), archived_8[nb][0].mean(0)),
                "one_minus_cos": float(
                    1.0 - fcos(archived_8[na][0].mean(0), archived_8[nb][0].mean(0))
                ),
                "top10_jaccard": float(
                    len(set(p3_table[na]["top10_ids"]) & set(p3_table[nb]["top10_ids"]))
                    / len(set(p3_table[na]["top10_ids"]) | set(p3_table[nb]["top10_ids"]))
                ),
                "exact_same_top10_set": set(p3_table[na]["top10_ids"]) == set(p3_table[nb]["top10_ids"]),
                "exact_same_top10_order": p3_table[na]["top10_ids"] == p3_table[nb]["top10_ids"],
            }

    assert len(distinct_top10_unordered) == 2, (
        f"Expected 2 distinct unordered prolet top-10 sets, got {len(distinct_top10_unordered)}"
    )
    print(
        f"[P3] Duplicate checks PASS: 1-cos(Semantic,Control)={1-cos_sem_dup:.3e}, "
        f"1-cos(Syntactic,Divine)={1-cos_syn_dup:.3e}; distinct prolet unordered top-10 sets="
        f"{len(distinct_top10_unordered)} (ordered={len(distinct_top10_ordered)})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # TWO NAIVE FAILURE MODES WARNED IN ALIGNMENT_REVIEW.md SECTION 3.2
    # ------------------------------------------------------------------
    names_24 = labels_24()
    names_168 = labels_168()
    a168 = attr_prolet_raw["alpha_168"]

    # Failure mode B: omitting the 12 attn.b_O bias terms ("156 components")
    bias_indices = [i for i, nm in enumerate(names_168) if nm.endswith(".b_O")]
    non_bias_indices = [i for i, nm in enumerate(names_168) if not nm.endswith(".b_O")]
    sum_156_no_bias = float(sum(a168[i] for i in non_bias_indices))
    sum_12_bias = float(sum(a168[i] for i in bias_indices))
    sum_144_heads = float(
        sum(a168[i] for i, nm in enumerate(names_168) if ".H" in nm)
    )
    sum_12_mlps = float(
        sum(a168[i] for i, nm in enumerate(names_168) if nm.endswith(".MLP"))
    )

    # Failure mode A: applying each block in isolation directly to v_hat_raw
    # instead of reading hooks on the accumulated mid-pass residual!
    isolated_24 = []
    with torch.no_grad():
        x_in = v_hat_raw.unsqueeze(0)
        nu_sq = nu_prolet * nu_prolet
        for l in range(12):
            blk = model.blocks[l]
            ln1_x = blk.ln1(x_in)
            attn_iso = blk.attn(ln1_x, ln1_x, ln1_x)[0]
            ln2_x = blk.ln2(x_in)
            mlp_iso = blk.mlp(ln2_x)[0]
            isolated_24.append(float((attn_iso.flatten() @ v_hat_raw.flatten()).item() / nu_sq))
            isolated_24.append(float((mlp_iso.flatten() @ v_hat_raw.flatten()).item() / nu_sq))
    sum_isolated_24 = float(sum(isolated_24))

    print(
        f"[Part A checks] True radial gain={attr_prolet_raw['radial_self_gain']:.6f} "
        f"(MLPs={sum_12_mlps:+.6f}, Heads={sum_144_heads:+.6f}, b_O={sum_12_bias:+.6f}); "
        f"156-term no-bias={sum_156_no_bias:.6f} (err={abs(sum_156_no_bias - attr_prolet_raw['radial_self_gain']):.3e}); "
        f"naive isolated block sum={sum_isolated_24:.6f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # CONTROL C1: CONTRAST STATES
    # ------------------------------------------------------------------
    contrast_results = {}

    def add_contrast(key, description, tensor_2d, nu_val, aux_axis=None, note=""):
        y_shell = tensor_2d.to(torch.float64) * (float(nu_val) / tensor_2d.to(torch.float64).norm())
        att = run_hooked_attribution(model, y_shell, include_mlp_post=False, aux_axis=aux_axis)
        dec = decode_vec(model, y_shell.mean(dim=0), k=10)
        mlps_sum = float(sum(att["alpha_168"][i] for i, nm in enumerate(names_168) if nm.endswith(".MLP")))
        heads_sum = float(sum(att["alpha_168"][i] for i, nm in enumerate(names_168) if ".H" in nm))
        bias_sum = float(sum(att["alpha_168"][i] for i, nm in enumerate(names_168) if nm.endswith(".b_O")))
        entry = {
            "description": description,
            "note": note,
            "seq_len": att["seq_len"],
            "nu": att["nu"],
            "nu_per_row": float(att["nu"] / math.sqrt(att["seq_len"])),
            "top1_token": dec["top1_token"],
            "top1_prob": dec["top1_prob"],
            "lambda_norm": att["lambda_norm"],
            "cos_fv_vhat": att["cos_fv_vhat"],
            "one_minus_cos": att["one_minus_cos"],
            "radial_self_gain": att["radial_self_gain"],
            "mlps_radial_sum": mlps_sum,
            "heads_radial_sum": heads_sum,
            "biases_radial_sum": bias_sum,
            "closure_168_abs_err": att["closure_168_vs_target_abs_err"],
            "net_perp_over_nu": att["net_perp_over_nu"],
            "sum_perp_168_over_nu": att["sum_perp_168_over_nu"],
            "conc_168": att["conc_168"],
            "conc_24": att["conc_24"],
            "summary_168": summarize_top_components(names_168, att["alpha_168"], att["perp_168"], top_n=8),
            "summary_24": summarize_top_components(names_24, att["alpha_24"], att["perp_24"], top_n=6),
            "alpha_24": att["alpha_24"],
            "alpha_168": att["alpha_168"],
        }
        if "aux_proj_168_over_nu" in att:
            entry["flip_axis_proj_summary"] = summarize_top_components(
                names_168, att["aux_proj_168_over_nu"], None, top_n=8
            )
            entry["flip_axis_proj_sum"] = float(sum(att["aux_proj_168_over_nu"]))
        contrast_results[key] = entry
        print(
            f"[C1] {key:28s}: tok={dec['top1_token']!r:12s} nu={att['nu']:7.2f} "
            f"g_rad={att['radial_self_gain']:+7.4f} (MLP={mlps_sum:+6.3f}, Head={heads_sum:+6.3f}) "
            f"1-cos={att['one_minus_cos']:.2e} top1={entry['summary_168']['top_abs'][0]['component']}="
            f"{entry['summary_168']['top_abs'][0]['alpha']:+.3f}",
            flush=True,
        )

    # 1. All archived prolet variants
    add_contrast(
        "prolet_Semantic_primary",
        "Primary archived prolet fixed point (state_prolet.pt, Semantic, T=12)",
        v_hat_raw,
        nu_prolet,
    )
    add_contrast(
        "prolet_Lucier_second",
        "Second distinct archived prolet state (converged_tensors.pt, Lucier, T=15)",
        ct["Lucier"],
        iter0_norms_f32["Lucier"],
    )
    add_contrast(
        "prolet_Nonsense",
        "Archived prolet state from Nonsense prompt (T=11)",
        ct["Nonsense"],
        iter0_norms_f32["Nonsense"],
    )
    add_contrast(
        "prolet_Imperative",
        "Archived prolet state from Imperative prompt (T=11)",
        ct["Imperative"],
        iter0_norms_f32["Imperative"],
    )

    # 2. Divine period-2 cycle: refined float64 phases A*, B*, and symmetric midpoint M_sym
    nu_divine = float(sd["initial_norm"])
    A_ref, B_ref, div_cycle_res = refine_period2(model, sd["current_tensor"], nu_divine)
    assert div_cycle_res < 1e-12, f"Divine period-2 f64 refinement failed: {div_cycle_res}"
    d_sym_divine = (A_ref - B_ref) / 2.0
    M_sym_divine = (A_ref + B_ref) / 2.0
    M_sym_shell = M_sym_divine * (nu_divine / M_sym_divine.norm())

    # Also committed mixed-frame midpoint from 08_hinge_eigenvalue for completeness
    B_raw_once = forward_blocks(
        model, sd["current_tensor"].to(torch.float64) * (nu_divine / sd["current_tensor"].to(torch.float64).norm())
    )
    Bn_once = B_raw_once * (nu_divine / B_raw_once.norm())
    M_committed = (sd["current_tensor"].to(torch.float64) + Bn_once) / 2.0
    M_committed_shell = M_committed * (nu_divine / M_committed.norm())

    add_contrast(
        "Divine_pivot_Msym",
        "Divine symmetric on-shell midpoint M_sym (Syntactic, T=10)",
        M_sym_shell,
        nu_divine,
        aux_axis=d_sym_divine,
        note="Unfixed midpoint between phases A* and B*; aux_axis is unit d_sym = (A*-B*)/||A*-B*||.",
    )
    add_contrast(
        "Divine_pivot_Mcommitted",
        "Divine committed mixed-frame midpoint M_committed rescaled to shell (T=10)",
        M_committed_shell,
        nu_divine,
        aux_axis=d_sym_divine,
    )
    add_contrast(
        "Divine_phase_A",
        "Divine period-2 phase A* (float64 refined, cycle residual < 1e-13, T=10)",
        A_ref,
        nu_divine,
        aux_axis=d_sym_divine,
        note="Maps A* to B*; radial_self_gain projects onto A*, flip_axis projects onto +d_sym.",
    )
    add_contrast(
        "Divine_phase_B",
        "Divine period-2 phase B* (float64 refined, cycle residual < 1e-13, T=10)",
        B_ref,
        nu_divine,
        aux_axis=d_sym_divine,
        note="Maps B* to A*; radial_self_gain projects onto B*, flip_axis projects onto +d_sym.",
    )

    # 3. Other historical-scale basins + Run 17 matched-nu noise terminals
    stage_a = torch.load(STAGE_A_PATH, map_location="cpu", weights_only=False)["results"]["historical"]
    noise17 = torch.load(NOISE17_PATH, map_location="cpu", weights_only=False)["results"]

    def build_row_uniform_refined(mean_vec, seq_len, nu_target):
        base = mean_vec.to(torch.float64).unsqueeze(0).expand(int(seq_len), 768).clone()
        y_ref, res = refine_fixed_point(model, base, float(nu_target))
        cos_drift = fcos(base.mean(0), y_ref.mean(0))
        return y_ref, res, cos_drift

    # Language Anarch from stage_a historical (A03_neuro)
    r_anarch_lang = stage_a["A03_neuro"]
    T_a03 = int(model.to_tokens(prompt_library.PROMPT_LIBRARY["A03_neuro"]).shape[1])
    y_anarch_lang, res_an_l, cos_an_l = build_row_uniform_refined(
        r_anarch_lang["terminal_mean_vec"], T_a03, r_anarch_lang["target_norm"]
    )
    add_contrast(
        "lang_Anarch_A03",
        f"Language Anarch fixed point (nu_sweep historical A03_neuro, T={T_a03})",
        y_anarch_lang,
        r_anarch_lang["target_norm"],
        note=f"Float64 refined from archived terminal_mean_vec (cos={cos_an_l:.7f}, res={res_an_l:.2e}).",
    )

    # Also include the direct archived solidarity state before 600-pass float64 saddle relaxation
    ent_r008 = noise17["R008"]
    y_r008_arch = (
        ent_r008["result"]["terminal_mean_vec"]
        .to(torch.float64)
        .unsqueeze(0)
        .expand(ent_r008["seq_len"], 768)
        .clone()
    )
    add_contrast(
        "noise17_solidarity_R008_archived",
        "Matched-nu noise solidarity state at lock-in (Run 17 R008, unrefined)",
        y_r008_arch,
        ent_r008["target_frobenius"],
        note="Direct archived lock-in state decoding to solidarity prior to 600-pass relaxation to Anarch.",
    )

    # Matched-nu Run 17 converged noise states across basins
    noise17_picks = [
        ("noise17_prolet_R001", "R001", "Matched-nu noise prolet fixed point (Run 17 R001)"),
        ("noise17_solidarity_R008", "R008", "Matched-nu noise solidarity fixed point (Run 17 R008)"),
        ("noise17_Anarch_R003", "R003", "Matched-nu noise Anarch fixed point (Run 17 R003)"),
        ("noise17_till_R021", "R021", "Matched-nu noise till fixed point (Run 17 R021)"),
        ("noise17_Spells_R006", "R006", "Matched-nu noise Spells fixed point (Run 17 R006)"),
        ("noise17_bourgeois_R009", "R009", "Matched-nu noise bourgeois fixed point (Run 17 R009)"),
        ("noise17_agitation_R004", "R004", "Matched-nu noise agitation fixed point (Run 17 R004)"),
    ]
    for key, tid, desc in noise17_picks:
        ent = noise17[tid]
        res_d = ent["result"]
        y_n17, r_err, c_dr = build_row_uniform_refined(
            res_d["terminal_mean_vec"], ent["seq_len"], ent["target_frobenius"]
        )
        add_contrast(
            key,
            desc,
            y_n17,
            ent["target_frobenius"],
            note=f"Pair-matched Run 17 state refined in float64 (cos={c_dr:.7f}, res={r_err:.2e}).",
        )

    # 4. Old mis-scaled noise state (explicitly flagged per caveat 18 / #97)
    add_contrast(
        "old_misscaled_noise_caveat18",
        "Historical mis-calibrated noise state (state_noise.pt, nu=397.18, caveat 18)",
        sn["current_tensor"],
        float(sn["initial_norm"]),
        note=(
            "CONFOUNDED CONTROL (caveat 18 / issue #97): generated at Frobenius norm 397.18 "
            "(roughly 1/sqrt(T) of language scale, ~10.1x gain regime) and still slowly drifting; "
            "included for historical continuity beside the repaired Run 17 matched-nu controls."
        ),
    )

    # ------------------------------------------------------------------
    # CONTROL C2: 100 RANDOM ON-SHELL ROW-UNIFORM DIRECTIONS NULL
    # ------------------------------------------------------------------
    gen = torch.Generator().manual_seed(NULL_SEED)
    null_g_rad = []
    null_lam = []
    null_cos = []
    null_top1_168 = []
    null_top5_168 = []
    null_pr_l1_168 = []
    null_pr_l2_168 = []
    null_gini_168 = []
    null_top1_24 = []
    null_mlp_share = []

    r_all = torch.randn(N_RANDOM_SHELL, d_model, generator=gen, dtype=torch.float64)
    nu_row_p = nu_prolet / math.sqrt(T_prolet)
    r_all = r_all * (nu_row_p / r_all.norm(dim=-1, keepdim=True))

    # Verify on direction 0 that T=1 batched attribution matches full T=12 run_hooked_attribution to < 1e-13
    r0_full = r_all[0].unsqueeze(0).expand(T_prolet, d_model).clone()
    att_r0_full = run_hooked_attribution(model, r0_full, include_mlp_post=False)

    wanted_c2 = {"blocks.11.hook_resid_post"}
    for l in range(12):
        wanted_c2.add(f"blocks.{l}.hook_attn_out")
        wanted_c2.add(f"blocks.{l}.hook_mlp_out")
        wanted_c2.add(f"blocks.{l}.attn.hook_z")

    bos_id = int(model.tokenizer.bos_token_id)
    nu_row_sq = nu_row_p * nu_row_p
    for start_c2 in range(0, N_RANDOM_SHELL, 25):
        end_c2 = min(start_c2 + 25, N_RANDOM_SHELL)
        b_c2 = end_c2 - start_c2
        u_chunk = r_all[start_c2:end_c2]  # [B, 768]
        tok_chunk = torch.full((b_c2, 1), bos_id, dtype=torch.long)

        def inj_c2(resid, hook, t=u_chunk):
            resid[:, 0, :] = t
            return resid

        model.add_hook("blocks.0.hook_resid_pre", inj_c2)
        try:
            with torch.no_grad():
                _, cache_c2 = model.run_with_cache(
                    tok_chunk, names_filter=lambda n: n in wanted_c2
                )
        finally:
            model.reset_hooks()

        fv_c2 = cache_c2["blocks.11.hook_resid_post"][:, 0, :].detach()  # [B, 768]
        lam_b = (fv_c2.norm(dim=-1) / nu_row_p).detach().cpu().numpy()
        cos_b = ((fv_c2 * u_chunk).sum(dim=-1) / (fv_c2.norm(dim=-1) * nu_row_p)).detach().cpu().numpy()
        grad_b = ((fv_c2 * u_chunk).sum(dim=-1) / nu_row_sq - 1.0).detach().cpu().numpy()

        a24_b = np.zeros((b_c2, 24), dtype=np.float64)
        a168_b = np.zeros((b_c2, 168), dtype=np.float64)
        k168 = 0
        for l in range(12):
            ao = cache_c2[f"blocks.{l}.hook_attn_out"][:, 0, :].detach()
            mo = cache_c2[f"blocks.{l}.hook_mlp_out"][:, 0, :].detach()
            a24_b[:, 2 * l] = ((ao * u_chunk).sum(dim=-1) / nu_row_sq).detach().cpu().numpy()
            a24_b[:, 2 * l + 1] = ((mo * u_chunk).sum(dim=-1) / nu_row_sq).detach().cpu().numpy()
            z_b = cache_c2[f"blocks.{l}.attn.hook_z"][:, 0, :, :].detach()  # [B, 12, 64]
            with torch.no_grad():
                res_b = torch.einsum("bhd,hdm->bhm", z_b, model.W_O[l].detach())  # [B, 12, 768]
            a168_b[:, k168 : k168 + 12] = (
                (res_b * u_chunk.unsqueeze(1)).sum(dim=-1) / nu_row_sq
            ).detach().cpu().numpy()
            k168 += 12
            bo_l = model.blocks[l].attn.b_O.detach()
            a168_b[:, k168] = ((u_chunk @ bo_l) / nu_row_sq).detach().cpu().numpy()
            k168 += 1
            a168_b[:, k168] = a24_b[:, 2 * l + 1]
            k168 += 1

        if start_c2 == 0:
            diff_r0 = float(np.max(np.abs(a168_b[0] - np.asarray(att_r0_full["alpha_168"]))))
            assert diff_r0 < 1e-13, f"C2 batched T=1 vs T=12 mismatch: {diff_r0}"

        for bi in range(b_c2):
            assert abs(float(a168_b[bi].sum()) - float(grad_b[bi])) < 1e-12
            null_g_rad.append(float(grad_b[bi]))
            null_lam.append(float(lam_b[bi]))
            null_cos.append(float(cos_b[bi]))
            c168 = concentration_metrics(a168_b[bi])
            c24 = concentration_metrics(a24_b[bi])
            null_top1_168.append(c168["top1_share"])
            null_top5_168.append(c168["top5_share"])
            null_pr_l1_168.append(c168["pr_l1_l2"])
            null_pr_l2_168.append(c168["pr_l2_l4"])
            null_gini_168.append(c168["gini"])
            null_top1_24.append(c24["top1_share"])
            abs_all = float(np.sum(np.abs(a168_b[bi])))
            abs_mlp = float(
                sum(
                    abs(a168_b[bi, j])
                    for j, nm in enumerate(names_168)
                    if nm.endswith(".MLP")
                )
            )
            null_mlp_share.append(float(abs_mlp / abs_all) if abs_all > 0 else 0.0)

    def dist_summary(arr, prolet_val):
        a = np.asarray(arr, dtype=np.float64)
        return {
            "prolet_value": float(prolet_val),
            "null_mean": float(a.mean()),
            "null_std": float(a.std()),
            "null_min": float(a.min()),
            "null_median": float(np.median(a)),
            "null_max": float(a.max()),
            "prolet_percentile_in_null": empirical_percentile(a, prolet_val),
        }

    prolet_abs_all = sum(abs(v) for v in a168)
    prolet_abs_mlp = sum(
        abs(a168[j]) for j, nm in enumerate(names_168) if nm.endswith(".MLP")
    )
    c2_null_summary = {
        "n_directions": N_RANDOM_SHELL,
        "seed": NULL_SEED,
        "shell_nu": nu_prolet,
        "seq_len": T_prolet,
        "radial_self_gain": dist_summary(null_g_rad, attr_prolet_raw["radial_self_gain"]),
        "lambda_norm": dist_summary(null_lam, attr_prolet_raw["lambda_norm"]),
        "cos_fv_vhat": dist_summary(null_cos, attr_prolet_raw["cos_fv_vhat"]),
        "top1_abs_share_168": dist_summary(null_top1_168, attr_prolet_raw["conc_168"]["top1_share"]),
        "top5_abs_share_168": dist_summary(null_top5_168, attr_prolet_raw["conc_168"]["top5_share"]),
        "pr_l1_l2_168": dist_summary(null_pr_l1_168, attr_prolet_raw["conc_168"]["pr_l1_l2"]),
        "pr_l2_l4_168": dist_summary(null_pr_l2_168, attr_prolet_raw["conc_168"]["pr_l2_l4"]),
        "gini_168": dist_summary(null_gini_168, attr_prolet_raw["conc_168"]["gini"]),
        "top1_abs_share_24": dist_summary(null_top1_24, attr_prolet_raw["conc_24"]["top1_share"]),
        "mlp_l1_fraction_168": dist_summary(null_mlp_share, float(prolet_abs_mlp / prolet_abs_all)),
    }
    print(
        f"[C2] 100-random-direction null: radial_gain null={c2_null_summary['radial_self_gain']['null_mean']:.4f}"
        f"+/-{c2_null_summary['radial_self_gain']['null_std']:.4f} vs prolet={attr_prolet_raw['radial_self_gain']:.4f}; "
        f"top1_share_168 null={c2_null_summary['top1_abs_share_168']['null_mean']:.4f} vs prolet={attr_prolet_raw['conc_168']['top1_share']:.4f}; "
        f"gini_168 null={c2_null_summary['gini_168']['null_mean']:.4f} vs prolet={attr_prolet_raw['conc_168']['gini']:.4f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # ISSUE #98 ORDINARY-OUTPUT CONE BASELINE + CE3 / CE6 / CE7 PROBES
    # ------------------------------------------------------------------
    # Collect >= 2,500 genuine single-pass post-BOS residual outputs at blocks.11.hook_resid_post
    ordinary_vecs = []
    lib_items = list(prompt_library.PROMPT_LIBRARY.items())
    with torch.no_grad():
        for _, pr in lib_items:
            _, c_ord = model.run_with_cache(
                pr, names_filter=lambda n: n == "blocks.11.hook_resid_post"
            )
            r_ord = c_ord["blocks.11.hook_resid_post"][0]
            if r_ord.shape[0] > 1:
                ordinary_vecs.append(r_ord[1:].detach().clone())
        # Deterministic adjacent prompt pairs from the restored library to exceed 2,500 positions
        for idx_p in range(len(lib_items)):
            pr_pair = lib_items[idx_p][1] + ". " + lib_items[(idx_p + 1) % len(lib_items)][1]
            _, c_ord2 = model.run_with_cache(
                pr_pair, names_filter=lambda n: n == "blocks.11.hook_resid_post"
            )
            r_ord2 = c_ord2["blocks.11.hook_resid_post"][0]
            if r_ord2.shape[0] > 1:
                ordinary_vecs.append(r_ord2[1:].detach().clone())

    ord_mat = torch.cat(ordinary_vecs, dim=0)  # [N_ord, 768]
    n_ordinary = int(ord_mat.shape[0])
    assert n_ordinary >= 2000, f"Expected >= 2000 ordinary outputs, got {n_ordinary}"

    def batch_cone_and_chordness(mat_2d):
        with torch.no_grad():
            x = mat_2d.to(torch.float64)
            x_unit = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-30)
            cos_raw_we = (x_unit @ mean_we_unit).cpu().numpy()
            ln_x = model.ln_final(x)
            ln_unit = ln_x / ln_x.norm(dim=-1, keepdim=True).clamp_min(1e-30)
            cos_ln_we = (ln_unit @ mean_we_unit).cpu().numpy()
            logits = ln_x @ model.W_U + model.b_U
            top10 = torch.topk(logits, 10, dim=-1).indices  # [N, 10]
            top1_ids = top10[:, 0].cpu().tolist()
            chords = [chordness_from_ids(w_e_unit, row.tolist()) for row in top10]
            return {
                "cos_raw_mean_we": np.asarray(cos_raw_we, dtype=np.float64),
                "cos_ln_mean_we": np.asarray(cos_ln_we, dtype=np.float64),
                "chordness_top10": np.asarray(chords, dtype=np.float64),
                "top1_ids": top1_ids,
                "top10_ids": top10.cpu().numpy(),
            }

    ord_stats = batch_cone_and_chordness(ord_mat)

    gen_cone = torch.Generator().manual_seed(NULL_SEED + 1)
    iso_mat = torch.randn(N_RANDOM_ISO, d_model, generator=gen_cone, dtype=torch.float64)
    iso_stats = batch_cone_and_chordness(iso_mat)

    rand_tok_idx = torch.randint(0, w_e.shape[0], (N_RANDOM_SINGLE_EMB,), generator=gen_cone)
    single_scales = torch.rand(N_RANDOM_SINGLE_EMB, 1, generator=gen_cone, dtype=torch.float64) * 9.0 + 1.0
    single_emb_mat = w_e[rand_tok_idx] * single_scales
    single_emb_stats = batch_cone_and_chordness(single_emb_mat)

    prolet_dec_full = decode_vec(model, v_hat_raw.mean(0), k=20)
    prolet_chord10 = chordness_from_ids(w_e_unit, prolet_dec_full["top_ids"][:10])
    prolet_cos_raw_we = fcos(v_hat_raw.mean(0), mean_we)
    prolet_cos_ln_we = fcos(prolet_dec_full["ln_x"], mean_we)

    prolet_top20_set = set(prolet_dec_full["top_ids"][:20])
    iso_hits_prolet_top1 = sum(
        1 for tid in iso_stats["top1_ids"] if model.tokenizer.decode([tid]).strip() == "prolet"
    )
    iso_hits_prolet_top20 = sum(
        1 for tid in iso_stats["top1_ids"] if tid in prolet_top20_set
    )
    ord_hits_prolet_top1 = sum(
        1 for tid in ord_stats["top1_ids"] if model.tokenizer.decode([tid]).strip() == "prolet"
    )

    cone_baseline_summary = {
        "n_ordinary_outputs": n_ordinary,
        "n_isotropic_random": N_RANDOM_ISO,
        "n_random_single_token_embeddings": N_RANDOM_SINGLE_EMB,
        "ordinary_chordness_mean": float(ord_stats["chordness_top10"].mean()),
        "ordinary_chordness_std": float(ord_stats["chordness_top10"].std()),
        "ordinary_chordness_p05": float(np.percentile(ord_stats["chordness_top10"], 5)),
        "ordinary_chordness_median": float(np.median(ord_stats["chordness_top10"])),
        "ordinary_chordness_p95": float(np.percentile(ord_stats["chordness_top10"], 95)),
        "ordinary_cos_ln_mean_we_mean": float(ord_stats["cos_ln_mean_we"].mean()),
        "ordinary_cos_ln_mean_we_std": float(ord_stats["cos_ln_mean_we"].std()),
        "isotropic_chordness_mean": float(iso_stats["chordness_top10"].mean()),
        "isotropic_chordness_pct_in_ordinary": empirical_percentile(
            ord_stats["chordness_top10"], float(iso_stats["chordness_top10"].mean())
        ),
        "single_embedding_chordness_mean": float(single_emb_stats["chordness_top10"].mean()),
        "single_embedding_chordness_pct_in_ordinary": empirical_percentile(
            ord_stats["chordness_top10"], float(single_emb_stats["chordness_top10"].mean())
        ),
        "prolet_Semantic": {
            "chordness_top10": prolet_chord10,
            "pct_in_ordinary": empirical_percentile(ord_stats["chordness_top10"], prolet_chord10),
            "pct_in_single_emb": empirical_percentile(
                single_emb_stats["chordness_top10"], prolet_chord10
            ),
            "cos_raw_mean_we": prolet_cos_raw_we,
            "cos_ln_mean_we": prolet_cos_ln_we,
            "cos_ln_pct_in_ordinary": empirical_percentile(
                ord_stats["cos_ln_mean_we"], prolet_cos_ln_we
            ),
        },
        "prolet_Lucier": {
            "chordness_top10": p3_table["Lucier"]["chordness_top10"],
            "pct_in_ordinary": empirical_percentile(
                ord_stats["chordness_top10"], p3_table["Lucier"]["chordness_top10"]
            ),
        },
        "ce3_isotropic_prolet_top1_hits": int(iso_hits_prolet_top1),
        "ce3_isotropic_prolet_top20_hits": int(iso_hits_prolet_top20),
        "ce3_ordinary_prolet_top1_hits": int(ord_hits_prolet_top1),
    }
    print(
        f"[#98 Cone Control] N_ord={n_ordinary}: ord chordness mean={cone_baseline_summary['ordinary_chordness_mean']:.4f} "
        f"(p05={cone_baseline_summary['ordinary_chordness_p05']:.4f}, med={cone_baseline_summary['ordinary_chordness_median']:.4f}, "
        f"p95={cone_baseline_summary['ordinary_chordness_p95']:.4f}); "
        f"single-emb mean={cone_baseline_summary['single_embedding_chordness_mean']:.4f}; "
        f"iso mean={cone_baseline_summary['isotropic_chordness_mean']:.4f} "
        f"(ord pct={cone_baseline_summary['isotropic_chordness_pct_in_ordinary']:.1f}%); "
        f"prolet={prolet_chord10:.4f} (ord pct={cone_baseline_summary['prolet_Semantic']['pct_in_ordinary']:.1f}%)",
        flush=True,
    )

    # CE6: Massive activation coordinates check
    with open(SINK_JSON, encoding="utf-8") as fh:
        sink_coords = json.load(fh)["gpt2"]["magnitude"]["top10_coord_idx"]
    u_prolet = v_hat_raw.mean(dim=0)
    u_sink_only = torch.zeros_like(u_prolet)
    u_sink_only[sink_coords] = u_prolet[sink_coords]
    u_masked_758 = u_prolet.clone()
    u_masked_758[sink_coords] = 0.0
    sink_energy_frac = float((u_sink_only.norm() ** 2 / (u_prolet.norm() ** 2)).item())
    dec_sink_only = decode_vec(model, u_sink_only, k=10)
    dec_masked_758 = decode_vec(model, u_masked_758, k=10)
    ce6_massive_activations = {
        "sink_top10_coords": sink_coords,
        "prolet_energy_frac_in_top10_sink_coords": sink_energy_frac,
        "ordinary_energy_frac_in_top10_sink_coords_ref": 0.9084,
        "decode_sink_10_coords_only": {
            "top1_token": dec_sink_only["top1_token"],
            "top1_prob": dec_sink_only["top1_prob"],
            "top10_tokens": dec_sink_only["top_tokens"],
            "entropy_nats": dec_sink_only["entropy_nats"],
        },
        "decode_complement_758_coords_only": {
            "top1_token": dec_masked_758["top1_token"],
            "top1_prob": dec_masked_758["top1_prob"],
            "top10_tokens": dec_masked_758["top_tokens"],
            "entropy_nats": dec_masked_758["entropy_nats"],
            "top10_overlap_with_full_prolet": int(
                len(set(dec_masked_758["top_ids"]) & set(prolet_dec_full["top_ids"][:10]))
            ),
        },
    }
    print(
        f"[CE6] prolet energy in 10 sink coords={sink_energy_frac:.4f} (ordinary=0.9084); "
        f"10-sink-only top1={dec_sink_only['top1_token']!r} (p={dec_sink_only['top1_prob']:.4f}); "
        f"758-complement top1={dec_masked_758['top1_token']!r} (p={dec_masked_758['top1_prob']:.4f}, "
        f"top10 overlap={ce6_massive_activations['decode_complement_758_coords_only']['top10_overlap_with_full_prolet']}/10)",
        flush=True,
    )

    # CE7: Socialist vocabulary vs held-out non-political proclamation / manifesto register vocabulary
    logits_prolet = prolet_dec_full["logits"]
    sorted_vocab_ids = torch.argsort(logits_prolet, descending=True)
    rank_of_id = torch.empty_like(sorted_vocab_ids)
    rank_of_id[sorted_vocab_ids] = torch.arange(1, logits_prolet.numel() + 1)

    def probe_word_ranks(word_list):
        out_rows = []
        for w in word_list:
            ids = model.tokenizer.encode(w, add_special_tokens=False)
            if len(ids) == 1:
                tid = int(ids[0])
                out_rows.append(
                    {
                        "token": w,
                        "token_id": tid,
                        "rank": int(rank_of_id[tid].item()),
                        "logit": float(logits_prolet[tid].item()),
                    }
                )
        return out_rows

    socialist_probe = [
        " prolet", " bourgeois", " Anarch", " comrade", " Marx",
        " proletarian", " Lenin", " Bolshevik", " capitalist", " socialism",
    ]
    manifesto_nonpol_probe = [
        " whereas", " hereby", " henceforth", " manifesto", " proclamation",
        " declaration", " charter", " solemn", " behold", " covenant",
        " principles", " unity", " freedom", " movement", " congress",
    ]
    soc_ranks = probe_word_ranks(socialist_probe)
    man_ranks = probe_word_ranks(manifesto_nonpol_probe)
    ce7_register_probe = {
        "socialist_tokens": soc_ranks,
        "manifesto_and_register_tokens": man_ranks,
        "median_rank_socialist": float(np.median([r["rank"] for r in soc_ranks])),
        "median_rank_nonpol_formal_proclamation": float(
            np.median([r["rank"] for r in man_ranks[:10]])
        ),
        "median_rank_observed_register_words": float(
            np.median([r["rank"] for r in man_ranks[10:]])
        ),
    }

    # ------------------------------------------------------------------
    # NEURON-LEVEL DRILL-DOWN (ALL 36,864 NEURONS + 12 MLP BIASES)
    # ------------------------------------------------------------------
    mlp_posts = attr_prolet_raw["_mlp_posts"]
    all_neuron_alphas = np.zeros((12, 3072), dtype=np.float64)
    all_neuron_acts = np.zeros((12, 3072), dtype=np.float64)
    mlp_bias_alphas = np.zeros(12, dtype=np.float64)
    mlp_layer_closure_errs = []

    nu_sq = nu_prolet * nu_prolet
    for l in range(12):
        post_l = mlp_posts[l]  # [T=12, 3072]
        # Each neuron j writes post_l[:, j:j+1] @ W_out[l, j:j+1, :]
        # Projection onto v_hat_raw / nu^2:
        w_out_l = model.blocks[l].mlp.W_out.detach().to(torch.float64)  # [3072, 768]
        b_out_l = model.blocks[l].mlp.b_out.detach().to(torch.float64)  # [768]
        # Sum over positions t of post_l[t, j] * (w_out_l[j] @ v_hat_raw[t]) / nu^2
        dot_wv = w_out_l @ v_hat_raw.T  # [3072, T]
        n_alphas = ((post_l.T * dot_wv).sum(dim=1) / nu_sq).cpu().numpy()
        b_alpha = float(((b_out_l.unsqueeze(0).expand_as(v_hat_raw).flatten() @ v_hat_raw.flatten()) / nu_sq).item())
        mlp_block_alpha = attr_prolet_raw["alpha_24"][2 * l + 1]
        err_l = abs(float(n_alphas.sum()) + b_alpha - mlp_block_alpha)
        assert err_l < 1e-12, f"Layer {l} neuron closure failed: {err_l:.3e}"
        mlp_layer_closure_errs.append(err_l)
        all_neuron_alphas[l, :] = n_alphas
        all_neuron_acts[l, :] = post_l.mean(dim=0).cpu().numpy()
        mlp_bias_alphas[l] = b_alpha

    flat_neuron_alphas = all_neuron_alphas.flatten()
    neuron_conc_global = concentration_metrics(flat_neuron_alphas)
    neuron_conc_L11 = concentration_metrics(all_neuron_alphas[11])
    neuron_conc_L0 = concentration_metrics(all_neuron_alphas[0])
    neuron_conc_L10 = concentration_metrics(all_neuron_alphas[10])

    def inspect_neuron(layer, j):
        w_out_j = model.blocks[layer].mlp.W_out[j].detach().to(torch.float64)
        w_in_j = model.blocks[layer].mlp.W_in[:, j].detach().to(torch.float64)
        act_j = float(all_neuron_acts[layer, j])
        alpha_j = float(all_neuron_alphas[layer, j])
        # Effective signed write vector of neuron j is act_j * w_out_j
        signed_write = (1.0 if act_j >= 0 else -1.0) * w_out_j
        dec_write = decode_vec(model, signed_write, k=10)
        dec_raw_wout = decode_vec(model, w_out_j, k=10)
        chord_w = chordness_from_ids(w_e_unit, dec_write["top_ids"])
        cos_ln_we_w = fcos(dec_write["ln_x"], mean_we)
        cos_raw_we_w = fcos(signed_write, mean_we)
        # Input side against W_E (sound for L0, rough proxy at deep layers per #94 caveat)
        in_scores = w_e @ w_in_j
        top_in_ids = [int(i) for i in torch.topk(in_scores, 8).indices]
        top_in_toks = [model.tokenizer.decode([i]) for i in top_in_ids]
        prolet_overlap = len(set(dec_write["top_ids"]) & prolet_top20_set)
        return {
            "neuron": f"L{layer}.N{j}",
            "layer": int(layer),
            "index": int(j),
            "alpha": alpha_j,
            "share_of_total_radial_gain": float(alpha_j / attr_prolet_raw["radial_self_gain"]),
            "post_gelu_activation": act_j,
            "w_out_norm": float(w_out_j.norm().item()),
            "cos_w_out_vhat": fcos(w_out_j, u_prolet),
            "cos_w_out_w_in": fcos(w_out_j, w_in_j),
            "signed_write_top10_tokens": dec_write["top_tokens"],
            "raw_plus_wout_top5_tokens": dec_raw_wout["top_tokens"][:5],
            "signed_write_chordness_top10": chord_w,
            "chordness_pct_in_ordinary": empirical_percentile(ord_stats["chordness_top10"], chord_w),
            "chordness_pct_in_single_emb": empirical_percentile(
                single_emb_stats["chordness_top10"], chord_w
            ),
            "cos_raw_mean_we": cos_raw_we_w,
            "cos_ln_mean_we": cos_ln_we_w,
            "cos_ln_pct_in_ordinary": empirical_percentile(ord_stats["cos_ln_mean_we"], cos_ln_we_w),
            "top10_overlap_with_prolet_top20": int(prolet_overlap),
            "w_in_dot_WE_top8_tokens": top_in_toks,
            "w_in_depth_caveat": (
                "Direct embedding read (layer 0)."
                if layer == 0
                else f"Deep layer {layer}: W_in reads accumulated residual stream, so W_in dot W_E is a rough proxy only."
            ),
        }

    flat_order_desc = np.argsort(-flat_neuron_alphas)
    flat_order_asc = np.argsort(flat_neuron_alphas)
    top_supporting_neurons = [
        inspect_neuron(int(idx // 3072), int(idx % 3072)) for idx in flat_order_desc[:20]
    ]
    top_opposing_neurons = [
        inspect_neuron(int(idx // 3072), int(idx % 3072)) for idx in flat_order_asc[:10]
    ]
    # Also top-5 inside L0.MLP specifically (where W_in dot W_E is directly sound)
    l0_order_desc = np.argsort(-all_neuron_alphas[0])
    top_l0_neurons = [inspect_neuron(0, int(j)) for j in l0_order_desc[:8]]

    neuron_drilldown = {
        "total_neurons": 36864,
        "max_layer_closure_abs_err": float(max(mlp_layer_closure_errs)),
        "mlp_bias_alphas_by_layer": [float(x) for x in mlp_bias_alphas],
        "mlp_bias_alpha_sum": float(mlp_bias_alphas.sum()),
        "mlp_neuron_alpha_sum": float(flat_neuron_alphas.sum()),
        "positive_neurons_count": int((flat_neuron_alphas > 0).sum()),
        "negative_neurons_count": int((flat_neuron_alphas < 0).sum()),
        "positive_neurons_alpha_sum": float(flat_neuron_alphas[flat_neuron_alphas > 0].sum()),
        "negative_neurons_alpha_sum": float(flat_neuron_alphas[flat_neuron_alphas < 0].sum()),
        "concentration_all_36864": neuron_conc_global,
        "concentration_L11_3072": neuron_conc_L11,
        "concentration_L0_3072": neuron_conc_L0,
        "concentration_L10_3072": neuron_conc_L10,
        "top20_supporting_neurons": top_supporting_neurons,
        "top10_opposing_neurons": top_opposing_neurons,
        "top8_L0_supporting_neurons": top_l0_neurons,
    }
    print(
        f"[Neurons] Max layer closure err={max(mlp_layer_closure_errs):.3e}; "
        f"all-36864 top1_share={neuron_conc_global['top1_share']:.4f}, "
        f"top10_share={neuron_conc_global['top10_share']:.4f}, "
        f"PR(L1/L2)={neuron_conc_global['pr_l1_l2']:.1f}, Gini={neuron_conc_global['gini']:.4f}; "
        f"top neuron={top_supporting_neurons[0]['neuron']} alpha={top_supporting_neurons[0]['alpha']:+.5f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # X3: WEIGHTS-ONLY L11.H8 W_OV / W_O VS UNEMBEDDING FREQUENCY POLE (#96)
    # ------------------------------------------------------------------
    # First reproduce F13's exact pole axis from 07_glitch_alignment.py as a sanity gate!
    dist_to_mu = (w_e - mean_we).norm(dim=1)
    row_norms_we = w_e.norm(dim=1)
    k01 = round(w_e.shape[0] * 0.001)  # 50 tokens
    geom_01_ids = torch.argsort(dist_to_mu)[:k01]
    lownorm_01_ids = torch.argsort(row_norms_we)[:k01]  # high-frequency function-word pole

    u_glitch_core = w_e[geom_01_ids].mean(dim=0) - mean_we
    u_glitch_core = u_glitch_core / u_glitch_core.norm()
    # High-frequency pole is -u_glitch_core in F13's axis, plus direct function-word centroid
    u_freq_axis_f13 = -u_glitch_core
    u_func_words = w_e[lownorm_01_ids].mean(dim=0) - mean_we
    u_func_words = u_func_words / u_func_words.norm()
    # Unembedding mean / dominant singular pole
    w_u = model.W_U.detach().to(torch.float64)  # [768, 50257]
    # Note: TransformerLens centers W_U so W_U.mean(dim=-1) ~ 0; raw uncentered unembedding mean
    # equals mean_we (since GPT-2 ties W_U = W_E^T before centering). Measure both mean_we_unit
    # and top left singular vector of W_U!
    u_wu_svd, s_wu_svd, _ = torch.linalg.svd(w_u, full_matrices=False)
    u_wu_top1 = u_wu_svd[:, 0]
    if float((u_wu_top1 @ u_func_words).item()) < 0:
        u_wu_top1 = -u_wu_top1

    # Sanity gate against F13: cos(d_committed_divine, u_glitch_core) == -0.596
    d_comm_div = (sd["current_tensor"][-1].to(torch.float64) - Bn_once[-1]) / 2.0
    cos_f13_gate = fcos(d_comm_div, u_glitch_core)
    cos_f13_dsym = fcos(d_sym_divine[-1], u_glitch_core)
    assert abs(cos_f13_gate - (-0.596)) < 0.005, f"X3 F13 pole gate failed: {cos_f13_gate}"

    # Evaluate all 144 heads' W_OV = W_V @ W_O (input d_model to output d_model)
    head_x3_rows = []
    with torch.no_grad():
        for l in range(12):
            for h in range(12):
                w_ov = model.W_V[l, h].to(torch.float64) @ model.W_O[l, h].to(torch.float64)  # [768, 768]
                # Left/right singular vectors of W_OV: x @ W_OV = sum_i sigma_i (x @ u_i) v_i^T
                # So v_0 (first row of Vh) is the dominant output write direction of W_OV!
                u_ov, s_ov, vh_ov = torch.linalg.svd(w_ov, full_matrices=False)
                v_write_top1 = vh_ov[0]  # [768], unit output direction of largest singular value
                u_read_top1 = u_ov[:, 0]  # [768], unit input read direction
                # Sign convention: orient u_read_top1 along +u_freq_axis_f13 so v_write_top1 is the
                # direction written when reading the high-frequency pole!
                if float((u_read_top1 @ u_freq_axis_f13).item()) < 0:
                    u_read_top1 = -u_read_top1
                    v_write_top1 = -v_write_top1

                # Direct OV action on the high-frequency pole u_freq_axis_f13:
                y_freq = u_freq_axis_f13 @ w_ov
                gain_freq = float(y_freq.norm().item())
                cos_ov_freq_self = float((y_freq @ u_freq_axis_f13).item() / max(gain_freq, 1e-30))
                signed_proj_freq = float((y_freq @ u_freq_axis_f13).item())

                # Direct OV action on function-word pole u_func_words:
                y_func = u_func_words @ w_ov
                signed_proj_func = float((y_func @ u_func_words).item())

                # Alignment of top singular write axis v_write_top1 with poles (unsigned & signed)
                cos_write_freq = float((v_write_top1 @ u_freq_axis_f13).item())
                cos_write_func = float((v_write_top1 @ u_func_words).item())
                cos_write_mean_we = float((v_write_top1 @ mean_we_unit).item())
                cos_write_wu_top1 = float((v_write_top1 @ u_wu_top1).item())
                cos_write_prolet = float((v_write_top1 @ (u_prolet / u_prolet.norm())).item())

                # Subspace capture of u_freq_axis_f13 in W_O's 64-D row space
                q_wo, _ = torch.linalg.qr(model.W_O[l, h].to(torch.float64).T)  # [768, 64]
                wo_subspace_cos_freq = float((q_wo.T @ u_freq_axis_f13).norm().item())

                head_x3_rows.append(
                    {
                        "head": f"L{l}.H{h}",
                        "layer": l,
                        "head_idx": h,
                        "sigma1_wov": float(s_ov[0].item()),
                        "sigma1_over_sigma2": float((s_ov[0] / s_ov[1]).item()),
                        "signed_ov_proj_freq_pole": signed_proj_freq,
                        "ov_cos_freq_pole": cos_ov_freq_self,
                        "ov_gain_freq_pole": gain_freq,
                        "signed_ov_proj_func_pole": signed_proj_func,
                        "top_write_cos_freq_pole_oriented": cos_write_freq,
                        "top_write_abs_cos_freq_pole": abs(cos_write_freq),
                        "top_write_cos_func_pole_oriented": cos_write_func,
                        "top_write_abs_cos_mean_we": abs(cos_write_mean_we),
                        "top_write_abs_cos_wu_svd1": abs(cos_write_wu_top1),
                        "top_write_abs_cos_prolet": abs(cos_write_prolet),
                        "wo_64d_subspace_norm_on_freq_pole": wo_subspace_cos_freq,
                    }
                )

    # Rank L11.H8 and L11.H0 across all 144 heads
    by_signed_anti_freq = sorted(head_x3_rows, key=lambda r: r["signed_ov_proj_freq_pole"])
    by_ov_cos_anti_freq = sorted(head_x3_rows, key=lambda r: r["ov_cos_freq_pole"])
    by_abs_write_freq = sorted(head_x3_rows, key=lambda r: -r["top_write_abs_cos_freq_pole"])

    def rank_and_p(sorted_list, target_name):
        for idx_r, r in enumerate(sorted_list):
            if r["head"] == target_name:
                rk = idx_r + 1
                return {"rank": rk, "of": len(sorted_list), "empirical_p_one_sided": rk / len(sorted_list)}
        return None

    l11h8_row = next(r for r in head_x3_rows if r["head"] == "L11.H8")
    l11h0_row = next(r for r in head_x3_rows if r["head"] == "L11.H0")
    x3_summary = {
        "f13_sanity_gate_cos_dcommitted_glitch": cos_f13_gate,
        "f13_sanity_gate_cos_dsym_glitch": cos_f13_dsym,
        "cos_freq_f13_vs_func_words": fcos(u_freq_axis_f13, u_func_words),
        "L11_H8": {
            "metrics": l11h8_row,
            "rank_most_negative_signed_ov_freq_pole": rank_and_p(by_signed_anti_freq, "L11.H8"),
            "rank_most_negative_ov_cos_freq_pole": rank_and_p(by_ov_cos_anti_freq, "L11.H8"),
            "rank_largest_abs_top_singular_write_freq_pole": rank_and_p(by_abs_write_freq, "L11.H8"),
        },
        "L11_H0": {
            "metrics": l11h0_row,
            "rank_most_negative_signed_ov_freq_pole": rank_and_p(by_signed_anti_freq, "L11.H0"),
            "rank_largest_abs_top_singular_write_freq_pole": rank_and_p(by_abs_write_freq, "L11.H0"),
        },
        "top5_most_anti_aligned_signed_ov_freq_pole": by_signed_anti_freq[:5],
        "top5_largest_abs_write_freq_pole": by_abs_write_freq[:5],
        "mean_ov_cos_freq_pole_144": float(np.mean([r["ov_cos_freq_pole"] for r in head_x3_rows])),
        "std_ov_cos_freq_pole_144": float(np.std([r["ov_cos_freq_pole"] for r in head_x3_rows])),
    }
    print(
        f"[X3] F13 gate={cos_f13_gate:+.4f}; L11.H8 signed_ov_freq={l11h8_row['signed_ov_proj_freq_pole']:+.4f} "
        f"(rank {x3_summary['L11_H8']['rank_most_negative_signed_ov_freq_pole']['rank']}/144, "
        f"ov_cos={l11h8_row['ov_cos_freq_pole']:+.4f}, |v_write.freq|={l11h8_row['top_write_abs_cos_freq_pole']:.4f} "
        f"rank {x3_summary['L11_H8']['rank_largest_abs_top_singular_write_freq_pole']['rank']}/144)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # CAUSAL SINGLE-COMPONENT LOOP ABLATION AT PROLET
    # ------------------------------------------------------------------
    # Top-5 alpha_c supporters at prolet: L11.MLP, L0.MLP, L11.H0, L11.H8, L11.H11
    # Plus joint top-3 heads (L11.H0 + L11.H8 + L11.H11) and L11 smallest-alpha control head (L11.H4)
    l11_heads_sorted_abs = sorted(
        [(h, abs(a168[names_168.index(f"L11.H{h}")])) for h in range(12)],
        key=lambda x: x[1],
    )
    ctrl_h = l11_heads_sorted_abs[0][0]

    ablation_specs = [
        ("unablated", "Unablated baseline from prolet", []),
        ("ablate_L11_MLP", "Zero L11.MLP (#1 supporter, alpha=+1.160)", [("mlp", 11, None)]),
        ("ablate_L0_MLP", "Zero L0.MLP (#2 supporter, alpha=+0.263)", [("mlp", 0, None)]),
        ("ablate_L11_H0", "Zero L11.H0 (#3 supporter / #1 head, alpha=+0.213)", [("head", 11, 0)]),
        ("ablate_L11_H8", "Zero L11.H8 (#4 supporter / #2 head, alpha=+0.191)", [("head", 11, 8)]),
        ("ablate_L11_H11", "Zero L11.H11 (#5 supporter / #3 head, alpha=+0.100)", [("head", 11, 11)]),
        (
            "ablate_top3_heads_joint",
            "Zero L11.H0 + L11.H8 + L11.H11 jointly (sum alpha=+0.504)",
            [("head", 11, 0), ("head", 11, 8), ("head", 11, 11)],
        ),
        (
            f"ablate_L11_H{ctrl_h}_control",
            f"Zero L11.H{ctrl_h} (smallest-|alpha| L11 head control)",
            [("head", 11, ctrl_h)],
        ),
    ]

    def run_ablation_trajectory(zero_list, total_passes=200, verify_full_T=False):
        nu_r = nu_prolet / math.sqrt(T_prolet)
        u_base = v_hat_raw.mean(dim=0)
        u_base = u_base * (nu_r / u_base.norm())
        cur = u_base.unsqueeze(0)
        toks_scaf_1 = scaffold_tokens(model, 1)

        def attach_zero_hooks():
            for kind, l_idx, h_idx in zero_list:
                if kind == "mlp":
                    def zm(mlp_out, hook):
                        return torch.zeros_like(mlp_out)
                    model.add_hook(f"blocks.{l_idx}.hook_mlp_out", zm)
                elif kind == "head":
                    def zh(z_out, hook, hi=h_idx):
                        z_mod = z_out.clone()
                        z_mod[:, :, hi, :] = 0.0
                        return z_mod
                    model.add_hook(f"blocks.{l_idx}.attn.hook_z", zh)

        snap_50 = None
        prev_shell = cur.clone()
        lag1_at_50 = 1.0
        lag1_at_200 = 1.0
        lag2_prev = cur.clone()
        lag2_at_200 = 1.0
        shell_at_10 = None

        for step_i in range(1, total_passes + 1):
            inj_t = cur * (nu_r / cur.norm())

            def inj_h(resid, hook, t=inj_t):
                resid[0, :, :] = t
                return resid

            model.add_hook("blocks.0.hook_resid_pre", inj_h)
            attach_zero_hooks()
            try:
                with torch.no_grad():
                    _, c_ab = model.run_with_cache(
                        toks_scaf_1, names_filter=lambda n: n == "blocks.11.hook_resid_post"
                    )
            finally:
                model.reset_hooks()

            raw_out = c_ab["blocks.11.hook_resid_post"][0]
            next_shell = raw_out * (nu_r / raw_out.norm())
            if step_i == 10:
                shell_at_10 = next_shell.clone()
            if step_i == 50:
                lag1_at_50 = fcos(next_shell, prev_shell)
                dec50 = decode_vec(model, next_shell[0], k=10)
                snap_50 = {
                    "pass": 50,
                    "cos_to_prolet": fcos(next_shell[0], u_base),
                    "lag1_cos": lag1_at_50,
                    "exit_lambda": float((raw_out.norm() / nu_r).item()),
                    "top1_token": dec50["top1_token"],
                    "top1_prob": dec50["top1_prob"],
                    "top5_tokens": dec50["top_tokens"][:5],
                    "entropy_nats": dec50["entropy_nats"],
                }
            if step_i == total_passes:
                lag1_at_200 = fcos(next_shell, prev_shell)
                lag2_at_200 = fcos(next_shell, lag2_prev)
            lag2_prev = prev_shell
            prev_shell = next_shell
            cur = raw_out

        if verify_full_T:
            cur12 = u_base.unsqueeze(0).expand(T_prolet, 768).clone()
            toks12 = scaffold_tokens(model, T_prolet)
            for _ in range(10):
                inj12 = cur12 * (nu_prolet / cur12.norm())
                def ih12(resid, hook, t=inj12):
                    resid[0, :, :] = t
                    return resid
                model.add_hook("blocks.0.hook_resid_pre", ih12)
                attach_zero_hooks()
                try:
                    with torch.no_grad():
                        _, c12 = model.run_with_cache(
                            toks12, names_filter=lambda n: n == "blocks.11.hook_resid_post"
                        )
                finally:
                    model.reset_hooks()
                cur12 = c12["blocks.11.hook_resid_post"][0]
            sh12 = cur12 * (nu_prolet / cur12.norm())
            assert (1.0 - fcos(sh12.mean(0), shell_at_10[0])) < 1e-11, "T=12 vs T=1 ablation mismatch"

        final_shell = cur * (nu_r / cur.norm())
        dec200 = decode_vec(model, final_shell[0], k=10)
        return {
            "at_pass_50": snap_50,
            "at_pass_200": {
                "pass": total_passes,
                "cos_to_prolet": fcos(final_shell[0], u_base),
                "lag1_cos": lag1_at_200,
                "lag2_cos": lag2_at_200,
                "exit_lambda": float((cur.norm() / nu_r).item()),
                "top1_token": dec200["top1_token"],
                "top1_prob": dec200["top1_prob"],
                "top5_tokens": dec200["top_tokens"][:5],
                "entropy_nats": dec200["entropy_nats"],
            },
        }

    ablation_results = {}
    for ab_key, ab_desc, z_list in ablation_specs:
        ab_out = run_ablation_trajectory(
            z_list, total_passes=200, verify_full_T=(ab_key == "ablate_L11_MLP")
        )
        ab_out["description"] = ab_desc
        ablation_results[ab_key] = ab_out
        s50 = ab_out["at_pass_50"]
        s200 = ab_out["at_pass_200"]
        print(
            f"[Ablation] {ab_key:25s}: p50 tok={s50['top1_token']!r:10s} (p={s50['top1_prob']:.3f}, "
            f"cos_prolet={s50['cos_to_prolet']:+.4f}, lag1={s50['lag1_cos']:.5f}) | "
            f"p200 tok={s200['top1_token']!r:10s} (p={s200['top1_prob']:.3f}, "
            f"cos_prolet={s200['cos_to_prolet']:+.4f}, lag1={s200['lag1_cos']:.5f})",
            flush=True,
        )

    # Assemble JSON-serializable summary + .pt tensor archive
    part_a_json = {
        "meta": {
            "experiment": "01_prolet_attribution",
            "issue": "#94 Part A + ALIGNMENT_REVIEW.md section 3.2",
            "dtype": "torch.float64",
            "model": "gpt2-small (124M)",
            "torch_version": str(torch.__version__),
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "c3_preregistration": CE_PREREGISTRATION,
        "preconditions": {
            "P1": {
                "source_file": "experiments/gpt2_small/output_divine_motion/state_prolet.pt",
                "label": sp["label"],
                "prompt": sp["prompt"],
                "seq_len": T_prolet,
                "d_model": d_model,
                "raw_post_forward_norm": norm_v_star_raw,
                "shell_nu": nu_prolet,
                "f32_recomputed_iter0_nu": iter0_norms_f32["Semantic"],
                "rescale_factor_c": c_rescale,
                "sigma2_over_sigma1": sig_ratio_raw,
                "row_spread": row_spread(v_hat_raw),
                "symmetrised_rel_diff": sym_rel_diff,
                "max_alpha168_diff_raw_vs_sym": max_alpha_diff_sym,
                "max_alpha168_diff_raw_vs_f64_refined": max_alpha_diff_ref,
                "f64_refined_fixed_point_rel_residual": refined_rel_res,
            },
            "P2": {
                "engine_vs_blocks_f32_err": engine_equiv_err_f32,
                "hook_vs_blocks_f64_err": hook_vs_blocks_f64,
                "lambda_check": attr_prolet_raw["lambda_norm"],
                "reference_lambda_m5": 3.755905,
                "cos_fv_vhat": attr_prolet_raw["cos_fv_vhat"],
                "one_minus_cos": attr_prolet_raw["one_minus_cos"],
                "f64_refined_one_minus_cos": attr_prolet_ref["one_minus_cos"],
                "radial_self_gain_target": attr_prolet_raw["radial_self_gain"],
            },
            "P3": {
                "archived_8_states": p3_table,
                "duplicate_cos_Semantic_vs_Control": cos_sem_dup,
                "duplicate_one_minus_cos_Semantic_vs_Control": float(1.0 - cos_sem_dup),
                "duplicate_cos_Syntactic_vs_Divine": cos_syn_dup,
                "duplicate_one_minus_cos_Syntactic_vs_Divine": float(1.0 - cos_syn_dup),
                "distinct_archived_runs_of_8": 6,
                "distinct_prolet_runs": 4,
                "distinct_prolet_top10_readout_clusters": len(distinct_top10_unordered),
                "distinct_prolet_top10_ordered_tuples": len(distinct_top10_ordered),
                "prolet_4_pairwise": prolet_pairwise,
            },
        },
        "part_a_prolet_primary": {
            "closure_24_abs_err": attr_prolet_raw["closure_24_abs_err"],
            "closure_168_vs_24_abs_err": attr_prolet_raw["closure_168_vs_24_abs_err"],
            "closure_168_vs_target_abs_err": attr_prolet_raw["closure_168_vs_target_abs_err"],
            "z_wo_identity_max_err": attr_prolet_raw["z_wo_identity_max_err"],
            "radial_self_gain": attr_prolet_raw["radial_self_gain"],
            "sum_12_mlps": sum_12_mlps,
            "sum_144_heads": sum_144_heads,
            "sum_12_attn_b_O": sum_12_bias,
            "share_12_mlps_of_net_gain": float(sum_12_mlps / attr_prolet_raw["radial_self_gain"]),
            "share_144_heads_of_net_gain": float(sum_144_heads / attr_prolet_raw["radial_self_gain"]),
            "share_12_bO_of_net_gain": float(sum_12_bias / attr_prolet_raw["radial_self_gain"]),
            "layer11_total_alpha": float(
                attr_prolet_raw["alpha_24"][22] + attr_prolet_raw["alpha_24"][23]
            ),
            "layer11_share_of_net_gain": float(
                (attr_prolet_raw["alpha_24"][22] + attr_prolet_raw["alpha_24"][23])
                / attr_prolet_raw["radial_self_gain"]
            ),
            "naive_failure_modes_verified": {
                "sum_156_omitting_attn_bO": sum_156_no_bias,
                "omitted_bO_closure_error": float(
                    sum_156_no_bias - attr_prolet_raw["radial_self_gain"]
                ),
                "sum_24_isolated_blocks_on_vhat": sum_isolated_24,
                "isolated_blocks_closure_error": float(
                    sum_isolated_24 - attr_prolet_raw["radial_self_gain"]
                ),
            },
            "perpendicular_cancellation": {
                "net_perp_over_nu": attr_prolet_raw["net_perp_over_nu"],
                "sum_perp_24_over_nu": attr_prolet_raw["sum_perp_24_over_nu"],
                "sum_perp_168_over_nu": attr_prolet_raw["sum_perp_168_over_nu"],
                "perp_cancellation_ratio_168": attr_prolet_raw["perp_cancellation_ratio_168"],
            },
            "concentration_24": attr_prolet_raw["conc_24"],
            "concentration_168": attr_prolet_raw["conc_168"],
            "labels_24": names_24,
            "alpha_24": attr_prolet_raw["alpha_24"],
            "perp_24": attr_prolet_raw["perp_24"],
            "labels_168": names_168,
            "alpha_168": attr_prolet_raw["alpha_168"],
            "perp_168": attr_prolet_raw["perp_168"],
            "top_24": summarize_top_components(
                names_24, attr_prolet_raw["alpha_24"], attr_prolet_raw["perp_24"], top_n=24
            ),
            "top_168": summarize_top_components(
                names_168, attr_prolet_raw["alpha_168"], attr_prolet_raw["perp_168"], top_n=20
            ),
        },
        "c1_contrast_states": contrast_results,
        "c2_random_shell_null": c2_null_summary,
        "cone_control_issue98": cone_baseline_summary,
        "ce6_massive_activations": ce6_massive_activations,
        "ce7_register_probe": ce7_register_probe,
        "neuron_drilldown": neuron_drilldown,
        "x3_head_frequency_pole": x3_summary,
        "causal_loop_ablations": ablation_results,
    }

    with open(OUT_DIR / "part_a_results.json", "w", encoding="utf-8") as fh:
        json.dump(part_a_json, fh, indent=2)

    torch.save(
        {
            "v_hat_raw": v_hat_raw,
            "v_hat_sym": v_hat_sym,
            "v_hat_refined": v_hat_refined,
            "nu_prolet": nu_prolet,
            "Divine_A_refined": A_ref,
            "Divine_B_refined": B_ref,
            "Divine_M_sym_shell": M_sym_shell,
            "nu_divine": nu_divine,
            "all_neuron_alphas_prolet": torch.from_numpy(all_neuron_alphas),
            "mlp_bias_alphas_prolet": torch.from_numpy(mlp_bias_alphas),
        },
        OUT_DIR / "part_a_tensors.pt",
    )
    print(
        f"=== Part A complete in {time.time() - t0:.1f}s: saved to {OUT_DIR / 'part_a_results.json'} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
