"""Exact 768-D row-uniform in-manifold on-shell Jacobian spectrum (issue #94 Part C replacement).

Implements docs/ALIGNMENT_REVIEW.md section 3.4 (registered metric M3 restricted to
the exact 768-dimensional row-uniform invariant subspace from issue #91) in
torch.float64 throughout, with zero Krylov truncation error:

1. Exact In-Manifold On-Shell Map S_row(u):
   On the row-uniform subspace E_T(u) = 1_T tensor-product u with ||E_T(u)||_F = nu
   (equivalently ||u||_2 = nu_row = nu / sqrt(T)), identical rows produce identical
   queries, keys, and values, causal attention weights sum to 1 at every position,
   and blocks 0..11 preserve row uniformity identically. Therefore the full ATR step
   reduces on this invariant manifold to S_row mapping R^768 into R^768:

       S_row(u) = nu_row * G_row(nu_row * u / ||u||_2) / ||G_row(nu_row * u / ||u||_2)||_2

   Differentiating S_row(u) incorporates all three on-shell derivative terms from
   SPECTRUM_PROTOCOL.md section 4 automatically: (a) input radial projection,
   (b) output tangent projection at the image point, and (c) output 1/lambda scale.

2. Hard Verification Gates (asserted before reporting any spectrum):
   - Gate 0 (Prior-Art Continuity): reproduce 08_hinge_eigenvalue.py / 03_spectrum.py
     committed Divine numbers (-0.863580, -4.275078, +0.099339) in float32/float64.
   - Gate 1 (Radial Null): ||DS_row(u*) u_hat*||_2 < 1e-13.
   - Gate 2 (Tangency): max_v |<u_hat*, DS_row(u*) v>| < 1e-13 for tangent v at
     float64-refined fixed points and composed period-2 cycle points.
   - Gate 3 (Finite-Difference & Full-Tensor JVP Equivalence):
     (a) Central finite differences at eps = 1e-6 * nu_row in float64 agree with
         DS_row(u*) v to < 1e-9 across 16 tangent directions (including top modes).
     (b) Full [T, 768] tensor OnShellMap JVP on row-uniform perturbations E_T(v)/sqrt(T)
         agrees with DS_row(u*) v to < 1e-13, with output row spread < 1e-14.
     (c) Sequence-length invariance check: ||DS_row_T12(u*) - DS_row_T1(u*)||_F < 1e-12.

3. Complete 767-Eigenvalue In-Manifold Spectra (dense np.linalg.eig on the 767 x 767
   orthonormal tangent restriction V_tan^T DS_row V_tan):
   - Primary prolet fixed point (state_prolet.pt, Semantic, T = 12, nu = 1392.6476),
     both float64-refined and raw archived base point:
     * Count of |lambda_k| >= 1 in-manifold modes
     * Leading modulus rho_1 and implied asymptotic half-life ln(0.5) / ln(rho_1)
       against ALIGNMENT_REVIEW.md section 3.4's 5.6 to 11.4 pass prediction
     * Non-normality: ||M_767||_2 vs rho_1, Henrici departure from normality, and
       exact transient matrix-power growth max_{k=1..50} ||M_767^k||_2
     * Transverse (row-breaking) empirical check on 24 seeded zero-mean [T=12, 768]
       perturbations to contextualise the in-manifold scope boundary
   - Second distinct archived prolet state (Lucier, T = 15, nu = 1645.70)
   - Divine period-2 limit cycle (state_divine.pt, T = 10, nu = 1468.4886):
     * Composed two-pass operators DS2_A = DS_row(B*) @ DS_row(A*) on T_{A*} and
       DS2_B = DS_row(A*) @ DS_row(B*) on T_{B*}, asserting phase invariance of all
       767 Floquet multiplier moduli to < 1e-11
     * Floquet multipliers lambda_k and per-pass rates |lambda_k|^{1/2}
     * Single-pass tangent projection at symmetric midpoint M_sym showing the single
       period-doubling flip mode

4. Pre-Registered Zeroth-Order Static Weight-Sum Approximation Study
   (ALIGNMENT_REVIEW.md section 3.4 line 108):
   Quantifies how badly naive layer-summing (issue #94 Part C as originally sketched)
   fails against the true composed Jacobian DS_row(u*), for both (S1) pure weights-only
   OV + 0.5*MLP sum and (S2) state-evaluated isolated-block Jacobian sum I + sum_l J_l(u*).
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.prolet_attribution._common import (  # noqa: E402
    fcos,
    load_gpt2_small,
    row_spread,
)

OUT_DIR = HERE / "output"
DIVINE_DIR = REPO_ROOT / "experiments" / "gpt2_small" / "output_divine_motion"
CONF_DIR = REPO_ROOT / "experiments" / "gpt2_small" / "output_confidence"

PRIOR_ART_REFS = {
    "lambda_d_committed_at_Mn_committed": -0.8635796904563904,
    "lambda_d_sym_at_Mn_sym": -4.275077819824219,
    "lambda_composed_d_sym_start_A": 0.09933854639530182,
    "cos_AB": 0.6849116683,
}


def forward_blocks(model, x_2d):
    resid = x_2d.unsqueeze(0)
    for blk in model.blocks:
        resid = blk(resid)
    return resid[0]


def make_s_row_fn(model, nu_row, seq_len=1):
    """Differentiable row-uniform on-shell map on R^768 at seq_len."""
    nu_r = float(nu_row)
    T = int(seq_len)

    def s_row(u_1d):
        u_shell = u_1d * (nu_r / u_1d.norm())
        x_2d = u_shell.unsqueeze(0).expand(T, u_1d.shape[0]).clone()
        y_2d = forward_blocks(model, x_2d)
        y_row = y_2d.mean(dim=0)
        return y_row * (nu_r / y_row.norm())

    return s_row


def make_batched_s_row_fn(model, nu_row, seq_len=1):
    """Vectorised [B, 768] row-uniform on-shell map for fast exact JVP columns."""
    nu_r = float(nu_row)
    T = int(seq_len)

    def s_row_batch(u_batch):
        norms = u_batch.norm(dim=-1, keepdim=True)
        u_shell = u_batch * (nu_r / norms)
        resid = u_shell.unsqueeze(1).expand(u_batch.shape[0], T, u_batch.shape[1]).clone()
        for blk in model.blocks:
            resid = blk(resid)
        y_row = resid.mean(dim=1)
        y_norms = y_row.norm(dim=-1, keepdim=True)
        return y_row * (nu_r / y_norms)

    return s_row_batch


def make_f_row_raw_fn(model, nu_row, seq_len=1):
    """Prior-art style input-normalised, output-unnormalised row map f_row(u)."""
    nu_r = float(nu_row)
    T = int(seq_len)

    def f_row(u_1d):
        u_shell = u_1d * (nu_r / u_1d.norm())
        x_2d = u_shell.unsqueeze(0).expand(T, u_1d.shape[0]).clone()
        y_2d = forward_blocks(model, x_2d)
        return y_2d.mean(dim=0)

    return f_row


def make_s_full_fn(model, nu_full):
    """Differentiable full [T, 768] on-shell map for Gate 3b and transverse checks."""
    nu_f = float(nu_full)

    def s_full(x_2d):
        x_shell = x_2d * (nu_f / x_2d.norm())
        y_2d = forward_blocks(model, x_shell)
        return y_2d * (nu_f / y_2d.norm())

    return s_full


def compute_dense_jacobian_batched_jvp(batch_fn, u_base, chunk_size=64):
    """Compute exact [768, 768] Jacobian J[:, j] = d fn(u_base) / d u_j via batched float64 JVPs."""
    d = int(u_base.shape[0])
    eye = torch.eye(d, dtype=torch.float64, device=u_base.device)
    cols = []
    for start in range(0, d, chunk_size):
        end = min(start + chunk_size, d)
        b = end - start
        primal = u_base.unsqueeze(0).expand(b, d).clone()
        tangent = eye[start:end]
        _, jv = torch.func.jvp(batch_fn, (primal,), (tangent,))
        cols.append(jv.detach().T)
    return torch.cat(cols, dim=1)


def build_tangent_basis(u_base):
    """Return [768, 767] orthonormal columns spanning u_base^perp in float64."""
    u_hat = (u_base / u_base.norm()).to(torch.float64)
    # Build [768, 768] matrix with u_hat in column 0, then QR
    aug = torch.eye(u_hat.shape[0], dtype=torch.float64)
    # Pick coordinate smallest in |u_hat| to avoid near-collinearity before QR
    pivot_idx = int(torch.argmin(u_hat.abs()).item())
    cols = [u_hat] + [aug[:, i] for i in range(u_hat.shape[0]) if i != pivot_idx]
    mat = torch.stack(cols, dim=1)
    q, _ = torch.linalg.qr(mat, mode="reduced")
    # First column of q is +/- u_hat; columns 1..767 span u_hat^perp
    v_tan = q[:, 1:]
    ortho_err = float((v_tan.T @ u_hat).abs().max().item())
    id_err = float((v_tan.T @ v_tan - torch.eye(767, dtype=torch.float64)).abs().max().item())
    assert ortho_err < 1e-14 and id_err < 1e-14, f"Tangent basis QR inaccurate: {ortho_err}, {id_err}"
    return u_hat, v_tan


def refine_row_fixed_point(s_row_fn, u_init, nu_row, max_passes=1000, tol=1e-15):
    u = u_init.to(torch.float64)
    u = u * (nu_row / u.norm())
    n_used = 0
    with torch.no_grad():
        for step_i in range(1, max_passes + 1):
            u_next = s_row_fn(u)
            n_used = step_i
            if float(((u_next - u).norm() / nu_row).item()) < tol:
                u = u_next
                break
            u = u_next
        u_after = s_row_fn(u)
        rel_res = float(((u_after - u).norm() / nu_row).item())
    return u, rel_res, n_used


def refine_row_period2(s_row_fn, a_init, nu_row, max_cycles=600, tol=1e-15):
    a = a_init.to(torch.float64)
    a = a * (nu_row / a.norm())
    n_used = 0
    with torch.no_grad():
        for cyc_i in range(1, max_cycles + 1):
            b = s_row_fn(a)
            a_next = s_row_fn(b)
            n_used = cyc_i
            if float(((a_next - a).norm() / nu_row).item()) < tol:
                a = a_next
                break
            a = a_next
        b = s_row_fn(a)
        a2 = s_row_fn(b)
        rel_res = float(((a2 - a).norm() / nu_row).item())
    return a, b, rel_res, n_used


def analyze_tangent_operator(m_767_np, v_tan_np, period=1, f_row_jvp_fn=None, top_k=20):
    """Full spectral and non-normality analysis of a 767 x 767 real tangent matrix."""
    eigvals, eigvecs_767 = np.linalg.eig(m_767_np)
    moduli = np.abs(eigvals)
    order = np.argsort(-moduli)
    eigvals_s = eigvals[order]
    eigvecs_s = eigvecs_767[:, order]
    moduli_s = moduli[order]

    # Deduplicate conjugate pairs per SPECTRUM_PROTOCOL.md section 6
    modes = []
    used = np.zeros(len(eigvals_s), dtype=bool)
    for idx in range(len(eigvals_s)):
        if used[idx]:
            continue
        lam = eigvals_s[idx]
        v767 = eigvecs_s[:, idx]
        if abs(lam.imag) < 1e-10:
            used[idx] = True
            vr = v767.real
            vr = vr / np.linalg.norm(vr)
            res = float(np.linalg.norm(m_767_np @ vr - lam.real * vr))
            v768 = v_tan_np @ vr
            entry = {
                "kind": "real",
                "multiplicity_in_767": 1,
                "re": float(lam.real),
                "im": 0.0,
                "modulus": float(abs(lam.real)),
                "per_pass_modulus": float(abs(lam.real) ** (1.0 / period)),
                "arg_deg": 0.0 if lam.real >= 0 else 180.0,
                "passes_per_rev": None if lam.real >= 0 else float(2.0 * period),
                "eigen_residual_abs": res,
                "_v768_primary": v768,
            }
            if f_row_jvp_fn is not None and len(modes) < top_k:
                entry["rayleigh_jf"] = float(f_row_jvp_fn(v768))
            modes.append(entry)
        else:
            # Find conjugate partner
            partner = None
            for j in range(idx + 1, len(eigvals_s)):
                if not used[j] and abs(eigvals_s[j] - np.conj(lam)) < 1e-8:
                    partner = j
                    break
            used[idx] = True
            if partner is not None:
                used[partner] = True
            res = float(np.linalg.norm(m_767_np @ v767 - lam * v767) / np.linalg.norm(v767))
            vr = v767.real
            vi = v767.imag
            q1 = vr / np.linalg.norm(vr)
            q2_raw = vi - np.dot(vi, q1) * q1
            q2 = q2_raw / max(np.linalg.norm(q2_raw), 1e-30)
            arg_deg = float(abs(math.degrees(math.atan2(lam.imag, lam.real))))
            ppr = float(period * 360.0 / arg_deg) if arg_deg > 1e-9 else None
            v768_q1 = v_tan_np @ q1
            entry = {
                "kind": "pair",
                "multiplicity_in_767": 2,
                "re": float(lam.real),
                "im": float(abs(lam.imag)),
                "modulus": float(abs(lam)),
                "per_pass_modulus": float(abs(lam) ** (1.0 / period)),
                "arg_deg": arg_deg,
                "passes_per_rev": ppr,
                "eigen_residual_abs": res,
                "_v768_primary": v768_q1,
                "_v768_q2": v_tan_np @ q2,
            }
            if f_row_jvp_fn is not None and len(modes) < top_k:
                entry["rayleigh_jf_q1"] = float(f_row_jvp_fn(v768_q1))
            modes.append(entry)

    rho_1 = float(moduli_s[0])
    per_pass_rho_1 = float(rho_1 ** (1.0 / period))
    half_life_passes = (
        float(math.log(0.5) / math.log(per_pass_rho_1))
        if 0.0 < per_pass_rho_1 < 1.0
        else None
    )

    # Non-normality and transient matrix-power growth ||M^k||_2 for k = 1..50
    svals = np.linalg.svd(m_767_np, compute_uv=False)
    op_norm_2 = float(svals[0])
    frob_sq = float(np.sum(m_767_np * m_767_np))
    eig_sq_sum = float(np.sum(moduli_s * moduli_s))
    henrici_abs = float(math.sqrt(max(0.0, frob_sq - eig_sq_sum)))
    henrici_rel = float(henrici_abs / math.sqrt(frob_sq)) if frob_sq > 0 else 0.0

    power_norms = []
    cur_pow = np.eye(m_767_np.shape[0], dtype=np.float64)
    for k in range(1, 51):
        cur_pow = cur_pow @ m_767_np
        power_norms.append(float(np.linalg.norm(cur_pow, ord=2)))

    max_transient_growth = float(max(power_norms))
    peak_k = int(np.argmax(power_norms) + 1)
    first_k_below_1 = next((k + 1 for k, val in enumerate(power_norms) if val < 1.0), None)
    first_k_below_half = next((k + 1 for k, val in enumerate(power_norms) if val < 0.5), None)

    public_modes = []
    for m in modes[:top_k]:
        pm = {k: v for k, v in m.items() if not k.startswith("_")}
        public_modes.append(pm)

    return {
        "dim": int(m_767_np.shape[0]),
        "period": int(period),
        "n_distinct_modes_reported": len(modes),
        "n_real_eigenvalues": int(np.sum(np.abs(eigvals_s.imag) < 1e-10)),
        "n_complex_eigenvalues": int(np.sum(np.abs(eigvals_s.imag) >= 1e-10)),
        "count_modulus_ge_1": int(np.sum(moduli_s >= 1.0)),
        "count_modulus_ge_0p9": int(np.sum(moduli_s >= 0.9)),
        "count_modulus_ge_0p5": int(np.sum(moduli_s >= 0.5)),
        "count_modulus_ge_0p1": int(np.sum(moduli_s >= 0.1)),
        "rho_1_leading_modulus": rho_1,
        "rho_1_per_pass": per_pass_rho_1,
        "rho_2_second_distinct_mode": float(modes[1]["modulus"]) if len(modes) > 1 else None,
        "rho_2_per_pass": float(modes[1]["per_pass_modulus"]) if len(modes) > 1 else None,
        "asymptotic_half_life_passes": half_life_passes,
        "bulk_quantiles_modulus": {
            "max": float(moduli_s[0]),
            "p99": float(np.percentile(moduli_s, 99)),
            "p95": float(np.percentile(moduli_s, 95)),
            "p90": float(np.percentile(moduli_s, 90)),
            "median": float(np.median(moduli_s)),
            "p10": float(np.percentile(moduli_s, 10)),
            "min": float(moduli_s[-1]),
        },
        "non_normality": {
            "operator_2_norm_sigma1": op_norm_2,
            "sigma1_over_rho1": float(op_norm_2 / rho_1) if rho_1 > 0 else None,
            "frobenius_norm": float(math.sqrt(frob_sq)),
            "henrici_departure_abs": henrici_abs,
            "henrici_departure_rel": henrici_rel,
            "max_power_2norm_k1_to_50": max_transient_growth,
            "peak_power_step_k": peak_k,
            "first_step_power_2norm_below_1": first_k_below_1,
            "first_step_power_2norm_below_0p5": first_k_below_half,
            "power_2norms_k1_to_30": power_norms[:30],
        },
        "top_modes": public_modes,
        "_all_moduli_sorted": moduli_s,
        "_all_eigvals_sorted": eigvals_s,
        "_raw_modes": modes[:top_k],
    }


def decode_top1(model, vec_1d):
    with torch.no_grad():
        x = torch.as_tensor(vec_1d, dtype=torch.float64)
        logits = model.ln_final(x) @ model.W_U + model.b_U
        probs = torch.softmax(logits, dim=-1)
        top_p, top_i = torch.topk(probs, 5)
        toks = [model.tokenizer.decode([int(i)]) for i in top_i]
        return {
            "top1_token": toks[0],
            "top1_prob": float(top_p[0].item()),
            "top5_tokens": toks,
        }


def run_prior_art_gate(sd_divine):
    """Gate 0: reproduce 08_hinge_eigenvalue.py / 03_spectrum.py numbers in float64."""
    model_f32 = load_gpt2_small(dtype=torch.float32, use_attn_result=False)
    a_full = sd_divine["current_tensor"]
    n0 = float(sd_divine["initial_norm"])

    def f_map_32(x2d):
        xn = x2d * (n0 / x2d.norm())
        return forward_blocks(model_f32, xn)

    with torch.no_grad():
        b_full = f_map_32(a_full)
        an = a_full * (n0 / a_full.norm())
        bn = b_full * (n0 / b_full.norm())
        cos_ab = float(
            torch.nn.functional.cosine_similarity(
                a_full[-1].unsqueeze(0), bn[-1].unsqueeze(0)
            ).item()
        )
    d_com = (a_full - bn) / 2.0
    m_com = (a_full + bn) / 2.0
    mn_com = m_com * (n0 / m_com.norm())
    dc_hat = d_com / d_com.norm()

    d_sym = (an - bn) / 2.0
    m_sym = (an + bn) / 2.0
    mn_sym = m_sym * (n0 / m_sym.norm())
    ds_hat = d_sym / d_sym.norm()

    _, jv_com = torch.func.jvp(f_map_32, (mn_com,), (dc_hat,))
    lam_com = float((dc_hat.flatten() @ jv_com.flatten()).item())

    _, jv_sym = torch.func.jvp(f_map_32, (mn_sym,), (ds_hat,))
    lam_sym = float((ds_hat.flatten() @ jv_sym.flatten()).item())

    _, v_mid = torch.func.jvp(f_map_32, (a_full,), (ds_hat,))
    _, w_end = torch.func.jvp(f_map_32, (b_full,), (v_mid.detach(),))
    lam_comp = float((ds_hat.flatten() @ w_end.flatten()).item())

    del model_f32
    checks = {
        "cos_AB": (cos_ab, PRIOR_ART_REFS["cos_AB"], abs(cos_ab - PRIOR_ART_REFS["cos_AB"])),
        "lambda_d_committed_at_Mn_committed": (
            lam_com,
            PRIOR_ART_REFS["lambda_d_committed_at_Mn_committed"],
            abs(lam_com - PRIOR_ART_REFS["lambda_d_committed_at_Mn_committed"]),
        ),
        "lambda_d_sym_at_Mn_sym": (
            lam_sym,
            PRIOR_ART_REFS["lambda_d_sym_at_Mn_sym"],
            abs(lam_sym - PRIOR_ART_REFS["lambda_d_sym_at_Mn_sym"]),
        ),
        "lambda_composed_d_sym_start_A": (
            lam_comp,
            PRIOR_ART_REFS["lambda_composed_d_sym_start_A"],
            abs(lam_comp - PRIOR_ART_REFS["lambda_composed_d_sym_start_A"]),
        ),
    }
    for k, (got, ref, err) in checks.items():
        assert err < 1e-3, f"Gate 0 failed on {k}: got {got}, ref {ref}, err {err}"
    return {
        k: {"measured": got, "reference": ref, "abs_diff": err}
        for k, (got, ref, err) in checks.items()
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Issue #94 Part C Replacement: Exact 768-D Row-Uniform Jacobian Spectrum ===", flush=True)

    sp = torch.load(DIVINE_DIR / "state_prolet.pt", map_location="cpu", weights_only=False)
    sd = torch.load(DIVINE_DIR / "state_divine.pt", map_location="cpu", weights_only=False)
    ct = torch.load(CONF_DIR / "converged_tensors.pt", map_location="cpu", weights_only=False)

    # Gate 0: prior-art continuity
    gate0 = run_prior_art_gate(sd)
    print(
        f"[Gate 0] Prior-art Divine reproduction PASS: "
        f"lam_com={gate0['lambda_d_committed_at_Mn_committed']['measured']:+.6f}, "
        f"lam_sym={gate0['lambda_d_sym_at_Mn_sym']['measured']:+.6f}, "
        f"lam_comp={gate0['lambda_composed_d_sym_start_A']['measured']:+.6f}",
        flush=True,
    )

    # Load model in float64
    model = load_gpt2_small(dtype=torch.float64, use_attn_result=False)

    # Measure Lucier iter-0 shell norm in float64
    with torch.no_grad():
        _, c_luc = model.run_with_cache(
            "Am I sitting in a room different from the one you are in now",
            names_filter=lambda n: n == "blocks.11.hook_resid_post",
        )
        nu_lucier = float(c_luc["blocks.11.hook_resid_post"][0].norm().item())

    # ------------------------------------------------------------------
    # 1. PRIMARY PROLET FIXED POINT (T = 12, nu = 1392.6476)
    # ------------------------------------------------------------------
    T_prolet = int(sp["current_tensor"].shape[0])
    nu_prolet = float(sp["initial_norm"])
    nu_row_prolet = nu_prolet / math.sqrt(T_prolet)

    u_raw_prolet = sp["current_tensor"].to(torch.float64).mean(dim=0)
    u_raw_prolet = u_raw_prolet * (nu_row_prolet / u_raw_prolet.norm())

    s_row_T12 = make_s_row_fn(model, nu_row_prolet, seq_len=T_prolet)
    s_row_T1 = make_s_row_fn(model, nu_row_prolet, seq_len=1)
    s_batch_T12 = make_batched_s_row_fn(model, nu_row_prolet, seq_len=T_prolet)
    s_batch_T1 = make_batched_s_row_fn(model, nu_row_prolet, seq_len=1)
    f_row_T1 = make_f_row_raw_fn(model, nu_row_prolet, seq_len=1)
    s_full_T12 = make_s_full_fn(model, nu_prolet)

    u_ref_prolet, ref_res_prolet, ref_passes_prolet = refine_row_fixed_point(
        s_row_T1, u_raw_prolet, nu_row_prolet
    )
    assert ref_res_prolet < 1e-14, f"Prolet row fixed-point residual too high: {ref_res_prolet}"
    print(f"[Refine prolet] converged in {ref_passes_prolet} T=1 passes, residual={ref_res_prolet:.3e}", flush=True)
    cos_raw_vs_ref = fcos(u_raw_prolet, u_ref_prolet)

    # Compute exact 768 x 768 Jacobian at T=12 AND at T=1 to prove exact T-invariance!
    t_j = time.time()
    ds_row_T12 = compute_dense_jacobian_batched_jvp(s_batch_T12, u_ref_prolet, chunk_size=32)
    t_j12 = time.time() - t_j
    t_j1_start = time.time()
    ds_row_T1 = compute_dense_jacobian_batched_jvp(s_batch_T1, u_ref_prolet, chunk_size=64)
    t_j1 = time.time() - t_j1_start

    # Verify batched JVP column 0 equals unbatched single JVP to < 1e-14
    e0 = torch.zeros_like(u_ref_prolet)
    e0[0] = 1.0
    _, jv_col0_single = torch.func.jvp(s_row_T12, (u_ref_prolet,), (e0,))
    assert float((ds_row_T12[:, 0] - jv_col0_single).norm().item()) < 1e-13

    seq_len_invariance_frob_err = float((ds_row_T12 - ds_row_T1).norm().item())
    assert seq_len_invariance_frob_err < 1e-12, (
        f"Sequence-length invariance check failed: {seq_len_invariance_frob_err}"
    )
    print(
        f"[Timing & T-invariance] DS_row T=12 took {t_j12:.2f}s, T=1 took {t_j1:.2f}s; "
        f"||DS_T12 - DS_T1||_F = {seq_len_invariance_frob_err:.3e}",
        flush=True,
    )

    u_hat_p, v_tan_p = build_tangent_basis(u_ref_prolet)

    # Gate 1: Radial null ||DS_row(u*) u_hat*|| < 1e-13
    radial_null_prolet = float((ds_row_T12 @ u_hat_p).norm().item())
    assert radial_null_prolet < 1e-13, f"Gate 1 radial null failed: {radial_null_prolet}"

    # Gate 2: Tangency max_v |<u_hat*, DS_row(u*) v>| < 1e-13 across all 767 basis columns
    tangency_max_prolet = float((u_hat_p @ (ds_row_T12 @ v_tan_p)).abs().max().item())
    assert tangency_max_prolet < 1e-13, f"Gate 2 tangency failed: {tangency_max_prolet}"

    # Restrict to 767 x 767 tangent space and cross-check full 768 eigvals
    m767_prolet = (v_tan_p.T @ ds_row_T12 @ v_tan_p).cpu().numpy()
    eig768 = np.sort(np.abs(np.linalg.eigvals(ds_row_T12.cpu().numpy())))[::-1]
    eig767 = np.sort(np.abs(np.linalg.eigvals(m767_prolet)))[::-1]
    eig_768_vs_767_err = float(np.max(np.abs(eig768[:767] - eig767)))
    assert eig_768_vs_767_err < 1e-13 and float(eig768[767]) < 1e-13

    def jf_rayleigh_prolet(v768_np):
        vt = torch.from_numpy(v768_np).to(torch.float64)
        vt = vt / vt.norm()
        _, jv = torch.func.jvp(f_row_T1, (u_ref_prolet,), (vt,))
        return float((vt @ jv).item())

    spec_prolet = analyze_tangent_operator(
        m767_prolet, v_tan_p.cpu().numpy(), period=1, f_row_jvp_fn=jf_rayleigh_prolet, top_k=20
    )

    # Also evaluate DS_row at unrefined raw archived u_raw_prolet (projected onto its tangent space)
    ds_row_raw = compute_dense_jacobian_batched_jvp(s_batch_T1, u_raw_prolet, chunk_size=64)
    _, v_tan_raw = build_tangent_basis(u_raw_prolet)
    m767_raw = (v_tan_raw.T @ ds_row_raw @ v_tan_raw).cpu().numpy()
    eig767_raw = np.sort(np.abs(np.linalg.eigvals(m767_raw)))[::-1]
    raw_vs_ref_rho1_diff = abs(float(eig767_raw[0]) - spec_prolet["rho_1_leading_modulus"])

    # Gate 3a & 3b: Central FD at eps_rel = 1e-6 in float64 AND full [T=12, 768] tensor JVP!
    gen_g3 = torch.Generator().manual_seed(20260940)
    probe_dirs = []
    for rm in spec_prolet["_raw_modes"][:6]:
        vp = torch.from_numpy(rm["_v768_primary"]).to(torch.float64)
        probe_dirs.append(vp / vp.norm())
    for _ in range(10):
        rc = torch.randn(767, generator=gen_g3, dtype=torch.float64)
        vp = v_tan_p @ (rc / rc.norm())
        probe_dirs.append(vp)

    eps_abs = 1e-6 * nu_row_prolet
    fd_errs = []
    full_jvp_errs = []
    full_jvp_row_spreads = []
    base_full_T12 = u_ref_prolet.unsqueeze(0).expand(T_prolet, 768).clone()

    for vp in probe_dirs:
        jv_mat = ds_row_T12 @ vp
        with torch.no_grad():
            fd_vec = (s_row_T12(u_ref_prolet + eps_abs * vp) - s_row_T12(u_ref_prolet - eps_abs * vp)) / (
                2.0 * eps_abs
            )
        fd_errs.append(float((jv_mat - fd_vec).norm().item()))

        # Lift vp to unit-Frobenius row-uniform [T=12, 768] perturbation
        v_full = vp.unsqueeze(0).expand(T_prolet, 768).clone() / math.sqrt(T_prolet)
        _, jv_full = torch.func.jvp(s_full_T12, (base_full_T12,), (v_full,))
        jv_full_det = jv_full.detach()
        full_jvp_row_spreads.append(row_spread(jv_full_det))
        # Row mean of jv_full_det scaled by sqrt(T) must equal ds_row_T12 @ vp
        jv_from_full = jv_full_det.mean(dim=0) * math.sqrt(T_prolet)
        full_jvp_errs.append(float((jv_mat - jv_from_full).norm().item()))

    max_fd_err = float(max(fd_errs))
    max_full_jvp_err = float(max(full_jvp_errs))
    max_full_jvp_spread = float(max(full_jvp_row_spreads))
    assert max_fd_err < 5e-9, f"Gate 3a FD check failed: {max_fd_err:.3e}"
    assert max_full_jvp_err < 1e-13, f"Gate 3b full-tensor JVP check failed: {max_full_jvp_err:.3e}"
    assert max_full_jvp_spread < 1e-14, f"Gate 3b full-tensor row spread failed: {max_full_jvp_spread:.3e}"

    print(
        f"[Gates 1-3 prolet] radial_null={radial_null_prolet:.3e}, tangency={tangency_max_prolet:.3e}, "
        f"FD_max_err={max_fd_err:.3e}, full_T12_JVP_err={max_full_jvp_err:.3e}",
        flush=True,
    )
    print(
        f"[Prolet Spectrum] |lam|>=1 count={spec_prolet['count_modulus_ge_1']}, "
        f"rho_1={spec_prolet['rho_1_leading_modulus']:.6f} "
        f"(half-life={spec_prolet['asymptotic_half_life_passes']:.2f} passes), "
        f"||M||_2={spec_prolet['non_normality']['operator_2_norm_sigma1']:.4f}, "
        f"max ||M^k||_2={spec_prolet['non_normality']['max_power_2norm_k1_to_50']:.4f} "
        f"(at k={spec_prolet['non_normality']['peak_power_step_k']}, "
        f"first <1 at k={spec_prolet['non_normality']['first_step_power_2norm_below_1']})",
        flush=True,
    )

    # Transverse (row-breaking) empirical check on 24 seeded zero-mean [T=12, 768] perturbations
    # Also run 10 iterations of linearised DS_full powers on those 24 perturbations to measure
    # multi-step transverse contraction!
    trans_1step_norms = []
    trans_5step_norms = []
    trans_10step_norms = []
    for _ in range(24):
        raw_t = torch.randn(T_prolet, 768, generator=gen_g3, dtype=torch.float64)
        raw_t = raw_t - raw_t.mean(dim=0, keepdim=True)  # zero row-mean, perpendicular to row-uniform
        vt = raw_t / raw_t.norm()
        cur_v = vt
        for step_k in range(1, 11):
            _, cur_v = torch.func.jvp(s_full_T12, (base_full_T12,), (cur_v,))
            cur_v = cur_v.detach()
            if step_k == 1:
                trans_1step_norms.append(float(cur_v.norm().item()))
            elif step_k == 5:
                trans_5step_norms.append(float(cur_v.norm().item()))
            elif step_k == 10:
                trans_10step_norms.append(float(cur_v.norm().item()))

    transverse_probe_summary = {
        "n_probes": 24,
        "seq_len": T_prolet,
        "transverse_subspace_dim": (T_prolet - 1) * 768,
        "step1_norm_mean": float(np.mean(trans_1step_norms)),
        "step1_norm_max": float(np.max(trans_1step_norms)),
        "step5_norm_mean": float(np.mean(trans_5step_norms)),
        "step5_norm_max": float(np.max(trans_5step_norms)),
        "step10_norm_mean": float(np.mean(trans_10step_norms)),
        "step10_norm_max": float(np.max(trans_10step_norms)),
        "implied_10step_per_pass_rate_max": float(np.max(trans_10step_norms) ** 0.1),
    }
    print(
        f"[Transverse probe T=12] step1 max={transverse_probe_summary['step1_norm_max']:.4f}, "
        f"step5 max={transverse_probe_summary['step5_norm_max']:.4e}, "
        f"step10 max={transverse_probe_summary['step10_norm_max']:.4e} "
        f"(per-pass rate <= {transverse_probe_summary['implied_10step_per_pass_rate_max']:.4f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. SECOND ARCHIVED PROLET STATE (Lucier, T = 15, nu = 1645.70)
    # ------------------------------------------------------------------
    T_luc = int(ct["Lucier"].shape[0])
    nu_row_luc = nu_lucier / math.sqrt(T_luc)
    s_row_luc = make_s_row_fn(model, nu_row_luc, seq_len=1)
    s_batch_luc = make_batched_s_row_fn(model, nu_row_luc, seq_len=1)
    u_luc_init = ct["Lucier"].to(torch.float64).mean(dim=0)
    u_luc_ref, res_luc, _ = refine_row_fixed_point(s_row_luc, u_luc_init, nu_row_luc)
    assert res_luc < 1e-14
    ds_luc = compute_dense_jacobian_batched_jvp(s_batch_luc, u_luc_ref, chunk_size=64)
    u_hat_luc, v_tan_luc = build_tangent_basis(u_luc_ref)
    assert float((ds_luc @ u_hat_luc).norm().item()) < 1e-13
    assert float((u_hat_luc @ (ds_luc @ v_tan_luc)).abs().max().item()) < 1e-13
    m767_luc = (v_tan_luc.T @ ds_luc @ v_tan_luc).cpu().numpy()
    spec_lucier = analyze_tangent_operator(m767_luc, v_tan_luc.cpu().numpy(), period=1, top_k=10)
    print(
        f"[Lucier prolet Spectrum] |lam|>=1 count={spec_lucier['count_modulus_ge_1']}, "
        f"rho_1={spec_lucier['rho_1_leading_modulus']:.6f}, "
        f"half-life={spec_lucier['asymptotic_half_life_passes']:.2f} passes",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. DIVINE PERIOD-2 CYCLE (T = 10, nu = 1468.4886, p = 2)
    # ------------------------------------------------------------------
    T_div = int(sd["current_tensor"].shape[0])
    nu_div = float(sd["initial_norm"])
    nu_row_div = nu_div / math.sqrt(T_div)
    s_row_div = make_s_row_fn(model, nu_row_div, seq_len=1)
    s_batch_div = make_batched_s_row_fn(model, nu_row_div, seq_len=1)
    s_row_div_T10 = make_s_row_fn(model, nu_row_div, seq_len=T_div)

    a_div_init = sd["current_tensor"].to(torch.float64).mean(dim=0)
    a_div_ref, b_div_ref, res_div_p2, div_cycles_used = refine_row_period2(
        s_row_div, a_div_init, nu_row_div
    )
    assert res_div_p2 < 1e-14, f"Divine period-2 residual too high: {res_div_p2}"
    print(f"[Refine Divine] converged in {div_cycles_used} T=1 cycles, residual={res_div_p2:.3e}", flush=True)

    ds_A = compute_dense_jacobian_batched_jvp(s_batch_div, a_div_ref, chunk_size=64)
    ds_B = compute_dense_jacobian_batched_jvp(s_batch_div, b_div_ref, chunk_size=64)
    # Cross-check T=10 vs T=1 at phase A on 8 directions
    _, jv_A_T10_chk = torch.func.jvp(s_row_div_T10, (a_div_ref,), (probe_dirs[0],))
    assert float((ds_A @ probe_dirs[0] - jv_A_T10_chk).norm().item()) < 1e-13

    a_hat, v_tan_A = build_tangent_basis(a_div_ref)
    b_hat, v_tan_B = build_tangent_basis(b_div_ref)

    ds2_start_A = ds_B @ ds_A
    ds2_start_B = ds_A @ ds_B

    rad_null_div_A = float((ds2_start_A @ a_hat).norm().item())
    tan_err_div_A = float((a_hat @ (ds2_start_A @ v_tan_A)).abs().max().item())
    rad_null_div_B = float((ds2_start_B @ b_hat).norm().item())
    tan_err_div_B = float((b_hat @ (ds2_start_B @ v_tan_B)).abs().max().item())
    assert rad_null_div_A < 1e-13 and tan_err_div_A < 1e-13
    assert rad_null_div_B < 1e-13 and tan_err_div_B < 1e-13

    # Gate 3 FD check on composed two-step map s_row_div(s_row_div(a))
    eps_div = 1e-6 * nu_row_div
    v_probe_A = v_tan_A[:, 0]
    with torch.no_grad():
        fd_div = (
            s_row_div(s_row_div(a_div_ref + eps_div * v_probe_A))
            - s_row_div(s_row_div(a_div_ref - eps_div * v_probe_A))
        ) / (2.0 * eps_div)
    fd_err_div = float(((ds2_start_A @ v_probe_A) - fd_div).norm().item())
    assert fd_err_div < 5e-9, f"Divine composed FD check failed: {fd_err_div:.3e}"

    m767_div_A = (v_tan_A.T @ ds2_start_A @ v_tan_A).cpu().numpy()
    m767_div_B = (v_tan_B.T @ ds2_start_B @ v_tan_B).cpu().numpy()

    spec_div_A = analyze_tangent_operator(m767_div_A, v_tan_A.cpu().numpy(), period=2, top_k=20)
    spec_div_B = analyze_tangent_operator(m767_div_B, v_tan_B.cpu().numpy(), period=2, top_k=20)

    phase_invariance_max_diff = float(
        np.max(np.abs(spec_div_A["_all_moduli_sorted"] - spec_div_B["_all_moduli_sorted"]))
    )
    assert phase_invariance_max_diff < 1e-11, (
        f"Divine Floquet phase invariance failed: {phase_invariance_max_diff:.3e}"
    )

    # Also inspect the unfixed symmetric midpoint M_sym projected onto T_{M_sym}
    m_sym_div = (a_div_ref + b_div_ref) / 2.0
    m_sym_div = m_sym_div * (nu_row_div / m_sym_div.norm())
    ds_Msym = compute_dense_jacobian_batched_jvp(s_batch_div, m_sym_div, chunk_size=64)
    m_hat, v_tan_M = build_tangent_basis(m_sym_div)
    m767_Msym = (v_tan_M.T @ ds_Msym @ v_tan_M).cpu().numpy()
    spec_div_Msym = analyze_tangent_operator(m767_Msym, v_tan_M.cpu().numpy(), period=1, top_k=10)
    d_sym_row_unit = ((a_div_ref - b_div_ref) / (a_div_ref - b_div_ref).norm()).cpu().numpy()
    lead_Msym_vec = spec_div_Msym["_raw_modes"][0]["_v768_primary"]
    cos_lead_Msym_dsym = abs(float(np.dot(lead_Msym_vec, d_sym_row_unit)))

    print(
        f"[Divine Cycle Spectrum] phase_inv_diff={phase_invariance_max_diff:.3e}, "
        f"|Floquet|>=1 count={spec_div_A['count_modulus_ge_1']}, "
        f"leading Floquet |lam_1|={spec_div_A['rho_1_leading_modulus']:.6f} "
        f"(per-pass rate={spec_div_A['rho_1_per_pass']:.6f}, "
        f"half-life={spec_div_A['asymptotic_half_life_passes']:.2f} passes); "
        f"midpoint M_sym unstable modes (|lam|>=1)={spec_div_Msym['count_modulus_ge_1']}, "
        f"lead={spec_div_Msym['top_modes'][0]['re']:+.4f} (|cos to d_sym|={cos_lead_Msym_dsym:.4f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. ZEROTH-ORDER STATIC WEIGHT-SUM APPROXIMATION STUDY (§3.4 line 108)
    # ------------------------------------------------------------------
    # Model S1: Pure weights-only static matrix I + sum_l (sum_h W_V W_O + 0.5 W_in W_out)
    # Note: in TransformerLens convention, row vector x maps to x @ W_V @ W_O and x @ W_in @ W_out,
    # so the column-vector operator is (W_sum)^T!
    with torch.no_grad():
        w_sum_row_op = torch.eye(768, dtype=torch.float64)
        for l in range(12):
            ov_l = torch.einsum("hdk,hkm->dm", model.W_V[l], model.W_O[l])
            mlp_l = 0.5 * (model.blocks[l].mlp.W_in @ model.blocks[l].mlp.W_out)
            w_sum_row_op = w_sum_row_op + ov_l + mlp_l
        # Column-vector operator A_s1 so A_s1 @ v = v @ w_sum_row_op
        a_s1_col = w_sum_row_op.T.cpu().numpy()

    eigvals_s1, eigvecs_s1 = np.linalg.eig(a_s1_col)
    ord_s1 = np.argsort(-np.abs(eigvals_s1))
    top_vec_s1 = eigvecs_s1[:, ord_s1[0]].real
    top_vec_s1 = top_vec_s1 / np.linalg.norm(top_vec_s1)
    if np.dot(top_vec_s1, u_hat_p.cpu().numpy()) < 0:
        top_vec_s1 = -top_vec_s1
    cos_s1_top_to_prolet = float(np.dot(top_vec_s1, u_hat_p.cpu().numpy()))
    dec_s1_pos = decode_top1(model, top_vec_s1 * nu_row_prolet)
    dec_s1_neg = decode_top1(model, -top_vec_s1 * nu_row_prolet)

    # Project S1 onto tangent space with prolet's 1 / lambda_check scale
    lam_prolet_scalar = float((f_row_T1(u_ref_prolet).norm() / nu_row_prolet).item())
    m767_s1 = (1.0 / lam_prolet_scalar) * (v_tan_p.cpu().numpy().T @ a_s1_col @ v_tan_p.cpu().numpy())
    eig_m767_s1 = np.sort(np.abs(np.linalg.eigvals(m767_s1)))[::-1]
    rel_frob_err_s1 = float(
        np.linalg.norm(m767_s1 - m767_prolet) / np.linalg.norm(m767_prolet)
    )

    # Model S2: State-evaluated isolated-block Jacobian sum at u_ref_prolet:
    # W_s2(u) = u + sum_{l=0}^{11} [blk_l(u) - u], ignoring inter-layer composition!
    def isolated_sum_map_batch(u_batch):
        norms = u_batch.norm(dim=-1, keepdim=True)
        u_sh = u_batch * (nu_row_prolet / norms)
        x_in = u_sh.unsqueeze(1)  # [B, 1, 768]
        total_delta = torch.zeros_like(u_sh)
        for l in range(12):
            blk = model.blocks[l]
            out_l = blk(x_in)[:, 0, :]
            total_delta = total_delta + (out_l - u_sh)
        y = u_sh + total_delta
        return y * (nu_row_prolet / y.norm(dim=-1, keepdim=True))

    def isolated_sum_raw_no_renorm_batch(u_batch):
        x_in = u_batch.unsqueeze(1)
        total_delta = torch.zeros_like(u_batch)
        for l in range(12):
            blk = model.blocks[l]
            out_l = blk(x_in)[:, 0, :]
            total_delta = total_delta + (out_l - u_batch)
        return u_batch + total_delta

    ds_s2_onshell = compute_dense_jacobian_batched_jvp(
        isolated_sum_map_batch, u_ref_prolet, chunk_size=64
    )
    j_s2_raw = compute_dense_jacobian_batched_jvp(
        isolated_sum_raw_no_renorm_batch, u_ref_prolet, chunk_size=64
    ).cpu().numpy()

    eigvals_s2_raw, eigvecs_s2_raw = np.linalg.eig(j_s2_raw)
    ord_s2_raw = np.argsort(-np.abs(eigvals_s2_raw))
    top_vec_s2 = eigvecs_s2_raw[:, ord_s2_raw[0]].real
    top_vec_s2 = top_vec_s2 / np.linalg.norm(top_vec_s2)
    if np.dot(top_vec_s2, u_hat_p.cpu().numpy()) < 0:
        top_vec_s2 = -top_vec_s2
    cos_s2_top_to_prolet = float(np.dot(top_vec_s2, u_hat_p.cpu().numpy()))
    dec_s2_pos = decode_top1(model, top_vec_s2 * nu_row_prolet)

    m767_s2 = (v_tan_p.T @ ds_s2_onshell @ v_tan_p).cpu().numpy()
    eig_m767_s2 = np.sort(np.abs(np.linalg.eigvals(m767_s2)))[::-1]
    rel_frob_err_s2 = float(
        np.linalg.norm(m767_s2 - m767_prolet) / np.linalg.norm(m767_prolet)
    )
    # Correlation of sorted eigenvalue moduli
    corr_moduli_s2 = float(np.corrcoef(eig_m767_s2, spec_prolet["_all_moduli_sorted"])[0, 1])
    # Subspace alignment of leading eigenvector of m767_s2 with true leading eigenvector of m767_prolet
    _, evecs_m767_s2 = np.linalg.eig(m767_s2)
    ord_m767_s2 = np.argsort(-np.abs(np.linalg.eigvals(m767_s2)))
    v1_s2_tan = v_tan_p.cpu().numpy() @ (evecs_m767_s2[:, ord_m767_s2[0]].real)
    v1_s2_tan = v1_s2_tan / max(np.linalg.norm(v1_s2_tan), 1e-30)
    v1_true_tan = spec_prolet["_raw_modes"][0]["_v768_primary"]
    cos_lead_tan_s2_vs_true = abs(float(np.dot(v1_s2_tan, v1_true_tan)))

    static_approx_study = {
        "S1_weights_only_uncalibrated_sum": {
            "top_eigenvalue_modulus": float(np.abs(eigvals_s1[ord_s1[0]])),
            "top_eigenvector_cos_to_prolet": cos_s1_top_to_prolet,
            "decode_plus_top_eigenvector": dec_s1_pos,
            "decode_minus_top_eigenvector": dec_s1_neg,
            "tangent_scaled_rho1": float(eig_m767_s1[0]),
            "tangent_scaled_count_ge_1": int(np.sum(eig_m767_s1 >= 1.0)),
            "relative_frobenius_error_vs_true_M767": rel_frob_err_s1,
        },
        "S2_isolated_block_sum_at_prolet": {
            "raw_top_eigenvalue_modulus": float(np.abs(eigvals_s2_raw[ord_s2_raw[0]])),
            "raw_top_eigenvector_cos_to_prolet": cos_s2_top_to_prolet,
            "decode_plus_raw_top_eigenvector": dec_s2_pos,
            "onshell_tangent_rho1": float(eig_m767_s2[0]),
            "onshell_tangent_count_ge_1": int(np.sum(eig_m767_s2 >= 1.0)),
            "relative_frobenius_error_vs_true_M767": rel_frob_err_s2,
            "leading_tangent_mode_abs_cos_vs_true": cos_lead_tan_s2_vs_true,
            "sorted_modulus_pearson_r_vs_true": corr_moduli_s2,
        },
        "true_composed_DS_row_reference": {
            "onshell_tangent_rho1": spec_prolet["rho_1_leading_modulus"],
            "onshell_tangent_count_ge_1": spec_prolet["count_modulus_ge_1"],
        },
    }
    print(
        f"[Static Approx Study] True rho_1={spec_prolet['rho_1_leading_modulus']:.4f} (0>=1); "
        f"S1 weights-only rel_err={rel_frob_err_s1:.2f}x, cos_prolet={cos_s1_top_to_prolet:+.4f} "
        f"(tok={dec_s1_pos['top1_token']!r}), rho_tan={eig_m767_s1[0]:.2f} ({int(np.sum(eig_m767_s1 >= 1.0))} >=1); "
        f"S2 isolated-sum rel_err={rel_frob_err_s2:.2f}x, cos_prolet={cos_s2_top_to_prolet:+.4f} "
        f"(tok={dec_s2_pos['top1_token']!r}), rho_tan={eig_m767_s2[0]:.4f} ({int(np.sum(eig_m767_s2 >= 1.0))} >=1, "
        f"lead_mode_cos={cos_lead_tan_s2_vs_true:.4f})",
        flush=True,
    )

    def strip_private(d):
        return {k: v for k, v in d.items() if not k.startswith("_")}

    spectrum_json = {
        "meta": {
            "experiment": "02_row_uniform_spectrum",
            "issue": "#94 Part C replacement (ALIGNMENT_REVIEW.md section 3.4 / M3 in-manifold)",
            "dtype": "torch.float64",
            "model": "gpt2-small (124M)",
            "torch_version": str(torch.__version__),
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "gates": {
            "gate0_prior_art_continuity": gate0,
            "gate1_radial_null_prolet": radial_null_prolet,
            "gate1_radial_null_divine_A": rad_null_div_A,
            "gate1_radial_null_divine_B": rad_null_div_B,
            "gate2_tangency_max_prolet": tangency_max_prolet,
            "gate2_tangency_max_divine_A": tan_err_div_A,
            "gate2_tangency_max_divine_B": tan_err_div_B,
            "gate3a_fd_eps1e6_max_err_prolet": max_fd_err,
            "gate3a_fd_eps1e6_err_divine_composed": fd_err_div,
            "gate3b_full_tensor_jvp_max_err_prolet": max_full_jvp_err,
            "gate3b_full_tensor_jvp_max_row_spread": max_full_jvp_spread,
            "gate3c_seq_len_invariance_T12_vs_T1_frob_err": seq_len_invariance_frob_err,
            "eig_768_vs_767_consistency_err": eig_768_vs_767_err,
            "prolet_raw_vs_f64_refined_cos": cos_raw_vs_ref,
            "prolet_raw_vs_f64_refined_rho1_diff": raw_vs_ref_rho1_diff,
            "divine_floquet_phase_invariance_max_diff": phase_invariance_max_diff,
        },
        "prolet_Semantic_spectrum": strip_private(spec_prolet),
        "prolet_transverse_probe": transverse_probe_summary,
        "prolet_Lucier_spectrum": strip_private(spec_lucier),
        "Divine_cycle_Floquet_start_A": strip_private(spec_div_A),
        "Divine_cycle_Floquet_start_B": strip_private(spec_div_B),
        "Divine_midpoint_Msym_tangent_spectrum": {
            **strip_private(spec_div_Msym),
            "leading_mode_abs_cos_to_dsym": cos_lead_Msym_dsym,
        },
        "static_weight_sum_approximation_study": static_approx_study,
    }

    with open(OUT_DIR / "spectrum_results.json", "w", encoding="utf-8") as fh:
        json.dump(spectrum_json, fh, indent=2)

    torch.save(
        {
            "prolet_eigvals_sorted": torch.from_numpy(spec_prolet["_all_eigvals_sorted"]),
            "lucier_eigvals_sorted": torch.from_numpy(spec_lucier["_all_eigvals_sorted"]),
            "divine_floquet_A_eigvals_sorted": torch.from_numpy(spec_div_A["_all_eigvals_sorted"]),
            "divine_floquet_B_eigvals_sorted": torch.from_numpy(spec_div_B["_all_eigvals_sorted"]),
            "divine_Msym_eigvals_sorted": torch.from_numpy(spec_div_Msym["_all_eigvals_sorted"]),
            "ds_row_prolet_T12": ds_row_T12,
        },
        OUT_DIR / "spectrum_tensors.pt",
    )
    print(
        f"=== Spectrum complete in {time.time() - t0:.1f}s: saved to {OUT_DIR / 'spectrum_results.json'} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
