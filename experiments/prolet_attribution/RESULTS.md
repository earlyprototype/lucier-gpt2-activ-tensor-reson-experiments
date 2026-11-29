# Reverse-Engineering the `prolet` Fixed Point: Exact Component Attribution and Row-Uniform Jacobian Spectrum (Issue #94)

## Executive Answer

It is established in 64-bit floating-point arithmetic (`torch.float64`) on GPT-2 Small (124 million learned parameters across 12 transformer layers of 12 attention heads and 1 feed-forward block each) that the settled `prolet` attractor state (`state_prolet.pt`, 12 token positions, rescaled onto its injection sphere of Frobenius length `nu = 1392.6476`) is an exact fixed-point ray of the forward pass to a directional discrepancy of `1 - cos = 1.112e-13` on a 0 to 2 cosine-loss scale where 0 means identical direction and random 768-number vectors sit near 1.00. Across one pass, the 168 additive residual writers (144 attention heads, 12 attention output biases, and 12 feed-forward blocks) amplify the injected state by a total factor of `lambda = 3.755906` (`+2.755906` net radial self-gain above the identity copy of `1.000000`), closing to `4.441e-16` against the full-pass radial gain where random rounding sits near `1e-15`. That radial support is split nearly evenly in aggregate between all 12 feed-forward blocks (`+1.3498`, or `49.0%` of net gain) and all 144 attention heads (`+1.4130`, or `51.3%`), with the 12 attention biases subtracting `0.0070`, yet `69.2%` of the entire 12-layer radial gain (`+1.9060` of `+2.7559`) is written inside the final block (layer 11), led by `L11.MLP` (layer 11 feed-forward block) at `+1.1596` (`42.1%` of net gain), `L0.MLP` (layer 0 feed-forward block) at `+0.2626`, `L11.H0` (layer 11 head 0) at `+0.2126`, and `L11.H8` (layer 11 head 8) at `+0.1914`.

In-loop causal ablations establish a sharp distinction between direct radial share `alpha_c` and causal necessity (`ALIGNMENT_REVIEW.md` section 3.2): zeroing `L11.H0` (layer 11 head 0) (the largest radial-gain head at `+0.2126`, whose `W_OV` write aligns at `0.690` with `prolet`) or `L11.H11` (layer 11 head 11) (`+0.1003`) leaves `prolet` intact at cosine `0.9960` and `0.9909` after 200 passes (still decoding to ` prolet`). By contrast, zeroing `L11.H8` (layer 11 head 8) (only `6.9%` of radial gain and `0.086` `W_OV` alignment with `prolet`, yet carrying the model's largest perpendicular write `1.1674 * nu` and ranking `1/144` in anti-alignment with the high-frequency function-word pole under `X3`) collapses `prolet` to ` the` at probability `0.024` (`cos = -0.1282`), the identical default resting state found when ablating `L11.H8` on `Divine` in finding F17. Zeroing `L11.MLP` (layer 11 feed-forward block) moves the trajectory to ` arguments` (`p = 0.519`, `cos = +0.5990`), and zeroing `L0.MLP` (layer 0 feed-forward block) breaks fixed-point settling (`lag-1 cos = -0.1148`), refuting single-head direction authorship (`CE9`) while confirming `X3`'s structural role for `L11.H8` as a shared anti-frequency gatekeeper. Simultaneously, the exact 767-eigenvalue spectrum of the on-shell map restricted to the 768-dimensional row-uniform invariant subspace (metric `M3` from `docs/ALIGNMENT_REVIEW.md` section 3.4) establishes `0` eigenvalues of modulus `>= 1.0` at both archived `prolet` fixed points (leading modulus `rho_1 = 0.952406`, asymptotic half-life `14.21` passes at `Semantic` and `rho_1 = 0.943461`, half-life `11.91` passes at `Lucier`) and `0` Floquet multipliers of modulus `>= 1.0` around the composed two-pass `Divine` orbit (leading two-pass modulus `0.958343`, per-pass rate `0.978950`, half-life `32.58` passes), while strong non-normality at `prolet` (largest singular value `||M||_2 = 15.79` against spectral radius `0.9524`) keeps worst-case matrix-power norms `||M^k||_2` above `1.0` until pass `k = 26`.

## Provenance and Scope Limits

- **Scripts and raw records:** `experiments/prolet_attribution/01_prolet_attribution.py`, `02_row_uniform_spectrum.py`, and `03_build_report.py`, writing `output/part_a_results.json`, `output/spectrum_results.json`, `output/01_prolet_attribution.log`, and `output/02_row_uniform_spectrum.log`. Every number in this report is read programmatically from those JSON archives under Standing Rule 1 (`torch 2.6.0+cpu`, CPU `float64`).
- **Shell-indexed scope (`CE11`, caveat 7, caveat 19):** The forward pass of a pre-LayerNorm transformer is not scale-invariant because the residual stream bypasses LayerNorm. Every self-gain scalar `alpha_c` and eigenvalue reported here is established at the historical injection norm `nu = 1392.6476` (roughly 70 times layer 0's natural input norm, inside the 50x to 300x five-basin band mapped by the injection-scale sweep).
- **Direct writes versus nonlinear cascade:** Component attribution `alpha_c` measures each unit's direct additive write onto `v_hat*` during one settled pass; an early unit can also influence the state indirectly by altering what downstream LayerNorms, attention heads, and feed-forward gates read.
- **In-manifold spectral scope (`ALIGNMENT_REVIEW.md` section 3.4):** The exact `767`-eigenvalue spectrum covers all perturbations inside the row-uniform invariant manifold (`1_T` tensor-product `u`). Row-breaking perturbations live in the `8448`-dimensional zero-mean complement at `T = 12`; 24 seeded multi-step Jacobian probes in that complement contract at `<= 0.8310` per pass over 10 passes (`step-10 max norm = 1.5697e-01`), consistent with collapse stability, though a full `8448`-eigenvalue census is not claimed.

## 1. Pre-Registered Candidate Explanation Mapping (`C3`, Issue #95)

Before inspecting attribution tables, the issue `#95` registry (`CE1` through `CE11`) was mapped to explicit observables in `01_prolet_attribution.py`:

- **`CE1_corpus_composition`:** Out of scope for single-model fixed-point attribution; requires WebText or OpenWebText duplication statistics.
- **`CE2_tokeniser_structure`:** Out of scope for single-model attribution; requires a matched-corpus model with a different tokeniser.
- **`CE3_readout_geometry`:** Tested via 1,000 isotropic directions in 768 dimensions and >= 2,500 ordinary single-pass GPT-2 Small outputs; weakened if isotropic directions almost never decode to prolet while ordinary outputs place prolet's top-10 embedding cosine inside the normal emission distribution.
- **`CE4_feature_saturation`:** Tested via Part A component attribution and 36,864-neuron decomposition; supported only if top radial-gain contributors specifically promote political economy tokens beyond embedding-cone alignment.
- **`CE5_contingency`:** Tested via component and neuron concentration against the 100-random-direction on-shell null (C2) and lexical diversity of top neuron writes; strengthened if support is spread across generic or multi-thematic units.
- **`CE6_massive_activations`:** Tested directly by projecting v_hat* onto GPT-2 Small's 10 massive-activation dimensions from sink_profile.json and decoding both the 10-coordinate slice and the 758-coordinate masked complement.
- **`CE7_manifesto_register`:** Tested by ranking held-out non-political proclamation vocabulary against specifically socialist vocabulary in the settled state's full logit vector.
- **`CE8_superposition_interference`:** Tested via neuron-level concentration and readout heterogeneity across the 36,864 feed-forward neurons; strengthened if many neurons with non-socialist individual decodes combine to produce prolet.
- **`CE9_single_circuit_artefact`:** Tested directly by 168-component radial shares and 50/200-pass single-component loop ablations; falsified if feed-forward blocks dominate single heads and no single attention head ablation collapses prolet.
- **`CE10_training_trajectory`:** Out of scope on GPT-2 Small due to absence of intermediate training checkpoints.
- **`CE11_apparatus_dependence`:** Resolved at landscape level by the 21-level injection-scale sweep (caveat 19: five-basin band holds across roughly 50x to 300x natural entry norm); all alpha_c values here are explicitly shell-indexed at nu = 1392.6476.

## 2. Hard Preconditions (`P1`, `P2`, `P3`) and Two Methodological Corrections

1. **`P1` (Frame and Shell Rescale):** It is established that `state_prolet.pt` (`Control_prolet_Semantic`, `T = 12` positions, `d_model = 768`) stores the post-forward tensor of Frobenius norm `5230.654886` alongside `initial_norm = 1392.647583` (recomputed fresh in `float32` on the same prompt at `1392.647461`). Rescaling by `c = 0.26624727` places `v_hat*` on the injection sphere before attribution. Singular-value ratio `sigma_2 / sigma_1 = 1.110e-07` (where 0 means exact rank-1 position collapse and `float32` rounding sits near `1.2e-7`) confirms row uniformity. Hard-symmetrising all 12 rows to their exact mean moves `v_hat*` by relative norm `1.436e-07` and changes every one of the 168 `alpha_c` shares by at most `1.312e-08`.
2. **`P2` (Zero-Nudge Fixed-Point Residual First):** One `float64` pass from `v_hat*` yields amplification `lambda_check = ||F(v_hat*)||_F / nu = 3.755906304` (matching the `ALIGNMENT_REVIEW.md` section 3.1 figure `3.755905` to `1.30e-06`) and directional residual `1 - cos(F(v_hat*), v_hat*) = 1.112e-13`. Iterating in `float64` drives the fixed-point residual to `1.266e-15` and shifts individual `alpha_c` shares by at most `3.693e-07`. Hook-based engine execution and direct 12-block evaluation agree to `0.000e+00` in `float32` and `3.005e-16` relative error in `float64`.
3. **`P3` (Archived State Census):** Across the eight archived tensors audited in `contraction/RESULTS.md`, `Control_prolet_Semantic` and `Semantic` agree to `1 - cos = 8.515e-14`, and `Divine_Syntactic` and `Syntactic` agree to `1 - cos = 1.157e-10`, leaving 6 distinct trajectories and 4 `prolet` runs (`Semantic`, `Nonsense`, `Imperative`, `Lucier`). Across those four `prolet` runs, pairwise mean-vector cosines span `0.998685` (`Lucier` versus `Semantic`, differing slightly in per-row shell norm `424.92` versus `402.02`) to `0.999994` (`Nonsense` versus `Imperative`), and `Semantic`, `Nonsense`, and `Imperative` share the identical unordered top-10 token set, confirming `ALIGNMENT_REVIEW.md` section 3.2 `P3` that the archive holds exactly `2` distinct unordered `prolet` top-10 readout sets.
4. **Empirical Verification of `ALIGNMENT_REVIEW.md` Section 3.2's Two Corrections:** Evaluating blocks on `v_hat*` in isolation instead of hooking the accumulated mid-pass residual gives a sum of `1.632223` against the true radial self-gain `2.755906` (an error of `-1.123684`, or `40.8%`). Omitting the 12 attention output biases (`attn.b_O`) leaves a 156-term sum of `2.762865` (an error of `+0.006959`). Including all 168 hooked terms closes to `4.441e-16`.

## 3. Part A: Exact 24-Block and 168-Component Radial Self-Gain Attribution at `prolet`

Each component's radial self-gain is `alpha_c = <c(v_hat*), v_hat*>_F / nu^2`, where signed shares sum to `lambda * cos(theta) - 1 = +2.755906` and `perp_over_nu = ||c_perp||_F / nu` measures the component's write perpendicular to `v_hat*` in units of the shell norm `nu`. Across all 168 components, perpendicular write magnitudes sum to `12.7845 * nu`, yet their vector sum cancels to `1.776e-06 * nu` (a net-to-gross ratio of `1.389e-07`, where 1.0 means no cancellation and 0.0 means complete mutual cancellation), establishing exact balance of non-radial writes at the fixed point.

### Table 1: Complete 24-Block Decomposition (`12` Attention Blocks and `12` Feed-Forward Blocks)

| Layer | Attention `alpha_c` | Attention `%` of net gain | Attention `||c_perp||/nu` | Feed-forward `alpha_c` | Feed-forward `%` of net gain | Feed-forward `||c_perp||/nu` | Layer total `alpha` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `+0.042361` | `+1.54%` | `0.1010` | `+0.262605` | `+9.53%` | `0.5925` | `+0.304966` |
| 1 | `+0.023835` | `+0.86%` | `0.1390` | `-0.060007` | `-2.18%` | `0.2447` | `-0.036172` |
| 2 | `+0.026984` | `+0.98%` | `0.1153` | `-0.054171` | `-1.97%` | `0.4303` | `-0.027186` |
| 3 | `+0.007053` | `+0.26%` | `0.0617` | `-0.016650` | `-0.60%` | `0.0771` | `-0.009598` |
| 4 | `+0.012768` | `+0.46%` | `0.0847` | `-0.006948` | `-0.25%` | `0.0618` | `+0.005820` |
| 5 | `+0.019339` | `+0.70%` | `0.0885` | `-0.010964` | `-0.40%` | `0.0555` | `+0.008375` |
| 6 | `+0.043279` | `+1.57%` | `0.1383` | `-0.014420` | `-0.52%` | `0.0606` | `+0.028859` |
| 7 | `+0.111506` | `+4.05%` | `0.1897` | `-0.003395` | `-0.12%` | `0.0826` | `+0.108112` |
| 8 | `+0.095790` | `+3.48%` | `0.1735` | `-0.017414` | `-0.63%` | `0.1064` | `+0.078377` |
| 9 | `+0.134749` | `+4.89%` | `0.2211` | `+0.015193` | `+0.55%` | `0.1276` | `+0.149942` |
| 10 | `+0.141989` | `+5.15%` | `0.2202` | `+0.096438` | `+3.50%` | `0.1996` | `+0.238427` |
| 11 | `+0.746427` | `+27.08%` | `1.6858` | `+1.159558` | `+42.08%` | `1.0113` | `+1.905985` |

### Table 2: Top 15 Supporting and Top 5 Opposing Components Among All 168 Writers

| Rank | Role | Component | `alpha_c` | Share of `+2.7559` net gain | Perpendicular write `||c_perp||/nu` |
|---:|:---|:---|---:|---:|---:|
| 1 | Supporting | `L11.MLP` (layer 11 feed-forward block) | `+1.159558` | `+42.08%` | `1.0113` |
| 2 | Supporting | `L0.MLP` (layer 0 feed-forward block) | `+0.262605` | `+9.53%` | `0.5925` |
| 3 | Supporting | `L11.H0` (layer 11 head 0) | `+0.212645` | `+7.72%` | `0.2216` |
| 4 | Supporting | `L11.H8` (layer 11 head 8) | `+0.191449` | `+6.95%` | `1.1674` |
| 5 | Supporting | `L11.H11` (layer 11 head 11) | `+0.100342` | `+3.64%` | `0.1870` |
| 6 | Supporting | `L10.MLP` (layer 10 feed-forward block) | `+0.096438` | `+3.50%` | `0.1996` |
| 7 | Supporting | `L8.H2` (layer 8 head 2) | `+0.064349` | `+2.33%` | `0.1462` |
| 8 | Supporting | `L11.H5` (layer 11 head 5) | `+0.056492` | `+2.05%` | `0.1216` |
| 9 | Supporting | `L11.H2` (layer 11 head 2) | `+0.056067` | `+2.03%` | `0.1773` |
| 10 | Supporting | `L7.H6` (layer 7 head 6) | `+0.052858` | `+1.92%` | `0.1322` |
| 11 | Supporting | `L11.H3` (layer 11 head 3) | `+0.049131` | `+1.78%` | `0.1669` |
| 12 | Supporting | `L11.H1` (layer 11 head 1) | `+0.045179` | `+1.64%` | `0.1256` |
| 13 | Supporting | `L10.H4` (layer 10 head 4) | `+0.037743` | `+1.37%` | `0.1079` |
| 14 | Supporting | `L10.H5` (layer 10 head 5) | `+0.033428` | `+1.21%` | `0.0878` |
| 15 | Supporting | `L2.H1` (layer 2 head 1) | `+0.026422` | `+0.96%` | `0.0879` |
| 1 | Opposing | `L1.MLP` (layer 1 feed-forward block) | `-0.060007` | `-2.18%` | `0.2447` |
| 2 | Opposing | `L2.MLP` (layer 2 feed-forward block) | `-0.054171` | `-1.97%` | `0.4303` |
| 3 | Opposing | `L10.H10` (layer 10 head 10) | `-0.039153` | `-1.42%` | `0.1429` |
| 4 | Opposing | `L8.MLP` (layer 8 feed-forward block) | `-0.017414` | `-0.63%` | `0.1064` |
| 5 | Opposing | `L8.H10` (layer 8 head 10) | `-0.017213` | `-0.62%` | `0.0801` |

## 4. Controls `C1` (Contrast States) and `C2` (100 Random On-Shell Directions)

Against the `C2` baseline of `N = 100` seeded random row-uniform directions on the identical `nu = 1392.6476` sphere (`T = 12`), it is established that `prolet` sits at the `100.0th` percentile of radial self-gain (`+2.7559` versus random mean `+0.0259 +/- 0.1224`, max `+0.2804`) and at the `100.0th` percentile of single-pass directional preservation (`cos = 1.000000` versus random mean `0.3606 +/- 0.0519`). On 168-component concentration of `|alpha_c|`, `prolet` carries a Gini coefficient of `0.8055` on a 0 to 1 scale (random mean `0.7685 +/- 0.0511`, `78.0th` percentile), a top-1 absolute share of `32.8%` (random mean `20.9%`, `95.0th` percentile), and an L1/L2 participation ratio `(sum |alpha|)^2 / sum alpha^2` of `8.04` effective components out of 168 (random mean `12.81`): `L11.MLP` is prominent across the entire `nu ~ 1400` shell, so what distinguishes settled attractors from random directions is zero perpendicular residual and specific late-layer synergy rather than anomalous sparsity alone.

### Table 3: Contrast States (`C1`, All 168-Term Closures Verified to `< 1e-12`)

| State key | Decoded top-1 | `nu` | Radial gain `sum alpha_c` | `12` MLPs sum | `144` Heads sum | `1 - cos(F(y), y)` | Top `|alpha_c|` writer |
|:---|:---|---:|---:|---:|---:|---:|:---|
| `prolet_Semantic_primary` | ` prolet` (`p=0.086`) | `1392.65` | `+2.7559` | `+1.3498` | `+1.4130` | `1.11e-13` | `L11.MLP` (`+1.160`) |
| `prolet_Lucier_second` | ` prolet` (`p=0.064`) | `1645.70` | `+2.5727` | `+1.2609` | `+1.3270` | `9.51e-14` | `L11.MLP` (`+1.085`) |
| `prolet_Nonsense` | ` prolet` (`p=0.080`) | `1355.50` | `+2.7023` | `+1.3263` | `+1.3863` | `1.80e-14` | `L11.MLP` (`+1.140`) |
| `prolet_Imperative` | ` prolet` (`p=0.081`) | `1350.29` | `+2.7150` | `+1.3320` | `+1.3925` | `2.31e-14` | `L11.MLP` (`+1.145`) |
| `lang_Anarch_A03` | ` Anarch` (`p=0.058`) | `1366.66` | `+2.5156` | `+1.2287` | `+1.3028` | `1.11e-16` | `L11.MLP` (`+1.058`) |
| `Divine_pivot_Msym` | ` Divine` (`p=0.441`) | `1468.49` | `+2.4207` | `+0.9822` | `+1.3768` | `5.17e-03` | `L11.MLP` (`+0.875`) |
| `Divine_phase_A` | ` Divine` (`p=0.505`) | `1468.49` | `+1.2564` | `+1.2443` | `+0.1586` | `3.15e-01` | `L11.MLP` (`+0.753`) |
| `Divine_phase_B` | ` Divine` (`p=0.225`) | `1468.49` | `+1.3778` | `+0.7666` | `+0.3515` | `3.15e-01` | `L11.MLP` (`+0.636`) |
| `noise17_prolet_R001` | ` prolet` (`p=0.081`) | `1289.23` | `+2.7104` | `+1.3300` | `+1.3902` | `8.88e-16` | `L11.MLP` (`+1.143`) |
| `noise17_solidarity_R008_archived` | ` solidarity` (`p=0.271`) | `1439.74` | `+2.4245` | `+1.1616` | `+1.2812` | `1.29e-06` | `L11.MLP` (`+0.987`) |
| `noise17_solidarity_R008` | ` Anarch` (`p=0.058`) | `1439.74` | `+2.5006` | `+1.2200` | `+1.2967` | `-1.11e-15` | `L11.MLP` (`+1.050`) |
| `noise17_Anarch_R003` | ` Anarch` (`p=0.058`) | `1366.66` | `+2.5156` | `+1.2287` | `+1.3028` | `6.66e-16` | `L11.MLP` (`+1.058`) |
| `noise17_till_R021` | ` till` (`p=0.320`) | `1423.17` | `+2.3991` | `+1.2125` | `+1.2579` | `3.99e-10` | `L11.MLP` (`+1.016`) |
| `noise17_Spells_R006` | ` Spells` (`p=0.333`) | `1412.37` | `+2.6152` | `+1.5262` | `+1.0901` | `1.11e-15` | `L11.MLP` (`+0.966`) |
| `noise17_bourgeois_R009` | ` prolet` (`p=0.062`) | `1282.15` | `+2.5532` | `+1.2501` | `+1.3186` | `0.00e+00` | `L11.MLP` (`+1.076`) |
| `noise17_agitation_R004` | ` till` (`p=0.416`) | `1383.21` | `+2.0041` | `+0.9856` | `+0.8251` | `2.07e-01` | `L11.MLP` (`+0.799`) |
| `old_misscaled_noise_caveat18` | `<U+2015>` (`p=0.642`) | `397.18` | `+9.1160` | `-2.1521` | `+10.0498` | `4.75e-06` | `L11.H8` (`+8.780`) |

- **`Divine` radial body versus flip axis:** At `Divine` phase `A*` and phase `B*`, the radial self-gain along the current state (`+1.2564` and `+1.3778`) is again carried primarily by `L11.MLP` (`+0.753` and `+0.636`), whereas projecting component writes onto the unit flip axis `+d_sym = (A* - B*) / ||A* - B*||_F` singles out `L11.H8` as the dominant phase-reversing writer (at `A*`, `L11.H8` projects at `-3.7719` toward `-d_sym`, pushing `A*` to `B*`; at `B*`, `L11.MLP` projects at `+0.7072` toward `+d_sym`, pushing `B*` back to `A*`).
- **Explicit caveat-18 flag on `old_misscaled_noise_caveat18`:** `state_noise.pt` ran at `nu = 397.18` (roughly `1/sqrt(T)` of language scale, inside the `~10.1x` gain horizontal-bar stratum documented in caveat 18 and issue `#97`) and is retained strictly for historical comparison; the seven `noise17_*` rows from Run 17 supply the pair-matched `nu` controls and exhibit identical late-layer MLP-plus-head structure (`radial gain +2.50` to `+2.84`) to language-seeded basins.

## 5. Neuron Drill-Down Across All 36,864 Neurons, Cone Control (`#98`), and `CE3` / `CE6` / `CE7` / `X3`

Decomposing all 12 feed-forward blocks into `12 * 3,072 = 36,864` individual post-GELU neuron writes plus 12 feed-forward output biases closes every layer's `hook_mlp_out` radial share to at most `1.554e-15`. Across all 36,864 neurons, `17515` contribute positive radial gain summing to `+2.7987` while `19302` oppose it with `-1.4711` (plus `+0.0222` from the 12 `b_out` biases, netting `+1.3498`). Neuron-level magnitude is moderately concentrated (`Gini = 0.8552`, `L1/L2 participation ratio = 877.0` of 36,864 neurons, top-10 neurons carrying `6.07%` of gross neuron `|alpha|`).

- **Ordinary-output embedding-cone control (issue `#98` and `CE3`):** Across `3749` ordinary single-pass post-BOS layer-11 residual vectors from the 125-prompt library, top-10 embedding pairwise cosine (`coherence@10` on `-1` to `1`) has mean `0.4004 +/- 0.0915` (`5th` percentile `0.2797`, median `0.3857`, `95th` percentile `0.5641`). Isotropic random vectors in 768 numbers average `0.2780` (`4.5th` percentile of ordinary outputs, decoding to `prolet` in `0` of `1000` draws, refuting naive readout-gain dominance `CE3`), whereas random positive multiples of a single token embedding average `0.4573` (`73.2th` percentile). Primary `prolet` (`0.4706`) sits at the `77.5th` percentile of ordinary outputs (`Lucier` `prolet` at `0.4097`, `58.6th` percentile), independently reproducing issue `#98`'s finding from committed code that `prolet`'s top-10 pairwise cosine lies inside GPT-2 Small's normal anisotropic output cone (`cos(ln_f(v*), mean_W_E) = -0.3724`, `92.1th` ordinary percentile).
- **Massive-activation coordinate test (`CE6`):** GPT-2 Small's 10 massive-activation coordinates carry `67.12%` of `v_hat*`'s squared norm (comparable to `90.84%` on ordinary prompts). Decoding those 10 coordinates alone yields `,` (`p = 0.0242`, entropy `8.53` nats), whereas zeroing all 10 massive coordinates and decoding the remaining 758 coordinates preserves ` prolet` as top-1 (`p = 0.7125`) and retains `9/10` of `prolet`'s top-10 tokens. It is established that massive-activation coordinates do not carry the `prolet` lexical identity (`CE6` refuted).
- **Register versus political vocabulary (`CE7`):** In `prolet`'s 50,257-token logit ordering, 10 core socialist/Marxist tokens sit at median rank `5.5` (out of 50,257), 5 observed broad political-register nouns (`principles`, `unity`, `freedom`, `movement`, `congress`) sit at median rank `14.5`, and 10 held-out non-political formal proclamation words (`whereas`, `hereby`, `henceforth`, `proclamation`, `charter`, `covenant`, and peers) sit much lower at median rank `1949.5`.
- **Weights-only `L11.H8` versus frequency pole (`X3` from issue `#96`):** After reproducing finding F13's `cos(d_committed, u_glitch_core) = -0.5958` gate (`cos(d_sym, u_glitch_core) = -0.4501`), ranking all 144 heads' weights-only `W_OV` action along the high-frequency pole `-u_glitch_core` places `L11.H8` at rank `1/144` on signed self-projection (`-5.8419`, empirical one-sided `p = 0.0069`, `cos = -0.3037` against 144-head mean `+0.0701 +/- 0.1997`) and rank `61/144` on top singular write-axis alignment (`|cos| = 0.3507`).

### Table 4: Top 10 Supporting Neurons at `prolet` with Empirical Ordinary-Output Cone Percentiles

| Neuron | `alpha_j` | `%` net gain | Post-GELU `a_j` | Signed write top-5 decoded tokens | `coherence@10` (`ord pct`) | `cos(ln_f, mean_W_E)` (`ord pct`) | Overlap w/ `prolet` top-20 |
|:---|---:|---:|---:|:---|---:|---:|---:|
| `L11.N1927` | `+0.04832` | `+1.75%` | `+5.309` | `,`, ` a`, ` the`, `.`, ` no` | `0.328` (`26.1%`) | `-0.360` (`96.9%`) | `1/10` |
| `L11.N2462` | `+0.03578` | `+1.30%` | `+3.920` | `ウス`, ` Canaver`, `afety`, `ワン`, `ーン` | `0.344` (`32.5%`) | `-0.267` (`99.9%`) | `0/10` |
| `L11.N2044` | `+0.03034` | `+1.10%` | `+3.475` | ` of`, ` that`, `of`, ` the`, ` a` | `0.455` (`72.6%`) | `-0.345` (`98.7%`) | `1/10` |
| `L11.N598` | `+0.02369` | `+0.86%` | `+1.921` | ` fundament`, `iability`, `gency`, `lings`, `ners` | `0.269` (`2.8%`) | `-0.274` (`99.9%`) | `0/10` |
| `L11.N2375` | `+0.02173` | `+0.79%` | `+3.598` | `et`, ` numbering`, `ority`, ` rule`, ` set` | `0.238` (`0.1%`) | `-0.212` (`99.9%`) | `0/10` |
| `L11.N974` | `+0.02094` | `+0.76%` | `+3.584` | `ard`, `om`, `os`, `lad`, `ain` | `0.255` (`1.0%`) | `-0.355` (`98.1%`) | `0/10` |
| `L11.N1611` | `+0.02067` | `+0.75%` | `+1.909` | ` the`, ` "`, ` and`, ` to`, ` just` | `0.528` (`89.4%`) | `-0.393` (`78.4%`) | `1/10` |
| `L10.N379` | `+0.02059` | `+0.75%` | `+3.389` | `,`, ` and`, `-`, ` in`, ` on` | `0.599` (`97.4%`) | `-0.413` (`49.1%`) | `1/10` |
| `L11.N1486` | `+0.01890` | `+0.69%` | `+2.480` | ` Citiz`, ` while`, ` htt`, ` before`, `sw` | `0.288` (`7.8%`) | `-0.237` (`99.9%`) | `0/10` |
| `L11.N2173` | `+0.01812` | `+0.66%` | `+1.891` | ` Vaugh`, ` Seym`, `enegger`, ` Baldwin`, ` Ukrain` | `0.329` (`26.6%`) | `-0.298` (`99.9%`) | `0/10` |

Depth caveat on neuron readouts (`#94`): for layer-10 and layer-11 neurons above, input weights `W_in` read the accumulated deep residual stream rather than raw token embeddings, and individual neuron signed writes decode primarily to generic punctuation, function words, or mixed topical sets (`0/10` to `1/10` overlap with `prolet`'s top-20 tokens), indicating that the specific `prolet` lexical field emerges from constructive superposition across many components (`CE8`) rather than one dedicated `prolet` grand-mother neuron (`CE4`).

## 6. Causal Single-Component Loop Ablations at `prolet`

### Table 5: 50-Pass and 200-Pass In-Loop Ablations Seeded at `v_hat*` (`nu = 1392.65`)

| Ablation condition | Pass-50 top-1 (`p`) | Pass-50 `cos` to `prolet` | Pass-200 top-1 (`p`) | Pass-200 `cos` to `prolet` | Pass-200 lag-1 `cos` |
|:---|:---|---:|:---|---:|---:|
| `unablated` | ` prolet` (`0.086`) | `+1.0000` | ` prolet` (`0.086`) | `+1.0000` | `1.000000` |
| `ablate_L11_MLP` | ` prolet` (`0.241`) | `+0.7363` | ` arguments` (`0.519`) | `+0.5990` | `0.999969` |
| `ablate_L0_MLP` | `.` (`0.081`) | `+0.3698` | `\n` (`0.079`) | `+0.3403` | `-0.114831` |
| `ablate_L11_H0` | ` prolet` (`0.077`) | `+0.9960` | ` prolet` (`0.080`) | `+0.9960` | `1.000000` |
| `ablate_L11_H8` | ` the` (`0.024`) | `-0.1282` | ` the` (`0.024`) | `-0.1282` | `1.000000` |
| `ablate_L11_H11` | ` prolet` (`0.121`) | `+0.9913` | ` prolet` (`0.123`) | `+0.9909` | `1.000000` |
| `ablate_top3_heads_joint` | ` the` (`0.026`) | `-0.1590` | ` the` (`0.026`) | `-0.1590` | `1.000000` |
| `ablate_L11_H10_control` | ` Anarch` (`0.091`) | `+0.9965` | ` Anarch` (`0.091`) | `+0.9965` | `1.000000` |

Interpretation (`established` for these interventions): direct radial attribution `alpha_c` does not index causal necessity. Removing `L11.H0` (`#1` radial head, `alpha = +0.213`, `W_OV` write aligned at `0.690` with `prolet`) or `L11.H11` (`alpha = +0.100`) leaves the trajectory inside `prolet` (`cos = +0.9960` and `+0.9909`), whereas removing `L11.H8` (`alpha = +0.191`, `W_OV` write aligned at only `0.086` with `prolet`, perpendicular write `1.1674 * nu`, rank `1/144` anti-frequency head under `X3`) collapses the trajectory to ` the` (`p = 0.024`, `cos = -0.1282`), matching finding F17's `Divine` ablation endpoint. Removing `L11.MLP` (`alpha = +1.160`) or `L0.MLP` (`alpha = +0.263`) likewise destroys `prolet` (`cos = +0.5990`, decoding to ` arguments`, and unsettled `cos = +0.3403`, `lag-1 = -0.1148`), establishing that `prolet` requires both feed-forward radial amplification and `L11.H8`'s perpendicular repulsion from the high-frequency `' the'` default.

## 7. Part C Replacement: Exact 767-Eigenvalue Row-Uniform On-Shell Jacobian Spectrum (`M3` In-Manifold)

### Verification Gates (`02_row_uniform_spectrum.py`)

- **Gate 0 (Prior-art continuity):** Reproduces `08_hinge_eigenvalue.py` / `03_spectrum.py` on `state_divine.pt`: committed-axis Rayleigh quotient `-0.863580` (ref `-0.863580`), symmetric-axis `-4.275075` (ref `-4.275078`), composed `+0.099339` (ref `+0.099339`).
- **Gate 1 (Radial null):** `||DS_row(u*) u_hat*||_2 = 3.870e-16` at `prolet`, `2.467e-16` at `Divine` `A*`, and `2.041e-16` at `Divine` `B*` (all `< 1e-13`).
- **Gate 2 (Tangency):** Maximum normal component across all 767 orthonormal tangent basis vectors is `2.226e-15` at `prolet` and `2.085e-16` on composed `Divine` `DS2(A*)` (all `< 1e-13`).
- **Gate 3 (Finite differences, full `[T=12, 768]` tensor JVP, and `T`-invariance):** Central finite differences at `eps = 1e-6 * nu_row` agree with `DS_row` to `7.677e-10` at `prolet` and `1.130e-09` on two-pass `Divine`. Full `[T=12, 768]` `OnShellMap` JVP agrees with `DS_row` to `2.597e-15` (output row spread `6.419e-16`), and the full `768 x 768` Jacobian at `T = 12` matches `T = 1` to Frobenius norm `2.553e-14`.

### Table 6: In-Manifold Spectral Summary Across Attractors (`767` Tangent Eigenvalues Each)

| Attractor state | Period `p` | Count `|lambda| >= 1` | Leading `|lambda_1|` | Per-pass rate `|lambda_1|^{1/p}` | Implied half-life (passes) | Median `|lambda|` | Operator `||M||_2` | First pass `||M^k||_2 < 1` |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prolet` (`Semantic`, `nu=1392.65`) | 1 | `0` | `0.952406` | `0.952406` | `14.21` | `0.2390` | `15.79` | `26` |
| `prolet` (`Lucier`, `nu=1645.70`) | 1 | `0` | `0.943461` | `0.943461` | `11.91` | `0.2496` | `16.31` | `32` |
| `Divine` cycle (`DS2(A*)`, `nu=1468.49`) | 2 | `0` | `0.958343` | `0.978950` | `32.58` | `0.0768` | `2.17` | `>50 cycles` |
| `Divine` unfixed midpoint `M_sym` | 1 (tangent proj) | `1` | `1.207090` | `1.207090` | unstable | `0.2779` | `24.90` | none |

### Table 7: Top 10 Distinct Eigenmodes of `DS_row(u*)` at Primary `prolet`

| Mode `#` | Type | `Re(lambda)` | `|Im(lambda)|` | Modulus `|lambda|` | Argument (deg) | Passes / rev | Eigen-residual |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 1 | `real` | `+0.952406` | `0.000000` | `0.952406` | `0.00` | n/a | `6.28e-15` |
| 2 | `pair` | `+0.935997` | `0.060834` | `0.937972` | `3.72` | `96.81` | `8.97e-15` |
| 3 | `real` | `+0.897742` | `0.000000` | `0.897742` | `0.00` | n/a | `8.48e-15` |
| 4 | `pair` | `+0.862071` | `0.064904` | `0.864510` | `4.31` | `83.61` | `7.12e-15` |
| 5 | `real` | `+0.857439` | `0.000000` | `0.857439` | `0.00` | n/a | `6.31e-15` |
| 6 | `pair` | `+0.844366` | `0.119921` | `0.852839` | `8.08` | `44.54` | `5.80e-15` |
| 7 | `real` | `+0.843943` | `0.000000` | `0.843943` | `0.00` | n/a | `5.02e-15` |
| 8 | `pair` | `+0.833981` | `0.090289` | `0.838854` | `6.18` | `58.26` | `5.98e-15` |
| 9 | `real` | `+0.835684` | `0.000000` | `0.835684` | `0.00` | n/a | `6.58e-15` |
| 10 | `pair` | `+0.815998` | `0.021869` | `0.816291` | `1.54` | `234.50` | `6.07e-15` |

- **Non-normality and the ~30-pass settling delay (`ALIGNMENT_REVIEW.md` section 3.4):** At primary `prolet`, Henrici's relative departure from normality is `0.8634` (where 0 means a normal matrix with mutually perpendicular eigenvectors and 1 means maximal non-normal shear), and the single-step operator 2-norm is `15.79` (`16.6` times the spectral radius `0.9524`). Consequently, `||M^k||_2` remains above `1.0` for `25` consecutive passes (`first < 1` at `k = 26`, `first < 0.5` at `k = 39`). It is inferred that local non-normal transient amplification contributes directly to the ~25 to 30 iteration plateau observed before exponential contraction in `contraction/RESULTS.md`.
- **`Divine` Floquet phase invariance and period-doubling structure:** All 767 Floquet multiplier moduli of `DS_row(B*) @ DS_row(A*)` and `DS_row(A*) @ DS_row(B*)` agree to at most `6.994e-15`. At the unfixed midpoint `M_sym`, the projected single-pass tangent operator has `1` unstable eigenvalue, led by a real flip eigenvalue `-1.2071` aligned at `|cos| = 0.9989` with `d_sym`.
- **Static weight-sum approximation failure study (`ALIGNMENT_REVIEW.md` section 3.4 line 108):** The pure weights-only sum `S1` (`I + sum_l [OV_l + 0.5 MLP_l]`) has top eigenvector cosine `+0.0998` to `prolet` (decoding to `-`, not `prolet`), relative Frobenius error `11.38x` against the true tangent Jacobian, and `742` spurious eigenvalues `>= 1.0` out of 767 (leading modulus `25.34`). Even the state-evaluated isolated-block Jacobian sum `S2` (`I + sum_l J_l(u*)` at `prolet`, omitting inter-layer composition) suffers relative Frobenius error `0.90x` (`90%` matrix error), misplaces the leading tangent modulus near marginality (`0.9991` against the true `0.9524`, with leading-eigenvector cosine only `0.3432`), and its unnormalised top eigenvector aligns at only `+0.2669` with `prolet` (decoding to ` the`). Layer composition is essential and cannot be approximated by summing per-layer operators.

## What Happened, What It Means, What Remains, and Operator Decisions

1. **What happened:** Both `01_prolet_attribution.py` and `02_row_uniform_spectrum.py` ran in `float64` on offline GPT-2 Small weights, passing every precondition (`P1` to `P3`), exact 24-term and 168-term radial closure (`< 1e-15`), 36,864-neuron closure (`< 1e-14`), contrast (`C1`) and 100-direction null (`C2`) controls, ordinary-output cone percentiles (`#98`), massive-activation (`CE6`) and head-pole (`X3`) checks, 200-pass single-component loop ablations, and all four Jacobian verification gates (`Gates 0` to `3`).
2. **What it means:** `prolet` is established as a locally attracting fixed point (`0` of `767` in-manifold eigenvalues at or above `1.0`) whose `+2.7559` radial self-gain is concentrated (`69.2%`) in block 11, led by `L11.MLP` (`+1.160`), `L0.MLP` (`+0.263`), `L11.H0` (`+0.213`), and `L11.H8` (`+0.191`). Single-component ablations separate direction authorship from sink avoidance: `L11.H0` writes toward `prolet` yet is dispensable (`CE9` refuted as sole direction author), `L11.MLP` and `L0.MLP` are required for the `prolet` state, and `L11.H8` acts as a shared anti-frequency gatekeeper (`X3` rank `1/144`) whose removal drops both `Divine` and `prolet` into `' the'` (`p = 0.024`). Meanwhile `prolet` does not rely on massive-activation coordinates (`CE6` refuted) or isotropic readout bias (`CE3` refuted), sits at the `77.5th` percentile of ordinary GPT-2 Small outputs on top-10 embedding cosine (`#98` confirmed), and combines `877` effective neurons (`CE8` strengthened over single-neuron `CE4`).
3. **What remains:** Full `[T, 768]` transverse eigenspectra across arbitrary sequence lengths, cross-checkpoint or multi-seed training provenance (`CE1`, `CE2`, `CE10`), and global basin-boundary cartography across the `50x` to `300x` injection-scale band remain open.
4. **What needs the operator's decision:** None for issue `#94` execution; the operator may choose whether to close `#95` partially on `CE3`, `CE6`, and `CE9` or keep `#95` open as the standing register for corpus-level candidates `CE1` and `CE2`.
