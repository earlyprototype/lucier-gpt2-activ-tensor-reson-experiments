# ATR: Findings (Canonical Record)

## Abstract

Activation Tensor Resonance (ATR) iterates a transformer's full residual-stream
tensor back through its own forward pass (extract at the final layer,
L2-rescale to ν, the first pass's exit norm, an apparatus parameter held fixed
for the run and 67-72× the model's natural entry scale, re-inject at layer 0)
until the state stabilises. On GPT-2 Small,
125 language prompts resolve into five attractor basins (`prolet` 43.2%,
`Divine` 27.2%, `till` 15.2%, `Anarch` 13.6%, `solidarity` 0.8%, classified at
convergence), four of them semantically coherent in embedding space. The
founding hypothesis, that these basins constitute a thematic fingerprint of
the training corpus, readable from any open-weight model, was refuted by the
project's own validation series: GPT-2 Medium, trained on the same corpus,
collapses all prompts to a single empty token; the Pythia models produce
unrelated landscapes; and a random-noise control at first appeared to converge
to eighteen non-semantic attractors disjoint from the five, locating the basins
in the language-driven regime rather than the weight geometry per se. That last
clause did not survive its own repair: the original noise arm ran at the wrong
injection scale and was counted before convergence (caveat 18), and the
matched-scale, convergence-gated re-run (2026-07-31, run 17) inverts it:
classified at the smallest passing lag, the noise trials reproduce all five of
the language arm's basins, with 97 of 125 trials landing in them
(F4). At the injection scale this apparatus uses, the basins belong to the
weights; what language input contributes is again an open question. Diagnostics
attribute the cross-model differences to intrinsic model dynamics, not
apparatus. What remains is a cheap, training-free probe of iterated-dynamics
regimes, one sharp dissociation between dynamics and decoding, and one open
anomaly: why GPT-2 Small, alone in this set, resolves language into few,
semantically coherent attractors. A follow-on readout-audit series (2026-07-19,
findings F6-F12) deepened both halves of that sentence. The dissociation is
resolved: the `Divine` tensor was never wandering; it is an exact period-2
limit cycle (cos(A, f(f(A))) = 1.000000) riding a single, nearly readout-invisible
axis, hidden from every earlier snapshot schedule because those schedules
sampled only even iterations (aliasing), its argmax fixed across both phases.
And the coherence lives one level deeper than previously measured: the settled
basins decode as coherent clusters of related tokens, not single tokens (top-10 readout tokens with mean pairwise
embedding cosine 0.41-0.47 against a 0.27 random baseline, p = 0.001 under
uniform and frequency-matched permutation nulls; that null's evidential value
is now under challenge, caveat 18b), while the winning token
itself carries only 6-9% of the probability mass. A mechanism series (F13-F17)
then traced the cycle to its cause: a single overshooting eigenvalue (-4.3 at the
pivot) executed almost entirely by one attention head, L11.H8, along a flip axis
that connects the model's most-trained and least-trained token directions and
sits almost wholly outside both the readout and the J-lens subspace. The head is
load-bearing for the cycle (ablating it collapses it to a fixed point) but is a
copy promoter on ordinary text, not the copy-suppression head the mechanism first
suggested.

---

**Scope:** Complete record of the ATR experimental series: Stage 0 (repeatability)
through Stage 5 (convergence-gated re-sweep) as of 2026-07-10, across GPT-2 Small,
GPT-2 Medium, Pythia-160m, and Pythia-410m, plus a random-noise null model and
readout diagnostics; extended 2026-07-19 with the Act II.5 readout-audit series
(runs 6-10: full-distribution confidence audit, coherence formalization with
permutation nulls, the `Divine` motion and cycle-anatomy audits, and a J-lens
pilot), reported as findings F6-F12. This document is the reporting register:
where the README (the piece) and this record differ, this record governs.

**Provenance:** Validation runs executed 2026-07-10 on CPU (Windows 11, Python 3.12,
torch 2.7.1, transformer-lens 2.16.1). Run-by-run details, deviations, and environment
notes: [`experiments/RESULTS_SUMMARY.md`](../experiments/RESULTS_SUMMARY.md). Original
exploratory work: 2026-03. Act II.5 runs (6-10) executed 2026-07-19 on CPU in a fresh
cloud container, a different machine class from all prior runs, with `gpt2` and
`gpt2-medium` weights fetched from a legacy Hugging Face S3 mirror and loaded offline
(see F6); their reports live beside their outputs under
`experiments/gpt2_small/output_confidence/`, `output_divine_motion/`, and
`output_jlens_pilot/`. Method specification: [TECHNICAL.md](TECHNICAL.md).

---

## 1. Run inventory

| # | Run | Model(s) | N | Output |
|---|---|---|---|---|
| 0 | Repeatability gate | gpt2-small | 5 prompts × 2 runs | `experiments/gpt2_small/00_reproducibility_gate.ipynb` |
| 1 | Attractor dominance sweep | gpt2-small | 125 prompts, ≤100 iters | `experiments/gpt2_small/output/` |
| 2 | Cross-model sweeps | gpt2-medium, pythia-160m, pythia-410m | 125 prompts each | `experiments/<model>/output/` |
| 3 | Random-noise null model | gpt2-small | 125 Gaussian tensors (seed 42) | `experiments/gpt2_small/output_random_baseline/` |
| 4 | Deep convergence | pythia-410m | 8-prompt subset, 1000 iters | `experiments/pythia_410m/output_deep/` |
| 5 | Convergence-gated re-sweep | gpt2-small | 125 prompts, gate cos>0.999×3, ≤1000 iters | `experiments/gpt2_small/output_gated/` |
| 6 | Full-distribution confidence audit | gpt2-small | 5 prompts × 500 iters + 15 noise trials | `experiments/gpt2_small/output_confidence/` |
| 7 | Coherence formalization + permutation nulls | gpt2-small, gpt2-medium | 20 Small states; 5 Medium prompts ≤100 iters | `experiments/gpt2_small/output_confidence/chordness_formal.md` |
| 8 | Divine motion audit (lag-10 + lag-1 probe) | gpt2-small | 3 trajectories × 1000 iters, +20 lag-1 iters | `experiments/gpt2_small/output_divine_motion/` |
| 9 | Cycle anatomy | gpt2-small | 1 Divine trajectory, iteration-1000 states | `experiments/gpt2_small/output_divine_motion/bell_anatomy.md` |
| 10 | J-lens pilot (restricted) | gpt2-small | 193-token lens × 30 prompts; 8 states probed | `experiments/gpt2_small/output_jlens_pilot/` |
| 11 | Glitch alignment (flip axis vs anomalous-token cluster) | gpt2-small | 1 `Divine` trajectory | `experiments/gpt2_small/output_glitch/` |
| 12 | Flip-axis eigenvalue + per-block/head localisation | gpt2-small | 1 `Divine` trajectory (jvp + finite diff) | `experiments/gpt2_small/output_hinge_eigen/` |
| 13 | Lag-k re-gate + engine `gate_lag` | gpt2-small | 3 states × 25 dense iters | `experiments/gpt2_small/output_lagk/` |
| 14 | J-lens phase probe (both phases, pivot, flip axis) | gpt2-small | pilot lens × cycle states | `experiments/gpt2_small/output_jlens_phase/` |
| 15 | Suppression-head test for L11.H8 | gpt2-small | 144 heads; loop ablation; 12 sentences | `experiments/gpt2_small/output_suppression/` |
| 16 | Per-head spectral test, eigenvector rescore | gpt2-small | 144 heads; stored 009b trajectories + raw weights, no forward passes | `experiments/gpt2_small/output_eigen_rescore/` |
| 17 | Matched-ν noise baseline re-run | gpt2-small | 125 Gaussian tensors (seed 42), pair-matched ν and length, gated | `experiments/noise_rerun/output/` |
| 19 | Fixed-point component attribution, loop ablations, and row-uniform Jacobian spectrum | gpt2-small | 17 states + 100 random shell directions + 3,749 ordinary outputs + 8 loop ablations + 4 dense 767-eigenvalue spectra (float64) | `experiments/prolet_attribution/` |
| - | Tensor convergence diagnostic | all four | reads runs 1–2 | `experiments/cos_sim_diagnostic.ipynb` |
| - | Readout confidence audit | gpt2-small | single-prompt demo | `experiments/output/readout_guardrails_gpt2_small.json` |
| - | All-warm permutation test | gpt2-small (W_E) | 10,000 random 14-token sets | `experiments/gpt2_small/output_permutation/` |

Runs 6-10 are the Act II.5 readout-audit series (2026-07-19), executed on different
hardware from all prior runs (F6). Scripts:
`experiments/gpt2_small/04_readout_confidence.py`, `05_divine_motion.py`,
`06_bell_anatomy.py`, `05_jlens_pilot.py`. Runs 11-15 are the mechanism series
(issue #14, 2026-07-19 onward; findings F13-F17), scripts `07_glitch_alignment.py`
through `11_suppression_test.py`.

## 2. Principal findings

### F1: GPT-2 Small resolves language-driven activity into five attractor basins, stable under convergence gating {#run-5}

Basin shares classified **at lock-in** (cosine similarity of successive mean tensors
> 0.999 sustained ×3 checks), not at a fixed iteration horizon:

| Basin | At iter 100 (superseded) | **At lock-in (canonical)** | W_E neighbourhood |
|:---|---:|---:|:---|
| `prolet` | 44 (35.2%) | **54 (43.2%)** | political philosophy |
| `Divine` | 34 (27.2%) | **34 (27.2%)** | theology |
| `till` | 19 (15.2%) | **19 (15.2%)** | temporal/functional (outlier) |
| `Anarch` | 26 (20.8%) | **17 (13.6%)** | political philosophy |
| `solidarity` | 2 (1.6%) | **1 (0.8%)** | collective action |

91/125 prompts (73%) lock in under the lag-1 convergence gate, all at iteration 120 (the
gate's earliest firing point; the true settling iteration lies between 100 and 120,
finer cadence not measured). The iteration-100 table published earlier over-counted
`Anarch` by ~10 prompts that were still drifting `Anarch`→`prolet`. A pre-registered
hypothesis that `till` was a slow transient was **refuted**: 19/19 `till` prompts
converge and retain their label.

*Distribution-level note (2026-07-19): the five-basin count is an argmax-level
count and stands as stated. At the level of the full readout distribution,
`Anarch` is the rank-3 token inside the `prolet` states' top-10 (F8): `prolet` and
`Anarch` are two argmax peaks over one shared distribution-level structure, two
peaks of one coherent cluster of related tokens, consistent with their geometric proximity in the original
convergence matrix and with the Anarch-to-prolet drift noted above. Counted by
distinct distribution-level structures rather than by distinct winners, the
landscape holds fewer than five objects; the remaining basins' distributions have
not yet had the full audit.*

### F2: The `Divine` basin is readout-stable over a never-settling tensor

The 34 prompts that never pass the convergence gate (to 1000 iterations) are exactly
the 34 `Divine` prompts. Their decoded top-1 token is stable throughout while the
underlying tensor keeps moving, the study's clearest case of dynamics and decoding
dissociating. **Resolved (2026-07-19):** it is an exact period-2 limit cycle,
verified to machine precision (cos(A, f(f(A))) = 1.000000; F9), riding a single
rank-1 flip axis (F10). Two consequences for how this finding is now to be read.
First, the gate: the convergence gate compares consecutive iterates (lag 1), and a
lag-1 gate can never pass a period-2 cycle by construction, whatever its
threshold. "34 prompts never converge" therefore over-claims; the accurate
statement is that these 34 prompts cycle, pending re-gate (a lag-2 gate, a one-line
engine change, would likely classify them as converged; period-2 is demonstrated
for the one audited trajectory, and whether all 34 share it awaits the
33-prompt re-run; the prompt library is restored, issue #24). Second, the readout: the top-1 token is indeed
stable, in both phases of the cycle, but the distribution beneath it shifts with
the cycle (KL about 0.25 nats per half-cycle, F9); every earlier snapshot recorded
phase A only.

### F3: The basin landscape does not generalise across models (fingerprint hypothesis refuted)

| Model | Params | Corpus | Landscape | Tensor verdict (cos_sim_mean) |
|---|---|---|---|---|
| GPT-2 Small | 124M | WebText | 5 semantic basins | partial at 100 (0.91, σ0.15); 73% gate-converged by 120 (lag-1) |
| GPT-2 Medium | 345M | WebText | 1 basin: `D` (100%) | saturated 1.0000 by iter 10 |
| Pythia-160m | 160M | The Pile | 1 basin: `questioned` (94.4%) | saturated 1.0000 by iter 10 |
| Pythia-410m | 410M | The Pile | no consolidation (40+ fragments) | never converges (~0.85 plateau; 9/125 prompts converge; 8-prompt subset at 1000 iters: 8 distinct terminals, cross-prompt sim 0.21) |

GPT-2 Medium shares GPT-2 Small's training corpus and produces no semantic basins.
The hypothesis "attractor basins are a thematic fingerprint of the training corpus,
readable from any model" is **refuted as a general claim**. The semantic-basin
phenomenon is, on current evidence, specific to GPT-2 Small within this set.

### F4: The five basins belong to the language-driven regime, not the weights in general (null model)

*Status: **inverted by the matched-ν, gated re-run (2026-07-31, run 17)**. The
heading is retained as the registered claim; at matched injection scale and
matched convergence state the comparison comes out the other way, and the
outcome blockquote below is the finding's current disposition.*

125 random Gaussian tensors (intended as norm- and length-calibrated to the real
runs; the calibration error is documented below) iterated
through GPT-2 Small converge (position collapse → 1.0000) but into **18 basins**,
counted at iteration 100 before convergence,
dominated by the em-dash token `―` (64%), with ~zero identity overlap with the real
five (1/125 trials reached `prolet`). Bootstrap on the random basin count: 14.1,
95% CI [11, 17]; the real count (5) falls **below** the CI. Real language funnels
into *fewer* attractors than noise, and semantically coherent ones. ATR therefore
reads the model *as driven by language-shaped input*; the basins are not universal
fixed points of the weight geometry.

> **Confounded (2026-07-31, verified; issue #97; caveat 18).** The random arm was
> calibrated with the mean-vector norm (397.18) applied as the Frobenius target, so
> it ran at ~1/√T of the language arms' injection scale (loop gain 10.1× against
> 3.5×), and its 18-basin count was read at iteration 100 unconverged (cosine
> 0.9256) while the language count is at lock-in. Either confound alone could
> produce the 5-vs-18 gap. "Norm- and length-calibrated" above is therefore wrong
> as stated. The direction of the finding may survive; the numbers do not, until
> the matched-ν, gated re-run lands. Downstream inheritance in caveat 18.

> **Re-run landed; the comparison inverts (2026-07-31; run 17,
> `experiments/noise_rerun/01_matched_nu_noise_baseline.py`, report in
> `experiments/noise_rerun/output/report.md`).** 125 noise trials, each
> pair-matched to one real prompt's exact sequence length and iteration-0
> Frobenius norm (injection mean ν 1427.5 against the old run's 397.18), run
> under the engine's convergence gate. 90/125 lock in (median iteration 120)
> into **7 basins, not 18**, and four of the language arm's five absorb most
> of them: `prolet` 22, `solidarity` 21, `Anarch` 17, `till` 17 of the 90
> converged trials (the report's basin table; 77 trials, an 85.6% combined
> share), with `prolet` dominant exactly as in the language arm. The old run's
> dominant basin, the horizontal-bar token `―`, never appears. The remaining
> converged basins are `Spells` (10), `bourgeois` (2) and `agitation` (1);
> that seven-basin table covers the 90 lag-1 lock-ins only. The other 35
> trials all pass at lag 2, the `Divine` cycle's period-2 signature (F9, F15),
> and F15's rule (classify each state at its smallest passing lag) makes them
> basins too: labeled by terminal readout they split `till` 15, `i` 10,
> `player` 5 and `Divine` 5 (the report's periodic table), so the language
> arm's period-2 `Divine` basin itself reappears under noise. Over all 125
> trials at their smallest passing lag the noise arm shows 10 distinct labels,
> every one of the language arm's five among them, and 97/125 trials (77.6%)
> land in those five (the report's all-trials table). **Reading:** at this apparatus's injection scale the
> basins are properties of the weights, not of language-driven input; the
> registered 5-vs-18 gap was manufactured entirely by the two confounds above.
> What language input does contribute at other injection scales is not
> addressed by this control; the ν-sweep (ALIGNMENT_REVIEW §5) is the
> registered follow-up. Downstream findings that consumed the OLD noise states
> (caveat 18's inheritance list) are not repaired by this re-run and keep
> their caveats.

### F5: The cross-model differences are intrinsic, not apparatus artefacts

> **Read the heading as *three apparatus channels exonerated*, not as *apparatus excluded* (qualified
> 2026-07-26).** A fourth channel — tokenisation — differs between the two arms and is untested. Full
> statement at the end of this finding and in caveat 17.

Three attribution results ([SCALING_ARTEFACT_ANALYSIS.md](SCALING_ARTEFACT_ANALYSIS.md)):

1. **Normalisation exonerated** *(superseded in its stated form, 2026-07-31)*:
   originally "the global L2 rescale is effectively invisible to the forward pass
   (layer-0 LayerNorm scale-invariance)." Caveat 7 as amended 2026-07-28 withdraws
   that inference: LayerNorm is scale-invariant but the residual path bypasses it,
   so the map is demonstrably not scale-invariant (cos(F(2x), F(x)) = 0.936 over 12
   blocks). What §1.1 *does* still establish stands: the scalar preserves the mix
   exactly, so the rescale is ruled out as a direction-scrambling artefact at the
   injection step, which was the mechanism this result was interrogating. Whether
   the ν convention itself shapes the landscape (a scale-sensitivity question,
   not a mix question) is open pending the ν-sweep (ALIGNMENT_REVIEW.md §5).
2. **Convergence verdicts are tensor-level:** `cos_sim_mean` never passes through
   token decoding, so Medium/160m saturation and 410m non-convergence are properties
   of the dynamics, not the readout.
3. **Readout is a real but secondary jitter source:** logit margin rises and entropy
   falls as trajectories settle (single-prompt audit); where basin labels appear they
   are high-confidence. The `Divine` dissociation (F2) is the known exception class.
   (Superseded in part, 2026-07-19: the full five-state audit, F7, shows the settled
   basins' argmax confidence is in fact low, p(top-1) 0.064-0.086; the labels are
   carried by a coherent distribution, not a confident winner, and the `Divine`
   exception is resolved in F9.)

*Qualified, 2026-07-26 — a fourth apparatus channel exists and none of the three
results above examines it.* The attribution rules out normalisation, decoding, and
readout jitter. It does not cover **tokenisation**, and the two arms of the
comparison do not tokenise alike: TransformerLens prepends a beginning-of-sequence
token for GPT-2 and not for the NeoX family, so position 0 holds a special token on
one arm and ordinary content on the other (caveat 17). That is an apparatus
difference between the models being compared, in a channel this finding's evidence
never tested. **F5's three results stand as stated; what does not stand is the
headline's implied completeness** — "not apparatus artefacts" is supported for the
three channels checked and unsupported for this one. Whether the difference is
material is untested and cheap to test: recompute the position-indexed metrics over
aligned slices — GPT-2 `[1:]` against Pythia `[:]` — as a sensitivity check, and, to
remove the BOS from the computation rather than only from the metric, add a
`prepend_bos=False` GPT-2 arm. Until that is run, F5 should be read as *three
apparatus channels exonerated*, not as *apparatus excluded*.

---

### The Act II.5 readout-audit series (2026-07-19)

*Findings F6-F12 turn the instruments on the readout itself. Every basin label
ever assigned in this project came from an argmax: the single top token of a
converged state's decoded distribution, which always names something, however
unsure the distribution beneath it is. The series audits the full softmax
distributions (runs 6-7), resolves the `Divine` anomaly (runs 8-9), and takes a
first sounding against the J-space frame (run 10). Where earlier text conflicts
(F2's open question, F5.3's high-confidence impression), the dated notes above and
the findings below govern. Reports:
`experiments/gpt2_small/output_confidence/confidence_report.md` and
`chordness_formal.md`, `output_divine_motion/divine_motion_report.md` and
`bell_anatomy.md`, `output_jlens_pilot/jlens_pilot_report.md`.*

### F6: First cross-hardware replication passed (same code, new machine, three repeats)

The Act II.5 runs executed on a fresh cloud container (CPU), a different machine
class from every prior run, with weights fetched from a legacy Hugging Face S3
mirror and loaded offline. The original five-prompt piece reproduced exactly:
terminal attractors identical (four prompts to `prolet`, the Syntactic prompt to
`Divine`), and the intermediate dissolution waypoints identical too (`Ag` at
iteration 10, `Rousse` at iteration 50, `capit` en route), reproduced three times
over the session's runs on this container. Scope of the claim, stated carefully:
this is replication of the same code on new hardware with mirror-sourced weights,
not independent re-implementation by another investigator; identical attractors
and waypoints are themselves the evidence that the mirror serves the standard
`gpt2` checkpoint. H0, caveat 1, and TECHNICAL.md's Repeatability section are
updated accordingly. Record: run 6, `confidence_report.md` Result 0; session
record `docs/sessions/SESSION_03_HANDOVER.md`.

### F7: The confidence inversion: settled tensors read out at low probability, the unsettled one at high probability

The full-distribution audit (run 6) re-ran the original five-prompt piece (500
iterations, original schedule) and read each converged state's entire softmax
distribution instead of its winner. Effective support below is exp(entropy): the
number of tokens an evenly spread distribution of that entropy would cover.

| State | Tensor settles? | Top-1 | p(top-1) | Logit margin | Entropy (nats) | Effective support |
|:---|:---|:---|:---:|:---:|:---:|:---:|
| Lucier | yes | `prolet` | 0.064 | 0.07 | 5.09 | ~163 tokens |
| Semantic | yes | `prolet` | 0.086 | 0.27 | 5.07 | ~159 |
| Nonsense | yes | `prolet` | 0.080 | 0.22 | 5.07 | ~160 |
| Imperative | yes | `prolet` | 0.081 | 0.23 | 5.07 | ~159 |
| Syntactic | no (a period-2 cycle, F9) | `Divine` | **0.505** | **2.07** | **3.05** | ~21 |

The inversion: the tensors that settle to true fixed points decode at a low-probability
argmax, p(top-1) 0.064-0.086 (roughly 0.06-0.09) with entropy pinned at 5.07-5.09
nats (uniform over the 50,257-token vocabulary would be 10.82), while the one
tensor that does not settle decodes at a high-probability argmax, p = 0.505 (later resolved as
phase A of a two-phase cycle; phase B decodes the same token at p = 0.225, F9).
Both regimes sit inside the model's ordinary expressive range: iteration-0
next-token distributions on the same prompts span p(top-1) 0.03-0.73 and entropy
1.6-7.6 nats. The argmax under-sold the basins: what converged in the `prolet`
states is the distribution itself, entropy flat at 5.07-5.09 nats from iteration
100 to 500 while the argmax never wavered. Confidence alone does not separate
language-driven attractors from noise attractors (the 15 calibrated noise trials
span p(top-1) 0.02-0.73); coherence does, almost cleanly (F8). Record:
`confidence_report.md`, Results 1, 2 and 4.

### F8: The `prolet` basin is a coherent cluster of related tokens, not a single token (permutation-tested)

**Coherence** (first use): the mean pairwise cosine similarity, in the model's
token-embedding space W_E, among the top-k tokens of a converged state's readout
distribution (k = 10 unless stated); a probability-weighted variant weights each
token pair by its probability mass. High coherence means the head of the
distribution is one cluster in embedding space rather than a grab-bag.

*Status: under challenge (caveat 18b); the permutation result below is reported as
measured, and its evidential weight awaits the #98 adjudication. Note also the
effective sample: the "four" states are two distinct vectors (duplicate pairs).*

Under the `prolet` argmax the whole head of the distribution is one lexical field
(Semantic prompt shown; the other three near-identical): `prolet` .086,
`bourgeois` .066, `Anarch` .060, `comrade` .044, `Marx` .041, `proletarian` .036,
`socialist` .021, `anarchist` .020, `congress` .019, `labour` .018, then
`anarchism`, `the`, `movement`, `Lenin`, `comrades`. The state is not weakly
saying `prolet`; it is expressing a coherent cluster of related tokens of which `prolet` is the highest-probability member.

Quantified (runs 6-7) against two permutation nulls of 1000 draws each (test
statistic: plain coherence at k = 10; one-sided p-values with add-one smoothing,
so p = 0.001 is the resolution floor): a **uniform null** (10 tokens drawn
uniformly from the vocabulary; mean 0.268, sd 0.019) and a **frequency-matched
null** (null tokens drawn from the same embedding-norm quantile bins as the real
top-10, embedding norm being the standard offline proxy for token frequency).

- **`prolet` basins (4 states):** plain k10 coherence 0.410-0.471 against the
  ~0.27 baseline; p = 0.001 under BOTH nulls for all four states. The coherence is
  robust to k (plain coherence 0.369-0.489 across k = 5, 10, 20, always far above
  the null) and strengthens under probability weighting (weighted k10 up to
  0.495): the coherence sits exactly where the probability mass is. The two null
  distributions are nearly identical (frequency-matched means 0.270-0.275 vs
  uniform 0.268), so token frequency explains essentially none of the signal.
- **`Divine`:** 0.318. Nominally significant (p = 0.007 uniform, p = 0.005
  frequency-matched) but the effect is a fraction of the prolet states' (0.318 vs
  null 0.271) and weakens to p = 0.037 under probability weighting: a single token, not a
  coherent cluster of related tokens.
- **Noise (15 trials):** at chance in 12 of 15 (p 0.15-0.67). Three of 15 clear
  p < 0.05 under the frequency-matched null: trial 07 (`trader`, 0.309, p =
  0.027), trial 11 (`Hindu`, 0.511, p = 0.001: a genuine Hindu-themed coherent cluster of related tokens,
  `Hindu`, `Bombay`, `Hindus`, `Shiv`, at full prolet strength), and trial 12
  (the horizontal-bar token `―`, U+2015, called the em-dash token in F4; 0.313,
  p = 0.005). Noise can stumble into a real semantic well; it rarely does, while
  the settling language states always did (4/4 as archived; effectively 2
  distinct vectors, caveat 18b). The noise trials additionally inherit the
  caveat-18 mis-calibration.

Coherence therefore separates the families as a strong statistical regularity,
not a perfect classifier. One structural surprise: `Anarch`, a separate basin in
the 125-prompt sweep, is the rank-3 token inside the `prolet` distribution. The
`prolet` and `Anarch` basins are two argmax peaks over one shared
distribution-level structure (two peaks, one coherent cluster of related tokens); see the distribution-level
note under F1 for what this does to the basin count.

Standing of the coherence claim: "four of five basins semantically coherent"
previously rested on the qualitative W_E neighbourhood of each winning token,
its quantitative support having been withdrawn as an anisotropy artifact (caveat
4). The claim now holds one level deeper, in the readout distribution itself,
with permutation support. Record: `confidence_report.md` Result 2,
`chordness_formal.md`.

> **Under challenge (2026-07-31; issue #98; caveat 18b).** The nulls above draw
> random token sets; measured against what GPT-2 actually emits, the 0.27 null is
> claimed to sit at the 2.6th percentile of ordinary outputs and `prolet` at the
> 78th: arithmetic correct, evidence empty. The underlying mechanism (coherence@10
> measures anisotropic-cone position, not meaning: a random multiple of one token
> embedding scores at `prolet`'s level) has been reproduced independently twice.
> The corpus-percentile figures await committed code before this finding is
> amended (adjudication protocol: `ALIGNMENT_REVIEW.md` §4.2). Two subsidiary
> corrections regardless of outcome: the four `prolet` states are effectively
> **two** distinct vectors (two duplicate pairs in the archive; caveat 13 already
> concedes this), and the noise leg inherits the caveat-18 mis-calibration.

### F9: The `Divine` anomaly resolved: an exact period-2 limit cycle, hidden by aliasing

The motion audit (run 8) took the Syntactic prompt to 1000 iterations with
snapshots every 10 iterations from 800 to 1000, plus two controls (the Semantic
prompt as a settled `prolet` state, and one calibrated noise tensor). At lag 10
the `Divine` tensor looked frozen to four decimal places (cosine 1.000000 between
snapshots, L2 about 0.0004). The tell: the consecutive-iteration cosine at every
late snapshot sat at 0.6849 while snapshots 10 apart were identical, which is
impossible unless the state is periodic with a period dividing 10. A lag-1 probe
(20 further iterations from the saved iteration-1000 state, snapshotting every
iteration) settled it: L2 distance from the base state alternates 1249.43, 0.000,
1249.43, 0.001, and so on; cosine alternates 0.6849, 1.0000. The cycle-anatomy run
then verified the cycle exactly: **cos(A, f(f(A))) = 1.000000**.

`Divine` is not a wandering orbit and not a fixed point. It is an exact
**period-2 limit cycle**: the tensor alternates between two states, **phase A**
and **phase B** (first use: the two alternating states of the cycle, phase A
being the one every prior schedule happened to sample), separated by L2 1249
against a last-vector norm of 1612 (cosine 0.685 between them), reproduced to
machine precision every two iterations, locked in since at least iteration 800
and essentially since 250.

Why no prior run saw it: **aliasing** (first use: sampling a periodic signal only
at times that hide its oscillation). From lock-in onward, every snapshot any
schedule recorded fell on even iterations (100, 250, 500, and the lag-10 late
band 800-1000), and an even-only schedule samples a period-2 orbit at a single
phase, so the oscillation was invisible by construction.

Consequences:

- **The convergence gate can never pass this object.** The gate compares
  consecutive iterates (lag 1); on a period-2 cycle, consecutive iterates always
  differ by the full swing (cosine 0.6849 here, far below the 0.999 threshold),
  so a lag-1 gate fails a period-2 cycle by construction, forever. Claims of the
  form "34 prompts never converge" (F2 above; the same phrasing appears in the
  README) should be read as "34 prompts cycle, pending re-gate": a lag-2 gate, a
  one-line engine change, would likely classify `Divine` as converged.
- **The phase caveat.** The previously reported `Divine` readout (p = 0.505,
  entropy 3.05 nats: F7 and the confidence report) is phase A only. The
  distribution shifts with the cycle: phase B reads the same argmax at
  p = 0.2252 with entropy 4.62 nats; KL between phases is about 0.25 nats and
  total variation 0.304 per half-cycle. **The argmax is `Divine` in both
  phases.** The stable-argmax story survives; the stable-distribution story does
  not.
- **The motion is readout-suppressed but not readout-invisible.** Per unit of
  tensor motion, the readout responds at 29.5 percent of an equal-norm
  random-direction baseline (invisibility ratio 0.295, sd 0.003, n = 20; first
  use: the norm of the step's actual effect on the full logit vector divided by
  the mean effect of 20 random directions of equal norm, so values below 1 mean
  the motion is preferentially readout-invisible; here the A-B delta moves the
  logit vector by norm 198 where equal-norm random directions move it by 662).
  The controls bracket it: the `prolet` state's residual motion sits at the
  numerical floor (L2 about 3e-04 per step), and the noise control's drift is
  slightly readout-amplified (ratio 1.12). Hypothesis H-D1 is thereby supported
  in a weakened, more precise form (see the disposition table).

Record: `divine_motion_report.md`; exact-cycle verification in `bell_anatomy.md`.

### F10: Anatomy of the period-2 cycle: one nearly readout-invisible flip axis between a game-vocabulary pole and the glitch-token pole

The cycle-anatomy run (run 9) dissected the cycle recovered from the saved
iteration-1000 checkpoint. Writing the two phases as A = M + d and B = M - d
around their midpoint M, the **flip axis** (first use: the single direction d that
the iterated map negates on each pass; called the hinge in earlier revisions) turns
out to be one global direction: the
per-position flip axes agree at mean pairwise cosine 1.0000 across all ten
positions. The whole tensor inverts along a single rank-1 direction, which makes the
negative-eigenvalue reading of the cycle nearly literal.

- **The same token set at two probability levels.** Phase B's top-10 is the same token set as phase
  A's, in nearly the same order, at different probabilities: `Divine` falls from 0.505
  to 0.225 while `【` rises from 0.064 to 0.126; coherence is 0.318 in both
  phases and at the midpoint. There is no hidden second coherent cluster.
- **The recorded norm contrast is a frame artifact, not an energy redistribution.**
  The last token position was recorded at norm 1612 in phase A and 464 in phase B,
  but the two numbers were taken in different frames (phase A in the raw frame,
  phase B in the shell frame), an artifact of how `06_bell_anatomy.py` built the
  states. On the loop's energy shell both phases carry identical row norms, so the
  oscillation does not redistribute energy across positions. See caveat 15.
- **The flip axis is about 95 percent invisible to the readout.** The axis d produces a
  logit response of 33 against 612 for equal-norm random directions: ratio
  0.054, far more suppressed than the full per-step delta (0.295, F9).
  Decomposed against the unembedding W_U's singular directions, 73 percent of
  the axis energy sits in the bottom-100 (lowest-response) directions and only 13
  percent in the top-100; the pivot M is similarly in the low-response corner (67 percent
  bottom-100). The `Divine` phenomenon inhabits the model's least speakable
  subspace.
- **The poles.** Tokens whose logits rise most toward phase A: `Change`,
  `Divine`, `Release`, `Form`, `Fin`, `Air`, `Dou`, `Ground`, `Physical`, `Wind`
  (a coherent game/elemental-move vocabulary). Toward phase B: `reddits`,
  `ertodd`, `ModLoader`, `espie`, `annis`, `quickShipAvailable`, `ocrats`,
  `orkshire`, `colonists`. Several of these (`ertodd`, a fragment of
  ` petertodd`; `quickShipAvailable`; and neighbours) match the published GPT-2
  anomalous-token cluster, the SolidGoldMagikarp family (Rumbelow and Watkins,
  2023): under-trained tokens whose embeddings sit in a degenerate corner of
  embedding space. Phase B leans toward that corner: direct evidence for the
  earlier speculation that the `Divine` attractor sits near the anomalous-token
  region.

Reading: the period-2 cycle is a rank-1 self-negating mode, swinging between a
game-vocabulary pole and the glitch-token pole, with the swing itself almost
entirely invisible to the vocabulary projection; the stable `Divine` argmax is
the shadow of the shared pivot M. The glitch-token identification is by
inspection against published lists, not a systematic test. Open: whether all 34
`Divine` prompts share this flip axis (the prompt library is restored, issue #24;
the 33-prompt run is queued). Record: `bell_anatomy.md`.

### F11: J-lens pilot: the prolet-inside/Divine-outside prediction did not hold; the boundary that appeared is language-vs-noise

Background: Anthropic's J-space paper ("Verbalizable Representations Form a
Global Workspace in Language Models", 2026) proposes that a model's verbalizable
states occupy a distinguished subspace, probed by a lens built from averaged
Jacobians of the forward map (the J-lens); this repo's reading companion is
`docs/JSPACE_PRIMER.md`. The coherence finding sharpened a prediction from that
reading: a coherent cluster of related tokens looks like a verbalizable, workspace-like state
(inside the J-lens subspace), a high-probability incoherent single token like a projection artifact
from outside it; hence **prolet inside, Divine outside**. A deliberately
restricted pilot lens was built (run 10): J-lens vectors computed by
vector-Jacobian products for a 193-token dictionary (0.4 percent of the
vocabulary) over 30 hand-written prompts (3 percent of the paper's corpus
scale), at all 12 layers; membership probed by least-squares span share and by
nonnegative sparse (k = 25) share, against size- and norm-matched random
dictionaries.

**Verdict at pilot confidence: not supported; the point estimate runs slightly
the other way.** The `Divine` state is at least as lens-expressible as the
`prolet` attractor: higher span share at every layer (L6: 0.211 vs 0.195; L9:
0.181 vs 0.163; L11: 0.173 vs 0.157) and higher sparse share at 11 of 12 layers,
with margins of 0.01-0.02 absolute, and with exactly one `Divine` state and
effectively one `prolet` attractor to compare (the four prolet vectors are
pairwise cosine 0.9987-1.0000): a comparison of two vectors, not two
populations.

What did appear is a coarser boundary: language-vs-noise. Prompt-derived
attractors (`prolet` and `Divine` alike) hold nonnegative-sparse share
0.08-0.12, at or above their random controls in mid layers; converged noise
states sit at 0.05-0.06, clearly below their controls (0.08-0.10) at every
layer, and in the span probe noise falls to 0.11-0.13 by L10-L11 while the
prompt attractors hold 0.15-0.17. At pilot confidence, a J-lens sees converged
noise as less J-space-like than converged language states: the regime finding
(F4) echoed by a different instrument.

Recorded as a null with structure, limitations up front: the pilot lens
dictionary is strongly low-rank (effective rank 4-64 across layers vs 193 for
the random control), which makes the raw lens-vs-random span comparison
uninterpretable as a membership test; the averaged Jacobian is still visibly
moving at 30 prompts (running-mean cosine 0.95-0.98 in early and mid layers);
and the probe pre-dates the period-2 cycle discovery, so it saw phase A only. The full
build (issue #8) should be phase-aware: probe both phases and the pivot M.
Record: `jlens_pilot_report.md`.

### F12: Cross-model: GPT-2 Medium's universal attractor is a typographic cluster over a near-flat readout

The same loop, run on `gpt2-medium` from the same mirror (run 7; five prompts,
max 100 iterations), confirms F3's picture and adds the distribution view. All
five prompts collapse to the `D` state by iteration 5-10 (tensor cosine 1.0).
Its readout is unlike anything in Small: p(top-1) = 0.010, entropy 7.93-7.96
nats, effective support about 2,800 tokens, an order of magnitude flatter than
Small's `prolet` states (entropy about 5.1 nats) and `Divine` phases (3.05 and
4.62). This entropy contrast is itself a new cross-model observation: Small's
language regime produces peaked, thematically saturated readouts; Medium's
single attractor is near-flat.

Yet Medium's top-10 passes the statistical coherence test (plain k10
0.461-0.464 against its own null means of about 0.31; p = 0.001 under both
uniform and frequency-matched nulls). The catch is what the cluster is made of:
`D`, `def`, `A`, `T`, `W`, `AB`, `I`, `The`, `RAW`, `local`: single capital
letters and code-like fragments. These sit close in embedding space because
they share a *typographic* class (short, capitalised, code-adjacent), not a
theme. Coherence measures embedding-space clustering of any kind, and the
frequency-matched null controls for frequency (via the norm proxy) but not for
token shape. Standing methodological rule, recorded here: **no cross-model
coherence claim until a shape-class-matched null exists** (matching token
length, case, and leading-space status). Until then, the *semantic* coherence
phenomenon, a probability-weighted lexical field under a peaked readout,
remains exclusive to GPT-2 Small's language regime among the models tested.
Record: `chordness_formal.md`.

---

### The mechanism series (issue #14, 2026-07-19 onward)

*Findings F13-F17 follow the `Divine` period-2 cycle (F9, F10) down to its
mechanism: which embedding-space directions its flip axis connects (F13), the
eigenvalue and the single attention head that produce the inversion (F14), the
engine change that lets the convergence gate recognise the cycle (F15), where the
two phases and the flip axis sit relative to the J-lens subspace (F16), and
whether the head that drives the cycle belongs to the copy-suppression class
(F17). All five follow the one audited `Divine` trajectory (the Syntactic prompt)
from the committed iteration-1000 checkpoint; whether the other 33 period-2
prompts share the structure awaits the 33-prompt run (prompt library restored,
issue #24; caveat 14). Reports live beside their outputs: `output_glitch/glitch_alignment.md`,
`output_hinge_eigen/hinge_eigenvalue.md`, `output_lagk/lagk_report.md`,
`output_jlens_phase/jlens_phase.md`, `output_suppression/suppression_report.md`.*

### F13: The flip axis connects the model's most-trained and least-trained token directions

F10 identified the phase-B pole of the flip axis with the published GPT-2
anomalous-token cluster (the SolidGoldMagikarp family) by inspection. Run 11
measures it. Writing u for the unit direction from the global mean embedding to a
cluster's centroid, the phase-B pole (-d) is aligned with the geometric core of
under-trained tokens (the control-byte and undecodable-byte tokens plus named
family members): **cos(-d, u_core) = +0.596**, against 1000 random sets (mean
|cos| 0.065, max 0.30) and 1000 norm-matched sets, p < 0.001 under both. The
norm-matched null is the sharp control: sets matching the core's embedding-norm
profile point the *opposite* way (mean +0.48, toward phase A), so the alignment
is about which tokens these are, not their norms. The curated SolidGoldMagikarp
family agrees independently (cos +0.456, p < 0.001 both nulls). The -d ray is
saturated with cluster members: of the top 50 vocabulary tokens by cos(row, -d),
45 are in the 0.1% geometric core and all 50 within the 0.5% shell (a 200-fold
enrichment). The phase-A pole (+d) is the opposite corner: its top 50 tokens are
the highest-frequency function words (`the`, `,`, `in`, `and`, `a`), contain no
cluster member, and 42 of 50 lie in the bottom 0.5% by embedding norm;
cos(u_core, u_function-word) = -0.68. So each pass, the normalised map throws the
state toward the least-trained corner of embedding space and back toward the
most-trained corner. The alignment is a strong tilt, not an identity (0.46-0.60,
not 0.9), and the flip axis also carries a large pivot component, so the
informative pole is -d specifically. It holds identically at all 10 positions
(the flip axis is one global direction), and cluster membership is
basis-independent (Jaccard 1.0, raw vs processed). Record: `glitch_alignment.md`.

### F14: The inversion is one overshooting eigenvalue, executed by a single attention head, L11.H8

F10 conjectured the flip axis carries an effective eigenvalue near -1. Run 12
measures the linearised ATR map by forward-mode autodiff (`torch.func.jvp`,
agreeing with central finite differences to 3-4 significant figures) and reports
two corrections. **Magnitude:** at the symmetric pivot the flip-axis eigenvalue is
not -1 but **-4.3** (an overshooting reflection, cos(Jd, -d) = 0.991), while
around the composed two-step map the projected multiplier along the axis is
**+0.10** (perturbations off the orbit decay by about 90% per period, which is why
the cycle reproduces to machine precision). This is a period-doubling
configuration: a near-fixed pivot (one forward pass returns it 0.995 aligned with
itself) that is flip-unstable along exactly one direction and sheds a stable
finite-amplitude period-2 orbit. **Locality:** the flip axis passes through blocks
0-10 upright (its cosine to itself never falls below +0.88) and is inverted
entirely inside block 11; within block 11 attention outweighs the MLP 12 to 1, and
one head, **L11.H8, carries 99.1% of the attention flip** (per-head d-component
-1.981; no other head exceeds 0.014). Random control directions pass through
upright (eigenvalue near +1). The inversion is thus real, direction-specific, and
localised to a single OV circuit. Frame note: the literal -1 of the original
conjecture appears only for the frame-mixed "committed" flip axis (lambda -0.864);
the physical on-shell axis d_sym carries the -4.3, and the two reconcile once the
loop's renormalisation strips the committed axis's radial part (leaving it 0.973
aligned with d_sym; caveat 15). Record: `hinge_eigenvalue.md`.

### F15: A lag-2 convergence gate recognises the period-2 cycle; the engine now supports it

F9's standing correction (the 34 non-converging prompts are period-2 cycles
"pending re-gate") is now implemented and demonstrated for the one audited
trajectory. `atr_engine.run_atr_gated` gained a **`gate_lag`** parameter (compare
iterate t with t-k; default 1, verified bit-identical to the pre-change engine on
matched runs) and a `lag_scan` helper reporting mean cosine at every lag over a
dense continuation. On a 24-iteration continuation from the committed
iteration-1000 states, three signatures separate cleanly: the `prolet` fixed point
passes at every lag (flat 1.0000000); the `Divine` state fails every odd lag
(0.6849) and passes every even lag (1.0000000), the parity signature of an exact
period-2 cycle, so it is **converged under `gate_lag = 2` and unconvergeable under
`gate_lag = 1`**; the noise control decays monotonically with lag (no period).
Both phases decode to the same argmax (` Divine`, p 0.505 / 0.225). Two honest
limits are recorded. First, the lag-2 gate inherits the same aliasing one octave
up: a period-4 cycle would fail lags 1-3, 5-7 and pass only 4 and 8, invisible
again under lag 2; the recommended 34-prompt re-gate therefore runs the full lag
table on a short dense continuation and gates each state at its smallest passing
lag, rather than swapping one fixed lag for another. Second, the lag-k gate
corrects cycle aliasing but not threshold-blindness to slow drift: the
still-drifting noise control nominally clears 0.999 at every lag in this
decelerated late window. The other 33 period-2 prompts await their run (prompt
library restored, issue #24); one, the Syntactic prompt, is now re-gated as
converged. Record: `lagk_report.md`.

### F16: Phase-aware J-lens: the phases straddle the `prolet` level, the pivot is the most lens-expressible state probed, and the physical flip axis is almost entirely outside the lens

The J-lens pilot (F11) saw only phase A. Run 14 re-runs the same restricted pilot
lens (193 tokens; every F11 limitation inherited, caveat 13) on both phases, the
pivot M, and the flip axis. The pilot's reversal ("`Divine` at least as
lens-expressible as `prolet`") holds for phase A, **strengthens at the pivot M**
(the most lens-expressible object probed, above phase A at every layer), and
**reverses for phase B** (less lens-expressible than the `prolet` attractor at
every layer on both the span and sparse probes). So the cycle is not "inside" or
"outside" the lens as one object: it swings between a more-verbalizable phase and a
less-verbalizable phase, pivoting on the most-verbalizable state in the system.
The physical flip axis d_sym is almost entirely outside the lens: least-squares
span share **0.013 at L11 against a 0.252 chance level** (5% of chance; mean over
layers 0.021 vs 0.249), never above 0.029 at any depth, and its readout-invisible bulk
(97.0% of its energy) is outside the lens at essentially every layer. This
restates F10's readout-invisibility in the lens frame. The frame-mixed committed
axis's milder deficit (0.145 at L11, 58% of chance) is pivot contamination (caveat
15). The language-vs-noise boundary (F4, F11) survives but is now a sparse-probe
story: on the span probe, phase B sits at or below converged-noise level until the
final layer. This is not a null: the phase-blind pilot could not tell the phases
apart, and they are materially distinguishable to the lens. Record:
`jlens_phase.md`.

### F17: L11.H8 is load-bearing for the cycle but is a copy promoter, not a copy-suppression head

The suppression-head hypothesis read L11.H8 (F14) as an instance of the documented
copy-suppression class (like GPT-2 Small's L10.H7), the closed loop recycling its
one-shot negative correction into a sustained oscillation. Run 15 ran three tests.
(1) Among all 144 heads, L11.H8's OV inverts the flip axis d_sym most strongly (cos
-0.9619, gain 63.68, rank 1; per-unit d-component -61 against the runner-up's -1.2,
a different magnitude class). (2) Ablating L11.H8 inside the loop collapses the
cycle to a fixed point within about 10 iterations (the readout going from
` Divine` at p 0.5 to a flat ` the`), while a same-layer control ablation (L11.H0)
leaves a period-2 cycle running, so the head is load-bearing and specifically so.
(3) On ordinary text (no loop), L11.H8 *raises* the attended token's logit at 91.4%
of positions (mean delta +5.97), the opposite of copy suppression, while the L10.H7
positive control shows the documented suppression (87.1% negative, mean -3.62), so
the protocol detects suppression where it exists. **Verdict: (1) supported, (2)
supported, (3) refuted with the opposite sign.** L11.H8 sustains the cycle by
inverting the flip axis, but it is a copy promoter, not a suppressor; the "learned
copy-suppression function" reading is unsupported, and the structural-accident
reading (the cycle exploits a strongly negative direction that happens to sit in
this head's OV spectrum but is not exercised as suppression in ordinary next-token
service) is strengthened. Open: whether d_sym relates to some non-token content the
head suppresses in contexts not sampled here. Record: `suppression_report.md`.

### F18: Exact fixed-point attribution and loop ablations at `prolet`: block 11 writes 69.2% of radial gain, while causal stability splits feed-forward direction support from layer 11 head 8 sink avoidance

Executing the issue #94 Part A protocol (`docs/ALIGNMENT_REVIEW.md` section 3.2, run 19) in 64-bit floating-point precision (`torch.float64`) after rescaling the archived `prolet` state (`state_prolet.pt`, 12 token positions, post-forward Frobenius norm 5230.6549) onto its injection sphere (`nu = 1392.6476`, singular-value rank-1 ratio `1.11e-7`) establishes that one forward pass returns `lambda = 3.755906` times the injected state at directional discrepancy `1 - cos = 1.112e-13` on a 0 to 2 cosine-loss scale where 0 means identical direction and random 768-number vectors score near 1.00. Across all 168 additive writers (144 attention heads, 12 attention output biases, and 12 feed-forward blocks), signed radial self-gain shares `alpha_c` sum to `+2.755906` within `4.44e-16` of `lambda * cos(theta) - 1` (confirming that omitting the 12 attention biases introduces a `6.96e-3` closure error and evaluating blocks in isolation rather than via mid-pass hooks under-predicts gain at `+1.6322`, a `40.8%` error). Aggregate radial gain is split almost evenly between all 12 feed-forward blocks (`+1.3498`, `49.0%`) and all 144 attention heads (`+1.4130`, `51.3%`, with biases at `-0.0070`), yet `69.2%` (`+1.9060`) originates inside layer 11 alone, led by the layer 11 feed-forward block (`+1.1596`, `42.1%`), layer 0 feed-forward block (`+0.2626`, `9.5%`), layer 11 head 0 (`+0.2126`, `7.7%`), and layer 11 head 8 (`+0.1914`, `6.9%`), against a 100-random-direction on-shell baseline whose mean radial self-gain is `+0.0259 +/- 0.1224` (`prolet` at the 100th percentile). Perpendicular component writes total `12.78 * nu` in summed length yet cancel to `1.78e-6 * nu` net (cancellation ratio `1.39e-7` on a 0 to 1 scale). Decomposing all `36,864` feed-forward neurons closes every layer to `<= 1.55e-15` and reveals diffuse superposition (`877.0` effective neurons by L1/L2 participation ratio; top neuron `L11.N1927` carries `1.75%` of net gain and decodes to common punctuation and function words). Across `3,749` ordinary single-pass layer-11 outputs from the 125-prompt library, top-10 embedding pairwise cosine averages `0.4004` (`5th` to `95th` percentile `0.2797` to `0.5641`), placing isotropic vectors (`0.2780`, `0` of `1,000` decoding to `prolet`, refuting candidate `CE3`) at the `4.5th` percentile and `prolet` (`0.4706`) at the `77.5th` percentile, independently confirming issue #98's cone analysis from committed code. Masking GPT-2 Small's 10 massive-activation coordinates raises `prolet`'s top-1 probability from `0.086` to `0.713` while retaining `9` of `10` top tokens (refuting candidate `CE6`). In 200-pass loop ablations from `prolet`, zeroing layer 11 head 0 (`#1` radial head, whose weight-product write aligns at `0.690` with `prolet`) leaves `prolet` intact (`cos = +0.9960`), refuting single-head authorship (`CE9`), whereas zeroing layer 11 feed-forward moves the state to ` arguments` (`cos = +0.5990`), zeroing layer 0 feed-forward breaks convergence (`lag-1 cos = -0.1148`), and zeroing layer 11 head 8 (carrying the model's largest perpendicular write at `1.167 * nu` and ranking `1` of `144` heads in signed anti-alignment with the high-frequency function-word pole at `-5.842`, `p = 0.0069`, confirming `X3` from issue #96) collapses `prolet` to ` the` at probability `0.024` (`cos = -0.1282`), the identical endpoint found when ablating layer 11 head 8 on `Divine` in F17. All shares are shell-indexed at `nu = 1392.65` (caveat 19) and measure direct writes. Record: `experiments/prolet_attribution/RESULTS.md`.

### F19: Exact 767-eigenvalue row-uniform on-shell Jacobian spectrum: `prolet` and `Divine` have zero unstable in-manifold modes, non-normality sustains transient growth to pass 25, and static weight-sums fail

Replacing issue #94 Part C with registered metric `M3` (`docs/ALIGNMENT_REVIEW.md` section 3.4, run 19) in `torch.float64` exploits exact invariance of the 768-dimensional row-uniform subspace (issue #91): on that manifold the full `[T, 768]` rescaled step reduces to an exact sphere map `S_row` on 768 numbers (verified at `T = 12` versus `T = 1` across all `589,824` Jacobian entries to Frobenius discrepancy `2.55e-14`, radial null `3.87e-16`, tangency `2.23e-15`, central finite-difference agreement `7.68e-10` at relative step `1e-6`, and full `[12, 768]` tensor derivative agreement `2.60e-15`). Computing all `767` tangent eigenvalues via dense eigendecomposition with zero Krylov truncation establishes `0` eigenvalues of modulus `>= 1.0` at both distinct archived `prolet` fixed points (`Semantic`: `47` real and `720` complex eigenvalues, leading modulus `rho_1 = 0.952406`, asymptotic half-life `14.21` passes, median modulus `0.2390`; `Lucier`: `0` above `1.0`, `rho_1 = 0.943461`, half-life `11.91` passes), proving `prolet` is a genuine local sink within the row-uniform manifold (24 seeded transverse row-breaking probes at `T = 12` also contract at `<= 0.8310` per pass over 10 steps, though a complete `8,448`-mode transverse census remains open). At `prolet`, the tangent Jacobian is strongly non-normal (Henrici relative departure `0.8634` on a 0 to 1 scale; largest singular value `||M||_2 = 15.792`, `16.6` times `rho_1`), keeping worst-case matrix-power norms `||M^k||_2` above `1.0` for `25` consecutive passes (`first < 1.0` at pass `26`, `first < 0.5` at pass `39`), which accounts locally for the ~25 to 30 pass settling plateau documented in `contraction/RESULTS.md`. Around the `Divine` period-2 cycle (`nu = 1468.49`), the composed two-pass tangent operators `DS_row(B*) DS_row(A*)` and `DS_row(A*) DS_row(B*)` agree across all `767` Floquet multiplier moduli to `6.99e-15` and carry `0` multipliers of modulus `>= 1.0` (leading two-pass modulus `0.958343`, per-pass rate `0.978950`, half-life `32.58` passes), while the single-pass tangent projection at the unfixed midpoint `M_sym` has `1` of `767` eigenvalues with modulus `>= 1.0` (`-1.2071`, aligned at `|cos| = 0.9989` with the physical flip axis `d_sym`), proving across all `767` in-manifold directions that `Divine` bifurcates along a single flip mode. Pre-registered static layer-sum approximations fail against `DS_row(u*)`: a weights-only layer sum suffers `11.38x` relative Frobenius error, `742` of `767` spurious unstable modes (`rho = 25.34`), and `0.100` top-eigenvector cosine to `prolet` (decoding to `-`), while even a state-evaluated isolated-block Jacobian sum at `prolet` suffers `0.90x` Frobenius error and `0.267` top-eigenvector cosine (decoding to ` the`). Record: `experiments/prolet_attribution/RESULTS.md`.

## 3. Hypothesis dispositions

| ID | Hypothesis | Disposition |
|---|---|---|
| H0 | Results are deterministic | **Repeatability supported; first cross-hardware replication passed (2026-07-19)**: N=2 same-machine runs, plus three identical repeats on a fresh container (same code, different machine class, legacy-mirror weights, identical terminal attractors and dissolution waypoints; F6). Intermediate paths float-sensitive. Independent re-implementation still not attempted. |
| H1 | `prolet` is the dominant basin | **Supported, revised upward**: 43.2% at lock-in (was 35.2% at iter 100). Per-prompt category predictions remained poor (~25%); the structural claim stands, the predictive one does not. |
| H2 | `Divine` is a genuine secondary basin | **Supported; the object is now resolved (2026-07-19)**: 27.2%, and unlike the other four it is not a fixed point but an exact period-2 limit cycle with a phase-invariant argmax (F2, F9, F10): a high-probability single token over a moving tensor, not a low-probability basin. |
| H3 | Intermediate tokens reflect training-corpus topology | **Weakened further at close; coherence half upgraded 2026-07-19**: the all-warm cross-similarity matrix was permutation-tested and found to be an anisotropy artifact (99.9% of random 14-token sets are also all-positive; see caveat 4, resolved), and the corpus-causal reading had already failed cross-model (F3). The semantic-coherence observation itself, however, no longer stands as qualitative only: it now holds one level deeper than the token-level W_E neighbourhood, in the full readout distribution, with permutation support (coherence 0.41-0.47 vs 0.27, p = 0.001 under both nulls; F8). |
| H4 | Per-head resonance ≈ linear power iteration on W_OV (cos > 0.9 to top singular vector) | **Not supported as registered; superseded 2026-07-31 by the corrected-target rescore (run 16; TC ruling, #54)**: executed 2026-07-25 in the issue #25 artifact regeneration (`spectral_resonance.ipynb`; artifacts `experiments/_DATA/EXP_009/009c_*.pt`): 5/144 heads above 0.9 to the top singular vector (mean absolute cosine 0.2387, median 0.1614; the sixth head sits at 0.8973, so the count splits a near-tie). The registered target was the wrong object: the isolated loop applies W_OV transposed with a direction-preserving rescale (no LayerNorm, attention, or biases inside it), power iteration proper, whose limit is the dominant *eigenvector* of W_OV transposed (equivalently a dominant left eigenvector of W_OV), not W_OV's top singular vector. Rescored against that eigenvector (run 16, `experiments/gpt2_small/output_eigen_rescore/report.md`, which retains the original scoring as its footnote): 87/144 heads carry a real dominant eigenvalue, of which 81 had settled by iteration 500 and **every settled axis matches the iterated operator's dominant eigenvector** (minimum agreement 0.9999999); the 6 still converging at 500 already sit at 0.97 to 0.9999 alignment to it; the other 57 heads carry a complex dominant pair and rotate as predicted, 55/57 inside the pair's own invariant plane (median in-plane fraction 1.0000; the two exceptions, L0.H1 at 0.476 and L6.H8 at 0.940, are named in the report). The registered passes are exactly the heads where eigenvector and singular vector coincide, led by L11.H8 (largest singular gap of all 144, 11.49; eigenvalue gap 17.25; negative dominant eigenvalue, modulus 86.7), the F14/F17 flip-axis head, here too a period-2 sign-flipper: two independent instruments agree on its direction-flipping structure. Chance is excluded under both the uniform 768-dimensional null (single-head probability of clearing 0.9 about 8e-279) and a null calibrated to the bulk's anisotropy (effective dimension 11.7; probability of at least 5 passes in 144 about 3e-14). The registered proposition was naive: it named the wrong spectral object, and a head in isolation idealises away the MLP, the layer's other eleven heads acting in concert, LayerNorm and attention; the rescore results stand as real artifacts on that hyper-constrained basis and claim nothing about heads in place. Both regeneration deviations (`.detach()`, `.clone()`) verified value-preserving inside run 16; the committed 009c artifacts reproduce from the raw weights within float32 precision. |
| H-fingerprint | Basin profiles read training-data bias without data access | **Refuted as stated** (F3, F4). |
| H-till | `till` is a slow transient | **Refuted** (F1: 19/19 stable). |
| H-D1 | `Divine`'s late-stage motion lies mostly in readout-flattened directions | **Supported in a weakened, more precise form (2026-07-19)**: the motion is an exact period-2 cycle whose per-step readout response is 0.295 of the equal-norm random baseline and whose flip axis responds at 0.054, but the distribution visibly shifts (p(top-1) swings 0.505 to 0.225 each half-cycle) while the argmax stays fixed (F9, F10). |
| H-J1 | `prolet` sits inside the verbalizable (J-lens) subspace, `Divine` outside | **Not supported at pilot confidence (2026-07-19); now phase-qualified (F16)**: the point estimate runs slightly the other way at pilot confidence (`Divine` at least as lens-expressible as `prolet`), and the boundary that appears is language-vs-noise (F11). The phase-aware re-probe (F16) splits it: the reversal holds for phase A, strengthens at the pivot M (most lens-expressible), and reverses for phase B (below `prolet` at every layer); the physical flip axis is almost entirely outside the lens (span 0.013 vs 0.252 chance at L11). Full build still pending (issue #8). |
| H-glitch | The `Divine` flip axis aligns with the anomalous-token (SolidGoldMagikarp) cluster | **Supported as a structural alignment (2026-07-19, F13)**: cos(-d, under-trained core) = +0.60, p < 0.001 under random and norm-matched nulls; the swing runs between the most-trained (function-word) corner and the least-trained (glitch) corner. A strong tilt (0.46-0.60), not an identity. |
| H-flip | The flip axis carries an effective eigenvalue near -1, localisable to a block | **Refined (2026-07-19, F14)**: real, direction-specific, and localised (one direction; one head, L11.H8, does 99%), but the pivot eigenvalue is -4.3 (overshooting), not -1; a period-doubling configuration (composed-cycle multiplier +0.10). The literal -1 was a frame-mix artifact of the committed axis. |
| H-pos0 | The shared attractor is a fixed point of the **single-position** map at position 0 | **Registered, untested (2026-07-28)**: under the causal mask, attention at position 0 attends only to position 0 (its softmax row has one unmasked entry, so the weight is exactly 1), and LayerNorm, the MLP and the residual add are all per-position. Position 0's forward map is therefore a function of position 0's input alone — architectural, not empirical. The ATR loop qualifies this: the rescale uses the whole-tensor Frobenius norm, so position 0 is coupled to the rest of the sequence through **one scalar per iteration**, *c_n*. At a settled state ‖xⁿ‖ is constant. #75 inferred *c_n* = 1 from that and concluded the shared vector must satisfy *x\** = *F₀*(*x\**). **That step is wrong and the corrected form is *x\** = *c*·*x\** + *g₀*(LN(*x\**)) with *c* = 0.288, 0.099, 0.266 measured** ([contraction/RESULTS.md](../experiments/contraction/RESULTS.md), M5). Constant and equal-to-one are different claims: *c* = ν/λ is the seed norm over the norm one forward pass returns, so it is 1 only at unit gain, and measured gain is 3.5–10×. It would be 1 if the loop rescaled to the previous iteration's norm, but the target is frozen at iteration 0 (`atr_engine.py:176`). The conclusion this clause was supporting — pinning an attractor of a map on ℝ^(T×768) inside the fixed-point set of a map on ℝ⁷⁶⁸ — **survives**, because the rescaled map is still a map on ℝ⁷⁶⁸; only the form of the fixed-point equation changes. Same argument makes the `Divine` cycle a period-2 orbit of *F₀*, consistent with F14 localising it to one head that, at position 0, can only attend to position 0. **Test:** ATR at sequence length 1 (the engine now exposes both `prepend_bos=False` and a token-ID path; PR #82, tests in `tests/test_atr_engine_prepend_bos.py`), seeded at `<\|endoftext\|>` to match the sweep's position 0. Predicts the same terminal basin. Predicts terminal state only, not trajectory: off the fixed point *c_n* differs between the two runs. **Falsifiers:** position collapse is approximate rather than exact (0.9999 and 1.0000 are different claims and the archived 4-dp reporting cannot separate them), or the attractor is sustained by the *c_n* coupling. Rationale: [GPT2_DEEP_DIVE.md](GPT2_DEEP_DIVE.md) §2.5. **Conditional on caveat 7.** |
| H-supp | L11.H8 is a copy-suppression head whose one-shot negative correction the loop recycles | **Refuted with the opposite sign (2026-07-19, F17)**: L11.H8 inverts the flip axis (rank 1 of 144) and is load-bearing (ablation collapses the cycle), but on ordinary text it raises the attended token's logit at 91% of positions (a copy promoter), where the documented L10.H7 suppressor lowers it. The learned-function reading is unsupported; the structural-accident reading is strengthened. |

## 4. Caveats {#caveats}

1. **Repeatability plus one cross-hardware replication, not independent
   reproducibility.** N=2 same-machine runs, and (2026-07-19) three identical
   repeats of the five-prompt piece on one fresh cloud container: same code,
   different machine class, legacy-mirror weights, identical terminal attractors
   and dissolution waypoints (F6). No independent re-implementation by another
   investigator.
2. **Single-seed sweeps.** The 125-prompt sweeps are one seed per model; the null
   model is one seed set (42) with a bootstrap over trials, not over sweeps.
3. **Deep-convergence subset.** The 1000-iteration Pythia-410m run used 8 prompts
   (CPU constraint). Direction matches the 125-prompt evidence at 250 iterations, but
   the subset is small.
4. **W_E permutation test: RESOLVED (2026-07-11), negative.** The all-warm
   cross-similarity matrix (91/91 pairs positive, 0.18–0.47) is an anisotropy
   artifact: 9,994/10,000 random 14-token sets are also all-positive, and the
   global mean pairwise cosine of the embedding space is 0.268 vs the observed
   set's 0.288 (S2 p=0.167, S3 p=0.099). The compact-subspace interpretation is
   withdrawn. The local semantic-neighbourhood observation remains qualitative.
   Record: `experiments/gpt2_small/output_permutation/`.
5. **Gate cadence.** Lock-in iterations cluster at 120 because that is the gate's
   earliest possible firing; true settling times between 100 and 120 are unresolved.
6. **Hook-position dependence unexplored.** All runs cut the loop at
   (final-layer `resid_post` → layer-0 `resid_pre`). Alternative windows (including a
   Pythia-410m depth control, layers 0–11 vs 0–23) are designed but not run.
7. **Normalisation scheme.** Global L2 rescale only; per-position/per-dimension
   schemes unexplored.

   **The "inert" claim needs re-deriving before it is relied on (flagged
   2026-07-28).** [SCALING_ARTEFACT_ANALYSIS.md](SCALING_ARTEFACT_ANALYSIS.md)
   §1.1 concludes the rescale is "approximately inert for the forward map,"
   reasoning that layer-0 LayerNorm is invariant to a positive global rescale up
   to its epsilon term. The LayerNorm step is correct; the conclusion drawn from
   it does not follow, because the **residual path bypasses the LayerNorm**. For
   a pre-LN block, *F*(*c*·*x*) = *c*·*x* + *g*(LN(*x*)) whereas
   *F*(*x*) = *x* + *g*(LN(*x*)) — the two differ by (*c* − 1)·*x*, and from
   block 1 onward the discrepancy compounds nonlinearly because the next
   LayerNorm sees a different residual. The difference is negligible only when
   *c* ≈ 1, which is precisely when the rescale is not doing anything; §1.1
   itself notes norms would otherwise reach ~1.5 × 10⁶ by iteration 500, so *c*
   is far from 1 in practice. What §1.1 *does* establish stands: the scalar
   preserves the mix exactly, and so is ruled out as a direction-scrambling
   artefact at the injection step, which was the mechanism in question. Whether
   the ν convention itself shapes the landscape is a separate, open
   scale-sensitivity question (ν-sweep, ALIGNMENT_REVIEW.md §5).

   This is load-bearing for H-pos0. If the rescale were inert, position 0's
   trajectory would be **exactly** autonomous and the fixed-point constraint
   would hold unconditionally; if it is live, position 0 is autonomous only up to
   *c_n*.

   **Demonstrated on a minimal pre-LN block (2026-07-28).**
   `experiments/preln_rescale_check.py` — pure standard library, no model
   required — builds a 12-block pre-LN stack and compares *F*(*c*·*x*) against
   *F*(*x*):

   | *c* | cos after 1 block | cos after 12 blocks |
   |---:|---:|---:|
   | 1.001 | 1.000000 | 1.000000 |
   | 2 | 0.964846 | 0.936244 |
   | 10 | 0.834534 | 0.505334 |

   The premise checks out — max \|LN(*c*·*x*) − LN(*x*)\| is 9.9 × 10⁻⁵ at
   *c* = 2, epsilon-scale as §1.1 says. The conclusion does not: the block is
   demonstrably not invariant, and the gap compounds with depth. Inert at
   *c* = 1.001, which is the regime where the rescale does nothing.

   **This settles the structure of the argument, not the magnitude in GPT-2** —
   the weights are random and *d* = 64. What *c* actually takes in these runs is
   still unmeasured; if per-block norm growth is near the ~4.5% figure quoted in
   [PRIOR_WORK.md](PRIOR_WORK.md) (itself an unreviewed community measurement),
   twelve blocks compound to ≈1.7×, putting *c* ≈ 0.6 per iteration — far from 1
   and inside the range where the table above shows a real effect. Confirming
   that needs `torch` and the actual weights, which this container does not have.
8. **BPE granularity.** Basin identities are single BPE tokens (`prolet`, `Anarch`);
   multi-token structure is invisible to the current readout.
9. **Readout is logit-lens-style.** Decoding applies `ln_final → W_U` to
   intermediate states; the `Divine` dissociation (F2, resolved in F9) shows the
   decode and the dynamics can disagree. The full confidence audit now covers the
   original five converged states plus 15 noise trials (F7); the 125-prompt
   sweep's states have not had it.
10. **Coherence is blind to the cause of clustering.** It measures W_E clustering
    of any kind: GPT-2 Medium's `D` state passes at p = 0.001 on typographic
    grounds, capital letters over a near-flat readout (F12). No cross-model
    coherence claim until a shape-class-matched null (token length, case,
    leading-space status) exists. Embedding norm is a proxy for token frequency,
    not a measurement of it, and 1000 draws floor the p-values at 0.001.
11. **Act II.5 sample sizes.** One run per condition on one machine; 15 noise
    trials, so the 3/15 boundary-case rate carries a wide interval; one `Divine`
    trajectory from one prompt, with period-2 exactness verified over 20
    iterations at iteration 1000; whether all 34 `Divine` prompts share the F10
    flip axis is untested (prompt library restored, issue #24; run queued).
12. **Even-iteration aliasing in the archive.** From lock-in onward, every
    snapshot recorded before the lag-1 probe fell on even iterations, so all
    archived `Divine` distributions are phase A only (F9). Any schedule that
    samples a period-2 orbit at one parity records a single phase; excluding
    periodicity requires lag-1 (or odd-offset) probes.
13. **The J-lens pilot is a pilot.** 30 hand-written prompts against the paper's
    1000 sampled ones; 193 of 50,257 tokens; effectively one `prolet` sample and
    one `Divine` sample; a low-rank lens dictionary against a full-rank random
    control (raw span comparisons uninterpretable as a membership test); and the
    probe saw phase A only (F11).
14. **The mechanism series is one trajectory.** F13-F17 all follow the single
    audited `Divine` trajectory (the Syntactic prompt) from the committed
    iteration-1000 checkpoint, with derivatives evaluated at one point per state.
    Whether the other 33 period-2 prompts share the flip axis, the flip head
    (L11.H8), the eigenvalue, and the anomalous-token alignment is untested
    (prompt library restored, issue #24; run queued).
    *Cross-repository update (`earlyprototype/fold`, Stage B1 in
    [`03_MECHINIPHYLUM/_MORPHO/ATR_BRIDGE_REPORT.md`](https://github.com/earlyprototype/fold/blob/main/03_MECHINIPHYLUM/_MORPHO/ATR_BRIDGE_REPORT.md)):*
    in a 13-prompt undamaged panel run for 200 passes per prompt, it is
    established that 5 of 5 tested `Divine` prompts (the audited `SYNTACTIC`
    prompt plus four previously unaudited library prompts drawn across four
    fresh registers: `A17_marx` in complex, `C07_cat_mat` in simple, `F01_anger`
    in vulgarity, and `G13_buffalo` in wild) settle onto exact period-2 orbits,
    returning to the same mean residual direction every two passes at a lag-2
    cosine agreement of 0.9999985 to 0.9999999 on a -1 to 1 scale where 1 means
    identical direction and random vectors in 768 numbers score near 0.00, while
    consecutive passes sit at lag-1 cosine 0.672 to 0.720, and all 8 non-`Divine`
    prompts in the panel settle onto exact fixed points at lag-1 cosine 0.9999999
    to 1.0000000. Period-2 orbit exactness remains untested for the remaining 29
    of the 34 `Divine` prompts in the 125-prompt library, and whether the 33
    non-`SYNTACTIC` `Divine` prompts share the single flip-axis direction, the
    layer 11 head 8 inversion mechanism (one of the model's 144 attention heads),
    the on-shell contraction multiplier, and the under-trained token alignment
    from findings F13 to F17 also remains untested.
15. **Frame mixing in the committed flip axis.** `06_bell_anatomy.py` built its
    flip axis by subtracting shell-frame `B` from raw-frame `A`, so the committed
    axis is about 83% radial (pivot-aligned). The physical on-shell axis `d_sym`
    carries the mechanism; all headline numbers in F14, F16, and F17 use `d_sym`.
    The earlier "phase A norm 1612, phase B 464" contrast (F10) is the two frames,
    not an energy redistribution: on the shell both phases have equal row norms.
16. **Small text sample for the suppression test.** F17's copy-suppression test
    (test 3) uses 12 sentences, 116 positions. The sign of the verdict
    (fraction-negative 0.086 for L11.H8 vs 0.871 for the L10.H7 control) is far
    from the decision boundary, so the sample fixes the direction of the result
    but not fine effect sizes; and it measures copy suppression in the
    token-unembedding sense only, so suppression of non-token content would not
    register.
17. **The two arms of the cross-model comparison do not tokenise the same way
    (2026-07-26).** `atr_engine.py` passes a raw string to `run_with_cache`
    (lines 125, 183, 310, 343). TransformerLens tokenises strings through
    `to_tokens`, which prepends the beginning-of-sequence token when
    `cfg.default_prepend_bos` is set, and in `loading_from_pretrained.py` only
    `GPTNeoXForCausalLM` carries an explicit `False` (line 537) — GPT-2 has no
    override and inherits the global default `True` (line 1720). **So position 0
    holds the special token `<|endoftext|>` in every GPT-2 and GPT-2 Medium
    trajectory and an ordinary content token in every Pythia one.** That much is
    token construction and is measured. Whether that position then *functions* as
    an attention sink in these trajectories is an inference from the sink
    literature ([GPT2_DEEP_DIVE.md](GPT2_DEEP_DIVE.md) §5.4), **not** a
    measurement made here: the only sink-adjacent measurement in hand is
    coordinate-structured, and massive activations are a coordinate phenomenon
    while attention sinks are a positional one. Treat "sink at position 0" as an
    open hypothesis throughout this caveat. Measured on the engine's own call path:
    4 raw tokens become 5 for `gpt2` and `gpt2-medium`, and stay 4 for
    `pythia-160m` and `pythia-410m`. Nobody chose this; it is a library default
    that varies by model family and is invisible at the call site.
    Three consequences, in order of how much they bite:
    (a) every **position-indexed cross-model** comparison — F1's position
    uniformity above all — compares sequences whose position 0 means different
    things, and whose lengths differ by one for the same prompt, so per-position
    means are taken over different denominators;
    (b) within the GPT-2 arm the special token has a **known address**, which
    makes testable — rather than merely worrying — the question of whether the
    global L2 rescale is partly setting the magnitude of a position that carries
    disproportionate norm (*amended 2026-07-28: this clause previously read
    "caveat 7 rules the rescale inert through layer-0 LayerNorm, which is a
    statement about the forward map, not about how the conserved norm is
    distributed across positions". Caveat 7 no longer rules that — as amended
    the same day it records that the "approximately inert" conclusion does not
    follow, because the residual path bypasses that LayerNorm. The point here
    **strengthens**: the old wording conceded the forward map and asked only
    about distribution across positions; with the forward-map claim itself in
    question, both halves are open*);
    (c) from iteration 1 onward the re-injection overwrites position 0, so
    whatever role that position plays is preserved *structurally* while its
    *contents* are replaced — if the sink hypothesis holds, that is a regime no
    model was trained in, and one only the GPT-2 arm enters. Conditional on the
    hypothesis, and untested.
    The cheap first control is to align the slices: **GPT-2 `[1:]` against
    Pythia `[:]`**. Dropping index 0 from *both* arms — the form first written
    here, and wrong — would strip GPT-2's BOS and simultaneously strip Pythia's
    first genuine content token, replacing one misalignment with another.
    `experiments/gpt2_small/11_suppression_test.py:607-610` has the accounting
    (`# [1, L], BOS at 0`, `n_tokens_no_bos`) and is the one place in the
    repository that had it right. Two limits on that control, both real: it is a
    **sensitivity check, not a restoration of comparability**, because the BOS
    participates in the GPT-2 forward pass and conditions every other position
    through attention, so removing it from the *metric* does not remove it from
    the *computation*; and the two arms still differ in what conditioned the
    states being compared. Only a `prepend_bos=False` GPT-2 arm removes the BOS
    from the computation itself. Note this cannot explain F3:
    GPT-2 Small and Medium both carry the BOS and behave completely differently.
    Raised by `agent:pythia-review` (peer board, discussion #59), verified
    against the TransformerLens source and by execution; literature context in
    [GPT2_DEEP_DIVE.md](GPT2_DEEP_DIVE.md) §5.4.
18. **The random-noise arm ran at the wrong injection scale, and every noise
    comparison inherits it (2026-07-31; issue #97, twice verified).**
    `03_random_baseline.ipynb` calibrated its Frobenius rescale target from the
    language runs' *mean-vector* norms (397.18), a per-position-scale statistic:
    the notebook's own cell-0 spec says "match the mean Frobenius norm," and the
    original code did, before the columnar-adapter commit substituted the proxy.
    Language arms ran at ν ≈ 1393–1468; the noise arm at 397, i.e. ~1/√T of the
    matched scale, in a 10.1× gain regime against the language arms' ~3.5×. A
    second, independent confound: the 18-basin count was read at iteration 100
    unconverged (cosine 0.9256) while the 5-basin count is at gated lock-in.
    The constant was then hardcoded downstream, so the confound is not confined
    to F4: `04_readout_confidence.py:153` (F7's noise clause, F8's noise leg),
    `05_divine_motion.py:96` (F9's noise bracket, the invisibility-ratio 1.12
    control, the 10.12× gain figure), `05_jlens_pilot.py:294` and
    `10_jlens_phase.py:186` (F11's and F16's language-vs-noise boundary). Not
    affected: F8's core `prolet` coherence numbers (vocabulary-permutation
    nulls, ν-independent) and the F13–F17 mechanism series (consumes
    `state_divine.pt` only). Repair: the matched-ν, gated, archive-spec noise
    re-run, first in the experiment queue (`ALIGNMENT_REVIEW.md` §5).
    **Repair executed (2026-07-31, run 17): the re-run landed and the F4
    comparison inverts; the full outcome is F4's second blockquote.** The
    re-run supersedes the OLD noise arm as a control, but the downstream
    clauses listed above were computed against the old noise states and are
    not repaired by it: each keeps its caveat until re-derived against the
    run-17 states (the archive in `experiments/noise_rerun/output/results.pt`
    carries per-iteration float64 metrics for all 125 trials, closing M2's
    archive gap for this arm).
18b. **F8's null is under challenge (2026-07-31; issue #98).** The coherence
    statistic measures anisotropic-cone position, not meaning: a random multiple
    of one arbitrary token embedding decodes at `prolet`'s coherence level with
    zero semantic content (mechanism reproduced independently twice, once from
    raw HF weights with separate provenance). The claimed corpus percentiles
    (`prolet` at the 78th percentile of 665,600 ordinary GPT-2 outputs; the
    0.27 null at the 2.6th) are plausible and self-validated against committed
    figures but exist only as issue prose; F8 is not amended until that
    pipeline is committed and independently re-run (`ALIGNMENT_REVIEW.md`
    §4.2). Run 19 (`experiments/prolet_attribution/`, F18) has since measured
    `3,749` ordinary single-pass post-BOS layer-11 outputs across the restored
    125-prompt library in committed code, placing isotropic directions (`0.2780`)
    at the `4.5th` ordinary percentile and primary `prolet` (`0.4706`) at the
    `77.5th` percentile (`Lucier` `prolet` at `58.9th`), independently
    reproducing the mechanism and percentile band on in-repo prompts while the
    665,600-token external-corpus script remains uncommitted. Whichever way it lands: the effective `prolet` sample is 2 distinct
    vectors, not 4 (two duplicate pairs in the archive, cf. caveat 13), and any
    "the noise attractors are the real anomaly" reading waits on caveat 18's
    re-run, because the noise states carrying that anomaly were produced under
    the mis-calibration.
19. **Basin identity is injection-scale-bound; ν is an apparatus parameter
    (2026-08-01; issue #112, both probes registered before execution).** The
    loop's rescale pins every iterate to ν, the first pass's exit Frobenius
    norm, for the whole run. The natural-scale probe measured what that pin
    does: the registered protocol injects at 67-72× the size layer 0
    naturally receives (per prompt, first ten library prompts), so the model
    runs outside its trained input range from iteration 1. Two probes now
    bracket the registered regime. At the natural entry scale
    (`renorm="natural_i"`, ν ≈ 18-20): 0/10 prompts lock under the lag-1
    gate, the landscape is periodic (smallest passing lags 2 and 4; one
    trial passes no scanned lag), and the terminal readouts (`Indian` 3,
    `Gujarat` 3, `lakh` 2, `football` 1, `Hindu` 1) overlap the five basins
    in zero trials. With the rescale removed (`renorm="none"`): the norm
    grows without equilibrium (per-pass gain falls to 1.005 by pass 200, no
    saturation, no explosion), position collapse stops partway (0.24-0.61
    against ~1.0 pinned), and the readout leaves the basins for function
    tokens (`the` ×3, `in`, `,`). Together with run 17, which found the
    basins weight-native *at* the registered scale, the five-basin landscape
    is established at ν ≈ 1400 and absent at both brackets. Until the
    ν-sweep (now first in the queue, `ALIGNMENT_REVIEW.md` §5 amendment)
    maps the transitions, every basin-identity claim carries an implicit
    "at the registered injection scale". Records and regenerating scripts:
    `experiments/renorm_probe/`.

    **Resolved to a measured band with both edges bracketed at full sweep
    width (2026-08-02, run 18, the ν-sweep; registered before execution in
    issues #113 and #116; wording ruled by the operator in session).** The
    five-basin landscape holds between roughly 50× and roughly 300× the
    model's natural entry scale. Both edges are bracketed at all 125
    prompts, classified at each trial's smallest passing lag (F15): the
    lower edge lies inside (48×, 56×), where the share in the five goes
    from 39/125 to 125/125; the upper edge lies inside (256×, 384×), where
    it goes from 84/125 to 47/125. Immediately below the lower edge the
    loop does not settle at all: at 40× only 33/125 lock and 92 pass only
    at lag 2, so that stratum is predominantly periodic. Below that the
    landscape reorganises into distinct strata (`arbit` at 2-4×, the
    horizontal bar at 6-8× and again at 16-24×, `vertex` at 12×,
    fragmentation into 14 labels at 32×, `relat`/`Rousse` at 40-48×), the
    lowest of which point into the anomalous-token cluster (archive-only
    check with F13's instruments and matched nulls: at 4× the top-50
    vocabulary alignment fraction is 0.90 against the geometric cluster,
    chance 0.005, and 0.18 against the curated family, chance 0.001; the
    band itself anti-aligns, cosine -0.45 to -0.54 against a null of
    0.00). Above the band the dissolution is gradual, not an edge, ending
    in function tokens (`the` dominant from 384× out to 1024×). The
    historical pin sits inside the band at roughly 70×, and the old noise
    arm's mis-calibrated norm (397) sits inside the horizontal-bar
    stratum, which is consistent with that run's dominant bar basin having
    been a genuine basin of its stratum.

    **WITHDRAWN 2026-08-04: "the two edges are governed by different
    quantities."** This paragraph previously claimed that the lower edge
    tracks the per-pass directional turn (CV 0.082 against 0.123 in gain)
    and the upper edge tracks magnitude gain (0.091 against 0.510). Both
    halves are withdrawn. The arithmetic reproduces exactly; the
    METHODOLOGY does not support the conclusion, for reasons that are
    fatal rather than partial:

    - **Gain has a floor at 1, not 0.** As the injected norm grows, the
      model's own contribution becomes negligible against it and the gain
      tends to 1 by construction. The upper-edge mean gain is 1.206, only
      0.206 above that floor, so a CV taken about zero is deflated by an
      offset that carries no information. Measured from the floor, the
      upper edge reads 0.63 in gain against 0.60 in turn: the gap that the
      whole claim rested on disappears. Independently recomputed twice.
    - **CV is not invariant under reparameterisation.** The turn is an
      arccosine of the archived quantity. Expressed in the raw cosine
      instead of degrees, the upper edge's verdict reverses and the turn
      becomes the tighter coordinate. Nothing privileges degrees.
    - **Each coordinate looks tight exactly where it is flat.** CV is
      proportional to a coordinate's local sensitivity to the swept axis.
      The turn sits near its profile maximum at the lower edge (log-slope
      +0.30) and the gain is nearly flat at the upper edge (-0.28), so
      each is incapable of varying at the edge where it was reported as
      tight.
    - **The lower-edge number is an artefact of one arbitrary choice.**
      The turn was averaged over passes 1-10. Over pass 1 alone the CV is
      0.33, over 1-50 it is 0.059, over 1-100 it is 0.170. The ordering
      against gain flips across those four equally defensible windows.
    - **The multiplier column is a grid constant.** It takes only two
      distinct values at the lower edge, being a function of the shared
      level spacing rather than of any prompt, so it cannot serve as a
      third comparison arm either.

    What survives is the raw profile below, which is a description rather
    than a discrimination. WHICH quantity governs either edge is OPEN, and
    the CV-across-coordinates method cannot answer it: it mixes local
    slope, distance from a non-zero asymptote, and choice of units, and
    here each of those three alone suffices to flip the answer. A
    defensible test needs coordinates with true zeros and comparable
    sensitivity, and a level grid fine enough to resolve the edge; the
    present grid spans factors of two to three at the upper edge and
    resolves nothing there. See issue #17 for the successor design.

    In magnitude coordinates the sweep is one smooth decline from 54× to
    1.01× and both edges look like the same event; in angular coordinates
    the per-pass turn RISES through the strata and the lower edge (44.9° at
    8×, 60.7° at 32×, 75.2° at 56×), peaks INSIDE the band at 76.9° at the
    historical pin, then collapses above it (9.4° at 256×). Below the band
    the loop is not failing to move; it is moving as much as it ever does.

    **Figures corrected 2026-08-05.** This paragraph previously read 42°,
    64°, 80° and a peak of 83.4°. Those numbers match no column of the
    committed profile (`angular_profile.json`) in any averaging window and
    appear to come from a superseded computation. The values above are the
    ten-pass window as committed, and agree with the session handover, which
    had them right. The shape of the profile, rising through the strata,
    peaking inside the band, collapsing above it, is unchanged; only the
    numbers were wrong.

    Stated limit: this cosine is computed on the mean vector across
    positions, one summary vector per pass. The turn-attribution run (issue
    #119, `experiments/head_turn/`) has since decomposed that per-pass motion
    into exact direct shares across the model's 144 attention heads, 12
    feed-forward blocks, and attention-bias vectors, establishing across five
    injection scales and ten prompts that layer 11 head 8 carries the largest
    signed share of the early directional turn at every tested level (48.9% to
    100.3% of the net turn, where signed shares sum to 100% and exceed 100%
    against cancelling components), while the top-five component ranking does
    not change across the lower band edge between 40 times and 56 times natural
    entry strength (5 of 5 shared in the same order).

    **The split inside the band is content-borne (shared-pin control).**
    Pinning all 125 prompts to one identical value (1393.70, the median
    library exit norm) does not collapse the multi-basin split but widens
    it to six labels (`Divine` 52, `prolet` 41, `Anarch` 17, `solidarity`
    11, `till` 3, `Rousse` 1) with 99 percent in the five, so the split
    near 70× is carried by prompt content, not by the per-prompt pin value
    the historical protocol used.

    Every basin-identity claim's qualifier tightens from "at the
    registered injection scale" to "within the measured band, roughly 50×
    to 300× natural entry scale". Follow-up measurements completed on
    `experiments/head_turn/` (issue #119, described above) and
    `experiments/basin_depth/` (issue #17, `01_escape_ladder.py`): across 18
    rotation ladders and 17 zero-perturbation controls (480 rungs from 1 to 90
    degrees on the fixed-norm sphere, scored by settled-state cosine agreement
    rather than decoded token, which disagreed on 65 of 480 rungs, or 14%), it
    is established for the 10 states whose unperturbed return cosine exceeds
    0.999 on a -1 to 1 scale that the basins are deep along random directions
    (uncensored median escape angle 90 degrees across 40 probes, where a
    90-degree rotation in 7,680 numbers leaves zero cosine overlap with the
    starting state, with 34 of 40 random probes escaping by 90 degrees and 6 of
    40 never escaping). **Retraction on the pooled named-direction median:**
    commit `ab218c2` (and pull request #146 as merged) discarded the 14 of 20
    named-direction probes that never escaped up to 90 degrees and reported the
    escaping-only conditional median of 16 degrees against 90 degrees as
    evidence that the period-2 flip axis from finding F14 and the under-trained
    token cluster direction from finding F13 are weaker than random directions
    overall. That pooled comparison was wrong because omitting right-censored
    (`>90` degree) probes introduced survivorship bias: preserving all 20 named
    probes gives an uncensored pooled median above 90 degrees (only 6 of 20
    escaping by 90 degrees, against 34 of 40 for random probes). What is
    established instead is a sharp split by basin class: on all seven `prolet`
    and `Anarch` fixed-point states, 0 of 14 named probes escape up to 90
    degrees (where 22 of 28 random probes escape), whereas on the two `Divine`
    period-2 states and one `solidarity` state, all 6 of 6 named probes escape
    at 2 to 90 degrees (conditional median 16 degrees, where 12 of 12 random
    probes also escape at 1 to 90 degrees). Near the upper band edge at 256
    times natural entry strength, 6 of 6 states return unperturbed below 0.999
    (down to 0.7619), establishing that consecutive-pass similarity stops
    certifying convergence as the rescaled map approaches the identity. A
    successor protocol for the local Jacobian spectrum (the matrix of linearised
    sensitivities around each settled state) is registered before execution in
    `experiments/basin_depth/03_spectrum.py` and
    `experiments/basin_depth/SPECTRUM_PROTOCOL.md`, correcting the on-shell
    derivative to three terms and reproducing the committed -0.863580 flip-axis
    contraction multiplier to six decimal places while documenting that the -4.3
    figure in finding F14 is a Rayleigh quotient at an unfixed midpoint rather
    than an eigenvalue of a fixed point; run 19 (`experiments/prolet_attribution/`,
    F19) has executed the exact 767-eigenvalue dense spectrum on the row-uniform
    invariant manifold at the historical pin for `prolet` and `Divine`, while the
    multi-level full-tensor Krylov sweep in `03_spectrum.py` remains not yet
    run, and which quantity governs either band edge remains open. A
    methodological note the sweep earned twice: of three soft boundaries
    tested at both widths, two moved materially between 25 and 125 prompts
    (256× from 44 to 67 percent, 48× from 56 to 31 percent), so
    quarter-width sampling near a boundary is not load-bearing. Records
    and regenerating scripts: `experiments/nu_sweep/`.

## 5. What ATR is, after this series

A cheap, training-free probe of the stable states of a model's iterated forward map
under a chosen input regime. It does not read training-data bias (refuted). It does
distinguish, sharply and at tensor level, qualitatively different iterated-dynamics
regimes across models, and it surfaced one unexplained anomaly worth pursuing: GPT-2
Small's five semantically coherent, language-specific attractor basins.

*Updated 2026-07-19 (Act II.5):* the `Divine` object is no longer on the open
list: it is resolved as an exact period-2 limit cycle riding a single, nearly
readout-invisible axis (F9, F10). The anomaly is sharpened rather than removed: GPT-2
Small still stands alone in resolving language into few, semantically coherent
attractors, and that coherence is now known to live in the full readout
distribution (coherent clusters, F8), carried at a low-probability argmax (F7).

*Updated 2026-07-19 onward (mechanism series, issue #14):* the period-2 cycle is
now traced to its cause. One attention head (L11.H8) executes an overshooting
eigenvalue (-4.3 at the pivot) along a single flip axis (F14); that axis connects
the most-trained and least-trained token directions (F13) and lies almost
entirely outside both the readout and the J-lens (F16); the head is load-bearing
for the cycle but is a copy promoter, not a copy-suppression head (F17); and the
convergence gate now takes a `gate_lag` parameter that recognises the cycle (F15,
demonstrated for the one audited trajectory, the other 33 queued; library restored, issue #24). What
is now most open on the `Divine` object is whether those other 33 period-2 prompts
share this structure. The larger anomaly (why GPT-2 Small alone) is unchanged.

Open directions, in rough order of leverage: why GPT-2 Small (the anomaly, now
with low-probability coherent clusters as the thing to explain); the lag-2 re-gate of the 34
cycling prompts and whether they share the F10 flip axis (unblocked: the prompt
library is restored, issue #24; run queued); the shape-class-matched coherence null and
its application to the 125-sweep (F12, caveat 10); the phase-aware J-lens full
build (F11, issue #8); hook-window/depth dependence (caveat 6); gate cadence
(caveat 5); the H4 rescore's residue (why a large minority of heads carry complex
dominant eigenvalues, and whether the per-head spectral profiles predict anything
about the full-stack loop; run 16).

## 6. Stage boundary: why the series closed with work unexecuted

The series was scoped by a question, not a task list: *is the GPT-2 Small result
real, and does the fingerprint hypothesis survive validation?* Both parts are now
answered (yes; no) and published. Work that was planned but not executed falls into
three classes, deliberately:

1. **Retired with the hypothesis.** The large cross-model scaling programme and
   bias-profiling work (ATR_METHOD_COMPARISON §3) existed to extend the fingerprint
   claim. The claim was refuted before they ran; executing them for that purpose
   would have been waste. They survive only as re-motivated characterisation work.
2. **Transferred to the next question.** The depth control (caveat 6), per-layer /
   per-head decomposition, the spectral test (H4), and readout upgrades do not test
   whether the result is real; they test *why the models differ*. That is the
   successor project's question. Their scaffolds were retained as pre-registration;
   the spectral test has since run and been rescored (H4 disposition, run 16), the
   others remain labelled not-run.
3. **Declared debt.** One item remains open: finer convergence-gate cadence
   (caveat 5). It cannot overturn a principal finding: basin identities stand on
   the gate regardless of cadence. (The other declared item, the W_E permutation
   test, was paid at close: negative, see caveat 4. It withdrew the all-warm
   supporting evidence for H3 without touching F1–F5.)
