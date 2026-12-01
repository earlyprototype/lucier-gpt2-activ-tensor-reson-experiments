# Activation Tensor Resonance (ATR)

<p align="center">
  <img src="docs/assets/plates/atr_form.gif" width="260" alt="GPT-2 Small's internal state on one sentence, read as a three-dimensional surface, deforming as the loop feeds it back through the model"/>
</p>

<p align="center"><em>One sentence fed back through GPT-2 Small, the model's internal state read as a surface, reshaped by each pass of the loop.</em></p>

### *What remains of a language model's voice when you play it back into itself until the words are gone*

> **Status:** Complete as an experimental series (Stages 0–5, five models, null-model control). The full quantitative record lives in [FINDINGS.md](docs/FINDINGS.md)

Inspired by Alvin Lucier's iterative feedback composition *I Am Sitting in a Room*, this project applies an analogous operation to small open-weight language models. Where Lucier's process dissolved speech into a room's resonant frequencies through looped excitation, **Activation Tensor Resonance** dissolves semantic content into a model's stable states — and then asks what those states are made of.

NOTE: What started as a moment of curiosity turned up a rather unexpected result. This result posed a number of questions, some of which have been answered with further experiment and some left unexplained. The recent publication of Anthropic's [J-space paper](https://transformer-circuits.pub/2026/workspace/index.html) has created a new path to travel with some of these open questions, and is currently the focus of a further, separate investigation. (A reading primer for that paper, and its bridge to this project's open questions, lives in [JSPACE_PRIMER.md](docs/JSPACE_PRIMER.md).)

<p align="center">
  <img src="experiments/gpt2_small/output/convergence_matrix.png" alt="Cross-prompt convergence matrix — 125 prompts, block structure showing distinct attractor basins in GPT-2 Small" width="800"/>
</p>

<p align="center"><em>GPT-2 Small: 125 prompts × cosine similarity after iteration. The block structure is five attractor basins.</em></p>

---

## Findings - Overview

*A summary of the main results. Full details and caveats are in [FINDINGS.md](docs/FINDINGS.md).*

- GPT-2 Small resolves 125 language prompts into **five attractor basins**, classified at convergence: `prolet` 43.2%, `Divine` 27.2%, `till` 15.2%, `Anarch` 13.6%, `solidarity` 0.8% — four of the five semantically coherent in embedding space (the statistical form of that coherence claim is under re-examination: [FINDINGS.md caveat 18b](docs/FINDINGS.md#caveats), issue #98).
- The founding hypothesis — basins as a **thematic fingerprint of the training corpus**, readable from any model — was **refuted by its own validation programme**: GPT-2 Medium, trained on the *same* corpus, collapses every prompt to the single token `D`; Pythia-160m funnels into `questioned`; Pythia-410m never consolidates at all.
- A null control at first appeared to relocate the basins: pure noise produced **18 non-semantic attractors, observed at iteration 100**, with no overlap with the real five, suggesting the basins belong to the *language-driven regime* rather than the weights. That run was confounded (wrong injection norm, counted before convergence; [caveat 18](docs/FINDINGS.md#caveats), issue #97), and the corrected re-run (2026-07-31, run 17) **inverts it**: at matched injection scale and gated convergence, noise reproduces **the language arm's own basins**. The 90 trials that settle fully split over 7 basins, four of them among the real five with `prolet` dominant as in the language arm; the 35 period-2 trials add `Divine` itself, and over all 125 trials, each classified at its smallest passing lag, 97 (77.6%) land in the language arm's five. At this injection scale the basins belong to the weights; what other scales show is the registered ν-sweep's question ([FINDINGS.md](docs/FINDINGS.md) F4).
- The 34 prompts that never pass the lag-1 convergence gate are exactly the 34 `Divine` prompts. The one audited trajectory is resolved as an exact **period-2 limit cycle**: the tensor alternates between two states forever while the decoded word never changes, and a lag-2 gate classifies it as converged; whether the other 33 share the cycle is queued ([FINDINGS.md](docs/FINDINGS.md), F9, F15, caveat 14).
- Reverse-engineering the `prolet` fixed point directly in 64-bit precision (run 19, [FINDINGS.md](docs/FINDINGS.md) F18 and F19; [`experiments/prolet_attribution/RESULTS.md`](experiments/prolet_attribution/RESULTS.md)) shows that `69.2%` of the `+2.7559` per-pass radial self-gain is written inside layer 11 (led by layer 11's feed-forward block at `+1.160`), that causal stability requires both the feed-forward blocks and layer 11 head 8's anti-frequency repulsion from `' the'`, and that all `767` in-manifold tangent eigenvalues at both `prolet` and `Divine` lie strictly inside the unit circle (`0` unstable directions, leading modulus `0.9524` at `prolet` with `25` passes of non-normal transient amplification).
- What survives the refutation: a cheap, training-free **probe of iterated-dynamics regimes** that cleanly separates four models into four qualitatively different landscapes, and one open anomaly, now sharpened: *why GPT-2 Small alone sends most language prompts to a single, input-independent internal state.*

---

## The Inspiration

<p align="center">
  <img src="docs/assets/lucier_room.png" alt="A sparse room with a reel-to-reel tape recorder and microphone — evoking Alvin Lucier's experimental setup" width="600"/>
</p>

In 1969, composer [**Alvin Lucier**](https://en.wikipedia.org/wiki/Alvin_Lucier) created [***I Am Sitting in a Room***](https://en.wikipedia.org/wiki/I_Am_Sitting_in_a_Room) — a process piece where he recorded himself speaking, played the recording back into the room, re-recorded the result, and repeated. With each iteration, the speech dissolved into the room's resonant frequencies. The words vanished. The architecture spoke.

> *"I am sitting in a room different from the one you are in now. I am recording the sound of my speaking voice..."*

🎬 [**Watch the original performance**](https://www.youtube.com/watch?v=v9XJWBZBzq4) — Lucier's sound check and performance of the piece.

---

## How ATR Works

1. Feed a prompt into the model
2. Extract the **entire internal activation tensor** across all token positions from the final layer's output
3. L2-rescale it to the initial energy (the room's friction)
4. Re-inject it as the input to the next forward pass, overwriting the token embeddings
5. Repeat until the state stops moving
6. Listen to what remains

```
Prompt → Tokenise → Embed → [Layer 0 ... Layer N] → Extract residual tensor
                      ↑                                        |
                      └──────── Normalise & Re-inject ─────────┘
```

This is a nonlinear analogue of power iteration: where the classical version converges to the dominant eigenvector of a linear operator, ATR converges to fixed points of the full transformer forward map. The correspondence with Lucier's acoustic process — and exactly where it breaks — is worked through in [ISOMORPHISM.md](docs/ISOMORPHISM.md). The formal specification is in [TECHNICAL.md](docs/TECHNICAL.md); the accessible version is [UNDERSTANDING.md](docs/UNDERSTANDING.md).

---

## Act I — The Dissolution

*The Body without Organs is a Marxist [?]*

Five prompts were chosen for their diversity: a question, a fact, a nursery-grammar sentence, nonsense, a command.

📓 [`lucier_total_resonance.ipynb`](experiments/gpt2_small/lucier_total_resonance.ipynb)

Each prompt was played into the room and left there: 500 passes through the ATR loop, the full activation tensor extracted, rescaled and re-injected after every forward pass, with the nearest vocabulary tokens decoded at each step to hear what the model was saying. The traces below are those decoded readouts.

Words drain and dissolve. First connection goes, then meaning, then grammar. A littering of acronyms, chemical symbols, punctuation and broken slang settles toward a final form: a fragmented word, endlessly repeated. Four of the five prompts followed an almost identical descent into the same resting place — the BPE subword `prolet`. A fragment. A suggestion.

```
[iter 2] ash → [5] Canad → [10] Ag → [20] FT → [50] capit → [100] injustice → [250] Rousse → [500] prolet
```

**Geography** [Canad(a)] → **Finance** [Ag, FT] → **Political philosophy** [injustice, Rousse(au), prolet(ariat)]

What's going on here? These initially nonsensical outputs seem related, and somewhat familiar.

After completing this first experiment and observing the results, I had to know what the original training data was. To say I was gobsmacked to learn that GPT-2 Small was trained exclusively on WebText — 40GB of text scraped from Reddit-curated outbound links, circa 2018 [(Radford et al., 2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), would be quite the understatement.

The fifth prompt — *"The cat sat on the mat and then the"* — followed the same early descent, then left the path at iteration 20 and settled somewhere else entirely: `Divine`.

But five hand-picked prompts converging is an anecdote, and an easy one to distrust: perhaps the selection, not the model, chose the destination. So the experiment was scaled up. A library of **125 prompts** was generated across seven registers (simple, narrative, complex, chemical, acronyms, vulgarity, wild) and swept through the same loop, taking the choice of starting point out of any one person's hands.

At scale, the pattern holds: the model's languagespace collapses into **five basins**, classified at convergence (not at an arbitrary stopping time; see the [gated re-sweep](docs/FINDINGS.md#run-5)):

| Basin | Share at convergence | Semantic neighbourhood (W_E) |
|:---|:---:|:---|
| **`prolet`** | 43.2% | political philosophy — *bourgeoisie, capitalists, revolutionaries* |
| **`Divine`** | 27.2% | theology — *Sacred, God, celestial* |
| **`till`** | 15.2% | temporal / functional (the outlier) |
| **`Anarch`** | 13.6% | political philosophy — *Marx, Trotsky, Bolshevik* |
| **`solidarity`** | 0.8% | collective action — *sympathy, activism, comrades* |

![Sentence dissolution — five prompts dissolving into their attractors](docs/assets/dissolution1.png)

![3D PCA trajectory of semantic dissolution](docs/assets/topology.png)

For one long spring, this looked like a discovery about training data: iterate any model, and its corpus's thematic centre of mass rises out of the weights like a room tone. That was the working hypothesis.

Then we asked the other rooms to sing.

---

## Act II — The Other Rooms

The same operation, four models, 125 prompts each:

| Model | Trained on | What remains |
|:---|:---|:---|
| **GPT-2 Small** (124M) | WebText (Reddit 2018) | five semantic basins — `prolet`, `Divine`, `Anarch`, `till`, `solidarity` |
| **GPT-2 Medium** (345M) | *the same corpus* | one basin. Every prompt, the letter **`D`**. Locked by iteration 10. |
| **Pythia-160m** | The Pile | one basin — `questioned` (94%) |
| **Pythia-410m** | The Pile | no consolidation. 1000 iterations, still moving. Fragments and punctuation. |

| | |
|:---:|:---:|
| ![GPT-2 Medium convergence matrix](experiments/gpt2_medium/output/convergence_matrix.png) | ![Pythia-160m convergence matrix](experiments/pythia_160m/output/convergence_matrix.png) |
| *GPT-2 Medium: one block. Everything is `D`.* | *Pythia-160m: one block. Everything is `questioned`.* |
| ![Pythia-410m convergence matrix](experiments/pythia_410m/output/convergence_matrix.png) | ![GPT-2 Small convergence matrix](experiments/gpt2_small/output/convergence_matrix.png) |
| *Pythia-410m: no blocks. The room never settles.* | *GPT-2 Small: five blocks. The anomaly.* |

The fingerprint hypothesis does not survive this table. GPT-2 Medium heard the same Reddit as GPT-2 Small; its body without organs just says `D`.

And a control that should unsettle any remaining certainty: iterate **pure noise** — no prompt at all — through GPT-2 Small. The initial count recorded *eighteen* scattered punctuation basins at iteration 100, none of them the five, and on that count real language seemed to funnel into fewer, semantic attractors than noise. That count did not survive its own audit. The control had run at roughly a third of the intended injection scale and was tallied before it had settled ([FINDINGS.md caveat 18](docs/FINDINGS.md#caveats), issue #97), and the corrected re-run (2026-07-31, run 17: each noise tensor matched to a real prompt's exact length and starting norm, counted only at convergence) says the opposite: the trials that settle fully converge into **seven** basins, and four of them are the language arm's own five, with `prolet` dominant in both arms and the eighteen punctuation basins gone. The trials that never settle ring with a two-beat oscillation like `Divine`'s, and read at that two-beat, five of them *are* `Divine`: all five of the language arm's basins come back under pure noise, and 97 of the 125 trials land in them. At this injection scale, the room sings largely the same notes whether or not a voice has been in it; the basins belong to the weights ([FINDINGS.md](docs/FINDINGS.md) F4). What a voice contributes at other scales is now the registered follow-up question.

That follow-up ran (2026-08-02, run 18: the ν-sweep, 1,425 trials across twenty-one playback levels). Turn the level and the answer arrives in strata: the five notes exist only in a band, from about fifty to about three hundred times the loudness the room naturally receives, and the level our recordings always used sits inside it. Played quieter, the room does not go silent; it steps through entirely different words, one per stratum (`arbit`, then a bar of punctuation, then `vertex`, then a splintering into fourteen), and the quietest strata point into the model's least-trained corner of the vocabulary, the same anomalous-token cluster the flip axis found. Just below the band it stops settling altogether and oscillates. Played louder, the sound thins into `the` and full stops.

The two ends of that band do not look alike. Above it, each pass changes the tensor less and less, until the loop is merely copying. Below it the loop is not quiet at all: measured as the angle the state swings on each pass, it is turning harder as the band approaches, close to a right angle every time round, and the band is exactly where that swinging peaks. Whatever shuts the five notes off from below, it is not stillness. What does shut it off, we cannot yet say. An attempt to show that each end of the band is set by a different property of the gain did not survive its own audit and has been withdrawn; the description above stands, the explanation is still open ([FINDINGS.md caveat 19](docs/FINDINGS.md#caveats)).

One more image from the far side of the study. The 34 prompts that never pass the lag-1 convergence gate are exactly the 34 `Divine` prompts: a tensor caught in an exact two-step oscillation, decoding to the same word in both phases forever. Not a room that will not settle: a room ringing between two configurations, saying *Divine, Divine, Divine*. (Resolved in [FINDINGS.md](docs/FINDINGS.md) F9; the re-gate that recognises the cycle is F15.)

The full record of Acts I and II — every run, every number, every hypothesis disposition including the refuted ones — is in [FINDINGS.md](docs/FINDINGS.md).

---

## What This Is Now

ATR never set out to be a technique at all. It began as a thought experiment, an homage to Lucier carried out on a language model to see what would happen, and only earned its name once the results demanded one. The bias-audit reading arrived later, as a working hypothesis the first results seemed to insist on, and it was that hypothesis, not the project, that got refuted: the cross-model evidence killed the general fingerprint claim, and the null model first appeared to relocate the basins from "the weights" to "the language-driven regime of the weights", a relocation the corrected 2026-07-31 re-run then reversed (at matched injection scale, noise lands in the language arm's own basins, all five reappearing; F4). What the operation actually turned out to measure is stranger and, we think, more interesting:

- **A cheap dynamical probe.** No labelled data, no training, seconds-to-minutes per run on consumer hardware. It answers: *what are the stable states of this model's iterated forward map, and how do they depend on where you start?*
- **A regime detector.** Four models produced four qualitatively different landscapes — few-semantic-basins / single-funnel / single-funnel / no-consolidation. The differences are intrinsic to the models (tensor-level, not decoding artefacts — see [SCALING_ARTEFACT_ANALYSIS.md](docs/SCALING_ARTEFACT_ANALYSIS.md)).
- **An open question with teeth.** Why does GPT-2 Small — alone in this set — resolve language into a small set of semantically coherent attractors? That question is where this project goes next.

Placed against the latent-reasoning literature, where feeding hidden states back into a model is a technique for reasoning (the July 2025 survey by Zhu et al., arXiv 2507.06203, and the taxonomy entry in [PRIOR_WORK.md](docs/PRIOR_WORK.md)), ATR is that literature's loop with every control removed: no fresh input on any pass, no carried state, no training, and a stop rule that waits for a fixed point. The survey names this regime once, as "self-iteration in the absence of input tokens", and records no evidence for it. This repository is a dynamical-systems study of exactly that regime on a frozen model. Where the looped-model literature treats an input-independent fixed point as a failure mode to engineer away, and calls it latent collapse, ATR measures it: at this apparatus's injection scale the settled state carries no information about the prompt, and the questions the record pursues are how the model gets there and what holds it in place.

---

## Data is Beautiful

*Four visualisations, all drawn from data already committed in this repository. Each is a live, interactive page on the project site, published straight from this repository, and each page rebuilds deterministically with `python3 docs/plates/build_plates.py`. The links stay available for as long as the repository keeps its name and its Pages deployment stays enabled.*

### Five Sentences Becoming One Shape

<p align="center">
  <img src="docs/assets/plates/bodies_frieze.png" alt="Five sentences rendered as five deforming three-dimensional bodies, converging toward one shape" width="800"/>
</p>

Five unrelated sentences, each fed back through the same model sixty times, drawn as five three-dimensional shapes. Each shape is plotted directly from the model's internal state, nothing is hand-drawn, so as the states converge the shapes do too. In GPT-2 Medium the five become nearly identical by the final passes: mean separation falls from 0.043 to 0.0002 on a scale where 0 means two states point the same way and 2 means opposite ways; GPT-2 Small halves its separation, 0.16 to 0.08. Convergence stops being a statistic; it can be watched. **[Open the live 3D piece](https://earlyprototype.github.io/lucier-gpt2-activ-tensor-reson-experiments/docs/plates/iv_bodies.html)**: all four models selectable, the shapes turning and deforming in real time.

### 144 Attention Heads at a Glance

<p align="center">
  <img src="docs/assets/plates/head_spectra_grid.png" alt="All 144 attention heads of GPT-2 Small drawn as specimen outlines from their singular spectra, arranged 12 layers by 12 heads" width="700"/>
</p>

All 144 attention heads in GPT-2 Small, arranged 12 layers by 12 heads. Each outline is drawn from that head's singular spectrum, the numbers describing how strongly it stretches its input in each direction. A table of 144 spectra is unreadable; as a grid of shapes, the odd one out is obvious. The closed round form in the bottom row is layer 11 head 8, the same head this project had already flagged twice by other measurements. Clicking any specimen enlarges it with its numbers. [Open the interactive plate](https://earlyprototype.github.io/lucier-gpt2-activ-tensor-reson-experiments/docs/plates/v_specimens.html).

### Six Arms Settling, Word by Word

<p align="center">
  <img src="docs/assets/plates/dissolving_river.png" alt="Alluvial flow of every word a run passes through on the way to settling, one strand per word, for GPT-2 Small" width="800"/>
</p>

Every archived word the runs pass through on the way to settling. Time runs left to right, one strand per word, and a strand's thickness is how many runs are saying that word. Six arms of 8 to 70 runs each share the interactive page: five model arms plus a pure-noise control. The flow shows *how* the narrowing happens, not just where it ends: GPT-2 Small braids down to five words, GPT-2 Medium funnels 52 into one, Pythia-410M never settles, and even the noise control collapses, which is why collapse on its own proves nothing. [Open the interactive plate](https://earlyprototype.github.io/lucier-gpt2-activ-tensor-reson-experiments/docs/plates/vi_river.html).

### Where Every Run Ended

<p align="center">
  <img src="docs/assets/plates/room_pointcloud.png" alt="Every settled state of the sweep as a point cloud on white, 1,425 runs across 21 loudness settings, the five basins in colour and everything else grey" width="800"/>
</p>

Every one of the sweep's 1,425 runs as a single point, placed where it came to rest: the five basins in colour, everything that ended elsewhere in grey. The cloud is 768 dimensions reduced to three by principal components, with the variance retained (94.7 per cent) printed on the page. Two companion plates on the same page show the settling itself as traces across four architectures, and the whole sweep as one curve in loudness, growth and turn. The five-basin finding stops being a table: the basins are coloured clusters in the cloud, and the cloud can be dragged and zoomed to look around them. [Open the interactive plates](https://earlyprototype.github.io/lucier-gpt2-activ-tensor-reson-experiments/docs/plates/i-iii_room.html).

---

## Repository Structure

```
├── README.md                        ← the piece (you are here)
├── atr_engine.py                    ← core ATR engine (hooks, metrics, gated runs)
├── prompt_library.py                ← 125 prompts across 7 categories
├── requirements.txt
│
├── experiments/
│   ├── RESULTS_SUMMARY.md           ← run-by-run record of the validation series
│   ├── gpt2_small/                  ← original 5-prompt piece, 125-prompt sweep,
│   │                                   reproducibility gate, gated re-sweep,
│   │                                   random-noise null model, spectral test + rescore
│   ├── gpt2_medium/                 ← 125-prompt sweep (→ `D`)
│   ├── pythia_160m/                 ← 125-prompt sweep (→ `questioned`)
│   ├── pythia_410m/                 ← 125-prompt sweep + 1000-iter deep run
│   ├── cos_sim_diagnostic.ipynb     ← tensor-level convergence across models
│   └── readout_guardrails.ipynb     ← readout confidence metrics (margin, entropy)
│
└── docs/
    ├── FINDINGS.md                  ← ⭐ the canonical record: results, hypotheses, caveats
    ├── TECHNICAL.md                 ← formal method specification
    ├── UNDERSTANDING.md             ← accessible mechanism explanation
    ├── MATH_PRIMER.md               ← the maths from scratch, tied to this repo
    ├── GPT2_DEEP_DIVE.md            ← the model itself: history, exact structure, versions,
    │                                   and the mechanistic-interpretability literature summarised
    ├── PRIOR_WORK.md                ← ATR against the published record, finding by finding
    ├── JSPACE_PRIMER.md             ← reading companion for Anthropic's J-space paper
    ├── JSPACE_READING_GUIDE.md      ← page-keyed map of the 133-page paper PDF
    ├── ISOMORPHISM.md               ← Lucier ↔ transformer correspondence
    ├── SCALING_ARTEFACT_ANALYSIS.md ← artefact-vs-intrinsic attribution
    ├── PYTHIA_INTERPRETABILITY_REVIEW.md ← the Pythia suite: structure, versions, MI literature
    ├── VALIDATION_PLAN.md           ← the pre-registered validation design (historical)
    ├── ATR_METHOD_COMPARISON.md     ← ATR in the interpretability landscape
    ├── JOURNEY_MAP.md               ← project timeline, discoveries, glossary
    ├── graph/                       ← the interactive graphs and the Threads view (see below)
    └── sessions/                    ← AI-assisted review session records
```

## The Knowledge Graph

Everything above is linear, and the study is not. `docs/graph/` holds three interactive
graphs that draw what the prose can only list: an *evidence* graph, in which every hypothesis,
finding and run is a node and the arrows between them are the actual epistemic relations — so
that the founding hypothesis appears as what it is, a red node with two independent refutations
converging on it and nothing leading out; a *dissolution* graph, which draws the descent itself,
prompts on the left and terminal basins on the right; and an *isomorphism* graph, which sets
Lucier's apparatus against the transformer's and marks the five places the analogy stops holding.
The selector carries a fourth entry, *Threads*, which is not a fourth graph but the evidence
graph re-coloured — readiness in place of epistemic status, arrived at by reading the graph
against the working tree. It answers a different question: not whether a claim is true but
whether it can move, and what moving it would cost. Two things surfaced there that prose keeps
hidden. The first was a claim the record had fallen behind on: H4, whose notebook had been run
and whose result went unwritten until the 2026-07-31 ruling in issue #54 settled the
disposition. The second is a blocker gating several separate threads at once, drawn as
one hub with an arm to each rather than as sentences eight findings apart.
Serve the repository root and open `docs/graph/viewer.html`, or read
[docs/graph/README.md](docs/graph/README.md) first.

## Notebooks — Quick Reference

| Notebook | Purpose | Status |
|:---|:---|:---:|
| [`lucier_total_resonance.ipynb`](experiments/gpt2_small/lucier_total_resonance.ipynb) | The original piece (5 prompts, 500 iterations) | ✅ run |
| [`00_reproducibility_gate.ipynb`](experiments/gpt2_small/00_reproducibility_gate.ipynb) | Same-machine repeatability check | ✅ run |
| [`01_attractor_dominance.ipynb`](experiments/gpt2_small/01_attractor_dominance.ipynb) | 125-prompt landscape (per model dir ×4) | ✅ run |
| [`gated_resweep.py`](experiments/gpt2_small/gated_resweep.py) | Convergence-gated basin classification | ✅ run |
| [`03_random_baseline.ipynb`](experiments/gpt2_small/03_random_baseline.ipynb) | Null model — noise instead of prompts | ✅ run |
| [`04_readout_confidence.py`](experiments/gpt2_small/04_readout_confidence.py) | Full-distribution audit of converged states ([report](experiments/gpt2_small/output_confidence/confidence_report.md)) | ✅ run |
| [`01b_deep_convergence.ipynb`](experiments/pythia_410m/01b_deep_convergence.ipynb) | Pythia-410m to 1000 iterations | ✅ run |
| [`cos_sim_diagnostic.ipynb`](experiments/cos_sim_diagnostic.ipynb) | Cross-model tensor convergence | ✅ run |
| [`readout_guardrails.ipynb`](experiments/readout_guardrails.ipynb) | Readout confidence audit (single-prompt demo) | ✅ run |
| [`spectral_resonance.ipynb`](experiments/gpt2_small/spectral_resonance.ipynb) | SVD-predicted per-head resonance (H4); superseded by the eigenvector rescore ([report](experiments/gpt2_small/output_eigen_rescore/report.md)) | ✅ run |

## Running It Yourself

Everything here was built to be re-run. The experiments live in Jupyter notebooks deliberately: each one is meant to be read top to bottom as a guided walk through the method, with the code, the commentary and the outputs interleaved, so following along is itself a way of learning how the operation works. Reproduction is the point, not an afterthought.

```bash
pip install -r requirements.txt
python download_models.py   # optional: pre-cache the three comparison models
```

GPT-2 Small downloads automatically the first time a notebook runs. All four models are small (124M to 410M parameters), so any single experiment finishes in minutes on a consumer GPU; CPU works too, just more slowly.

A suggested listening order:

1. [`lucier_total_resonance.ipynb`](experiments/gpt2_small/lucier_total_resonance.ipynb): the original piece. Five prompts, 500 iterations. Start here.
2. [`00_reproducibility_gate.ipynb`](experiments/gpt2_small/00_reproducibility_gate.ipynb): does your machine reproduce the published terminal tokens?
3. [`01_attractor_dominance.ipynb`](experiments/gpt2_small/01_attractor_dominance.ipynb): the 125-prompt sweep. Repeat in each model directory for the cross-model comparison.
4. [`03_random_baseline.ipynb`](experiments/gpt2_small/03_random_baseline.ipynb): the null model. Noise instead of language.
5. [`cos_sim_diagnostic.ipynb`](experiments/cos_sim_diagnostic.ipynb) and [`readout_guardrails.ipynb`](experiments/readout_guardrails.ipynb): the measurement checks behind the claims.

> **Note on `prompt_library.py`:** the 125-prompt sweep notebooks (`01_*`), `gated_resweep.py` and the Pythia-410m deep run import `prompt_library.py`. The file is a provenance-flagged reconstruction (issue #24): all 125 prompts were recovered verbatim from committed records — the original file's deleted git blob and the `dissolution_sentences.md` dissolution record, which agree byte-for-byte — so every entry is flagged `original` and there are zero `reconstructed-new` prompts. Because the library is a faithful full restoration of the exact original 125, a sweep run against it is a genuine reproduction of the published Stage 1 basin-share table. Each prompt carries its provenance flag in the module's `PROVENANCE` dict; if any entry were ever replaced with a re-authored (`reconstructed-new`) prompt, a sweep including it would be a *new experiment*, not a reproduction, and downstream reporting inherits the flags to say so.

## Citing This Work

If this project is useful in your research or writing, please cite it:

```bibtex
@misc{conaty2026atr,
  author       = {Conaty, Thom},
  title        = {Activation Tensor Resonance: Attractor Basins in Small
                  Language Models via Iterative Activation Re-injection},
  year         = {2026},
  howpublished = {\url{https://github.com/earlyprototype/lucier-gpt2-activ-tensor-reson-experiments}},
  note         = {Experimental series, Stages 0--5: GPT-2 Small/Medium,
                  Pythia-160m/410m, null-model control}
}
```

## Caveats

The honest list — sample sizes, pending statistics, what "reproducible" does and doesn't mean here — is maintained in one place: [FINDINGS.md § Caveats](docs/FINDINGS.md#caveats). Headline items: single-seed sweeps, N=2 same-machine repeatability, the deep-convergence run used an 8-prompt subset, the W_E permutation test resolved **negative** (the all-warm matrix is an anisotropy artifact; caveat 4), and the random-noise control is confounded pending a corrected re-run (caveat 18).

## References

- Radford, A., Wu, J., et al. (2019). *Language Models are Unsupervised Multitask Learners.* OpenAI. [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- Biderman, S., et al. (2023). *Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling.* [arXiv:2304.01373](https://arxiv.org/abs/2304.01373)
- Lucier, A. (1969). [*I Am Sitting in a Room.*](https://en.wikipedia.org/wiki/I_Am_Sitting_in_a_Room) Lovely Music. [YouTube performance](https://www.youtube.com/watch?v=v9XJWBZBzq4)
- Nanda, N. & Bloom, J. (2022). [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)
- Anthropic (2026). *Verbalizable Representations Form a Global Workspace in Language Models.* [Paper](https://transformer-circuits.pub/2026/workspace/index.html) · [Announcement](https://www.anthropic.com/research/global-workspace) · [Companion code](https://github.com/anthropics/jacobian-lens)
