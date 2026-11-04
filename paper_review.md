# Paper review notes (for offline editing)

Checked the draft against `report.md` and the code in this repo (`loop.py`, `train.py`, `generate.py`, `evaluate.py`, `data.py`).

## 0. Where your results are

| Source | Offline? | What it has |
|---|---|---|
| `report.md` (this folder) | Yes | **Authoritative.** Full per-generation tables for both regimes (acc, diversity, length, train loss, train time, dataset size), transcripts, the infra story, open questions. |
| `gen_snapshots.json` | Yes | Janet's-ducks answer at every replace generation (the transcripts quoted in the report). |
| `model_collapse_article.html` | Yes (no external deps) | Explainer article. It does **not** contain the final accumulate G7 to G10 numbers, so use `report.md` for anything you cite. |
| Dashboard `https://claude.ai/code/artifact/6d5b649f-3c4d-48d2-b53d-e49b210a58d2` | No | Interactive charts and transcript browser. |
| `runs/`, `phase1_run.log`, `phase1_resume_g6.log`, `phase2_accumulate_run.log` | Not on this Mac | Only on the Windows machine that ran the experiments (gitignored). |

## 1. Headline numbers you can use now (seed 42, 200 test questions)

Baseline G0 = 0.290. Collapse threshold = 50% of baseline = 0.145.

| Gen | Replace acc | Accumulate acc |
|---|---|---|
| G0 | 0.290 | not logged (adapter on disk) |
| G1 | 0.225 | 0.235 |
| G2 | 0.190 | 0.230 |
| G3 | 0.150 | 0.215 |
| G4 | **0.105 (collapsed)** | 0.160 |
| G5 | 0.055 | 0.125 |
| G6 | 0.045 | 0.135 |
| G7 | 0.035 | **0.090 (collapsed)** |
| G8 | 0.030 | 0.095 |
| G9 | 0.025 | 0.060 |
| G10 | 0.010 | 0.100 |

Other results worth a paragraph each:
- Replace train loss is U-shaped (0.32 to 0.18 floor at G2/G3, then 0.63 at G10). Best-looking loss checkpoints are already near collapse. Accumulate loss stays flat (0.20 to 0.28).
- Response length **rises** under collapse (replace 95.5 to 135.8 words by G5; accumulate 99.8 to 151.4 by G8), driven by repetition loops that hit the 256-token cap, then malformed LaTeX by G6/G7.
- Diversity stays high or rises while accuracy collapses (replace 0.82 to 0.94 at G7), then drops at G9/G10 in both regimes (0.667 replace, 0.735 accumulate).

## 2. Biggest issues (fix these first)

### 2.1 The paper describes an experiment that has not been run yet
The draft describes 14 conditions, 3 seeds, 15 generations, 42 runs. What exists is **Phase 1 only**: 2 conditions (Replace, Accumulate-All, both unfiltered), **1 seed**, **10 generations**. There is no `buffer.py` or `filters.py` in the repo yet. Choose one:
- (a) Keep the full design in Methods, but label the grid as planned/pre-registered and report Phase 1 as the anchor results; or
- (b) Rewrite as a Phase 1 paper (replace vs accumulate under fine-tuning) with the 2D grid as future work.

Either way Section 4.5 and the contributions list must not read as if the grid is done.

### 2.2 Your result contradicts the claim that you "reproduce" Gerstgrasser et al.
Contribution 2 says the harness "reproduces the replace/accumulate all result". It does not: **accumulate also collapsed** (crossed threshold at G7, 0.060 at G9). Accumulate only delayed collapse by about 3 generations. The intro also says under accumulate "collapse is technically avoided".

This is actually your most interesting finding, so reframe rather than hide it: *under recursive LoRA fine-tuning, accumulation delays but does not prevent collapse.* Candidate explanations to discuss:
- Fine-tuning vs pretraining from scratch (you already flag this distinction in 3.1).
- Real data share shrinks from 50% at G1 to 9% at G10 (7,473 of 82,203).
- Compute is not matched (see 2.3), so accumulate trains many more steps each generation.
- Single seed, and 200-question eval noise (see 2.4).

### 2.3 Methods says training steps are held constant. The code does not do that.
`train.py` uses `num_train_epochs=2` on whatever dataset it gets, so accumulate's step count grows 11x by G10 (train time 67 min to 419 min on the 3070). Also, the paragraph's logic is inverted: it says keeping steps constant "allows the accumulate-all regime to naturally grow the dataset ... This would allow us to gain a compute advantage". Suggested rewrite:

> Each generation is trained for 2 epochs over its training set. Because the Accumulate-All training set grows by 7,473 examples per generation, its number of optimisation steps grows proportionally; Replace trains on a fixed 7,473 examples. Compute is therefore not matched between the two regimes in Phase 1, which favours Accumulate-All. Phase 2 will fix the number of optimisation steps per generation across buffer policies.

### 2.4 Statistical caveats are missing
- One seed, no error bars.
- With n = 200, the binomial standard error is about 0.032 at acc 0.29 and about 0.021 at acc 0.10. So accumulate's "bounces" (G6 +0.010, G8 +0.005, G10 +0.040) are within roughly 1 to 2 SE and should not be interpreted as recovery.
- Evaluation uses **sampling** (`do_sample=True`, temperature 0.7, top-p 0.9 in `generate.py`, reused by `evaluate.py`), not greedy decoding. Accuracy is therefore stochastic even for a fixed adapter. State this in 4.6.

### 2.5 Hyperparameters changed mid-run; the paper states one fixed setting
Effective batch was always 16, but per-device batch / grad accumulation changed:
- Replace: 4x4, then 2x8 from G9 (driver crash fix).
- Accumulate: 2x8, then 1x16 (VRAM), then 4x4 from G7 (cloud RTX 4090).
- Gradient checkpointing added from G8. Hardware changed (RTX 3070 to RTX 4090) for accumulate G7 to G10.
Add a short "Deviations from the pre-registered protocol" paragraph. Since you make pre-registration a selling point (Schaeffer et al.), disclosing this matters. It also matters because the G9/G10 diversity drop coincides with these changes (report open question 1).

## 3. Methods text vs code mismatches

| Paper says | Code actually does | Fix |
|---|---|---|
| "fixed **random** subset of 200 test questions" | `test.select(range(200))` = first 200 | "the first 200 questions of the GSM8K test split" |
| Response length = "mean **token** count" | `len(answer.split())` = whitespace words | "mean word count" |
| Diversity probe = "fixed 50 question probe set" | first 50 questions of the **training** split, which are also regenerated each generation | Say it is drawn from the train split |
| Diversity = unique / total answers | Denominator excludes responses with no extractable number | Mention it |
| Exact match via regex on the delimiter | Falls back to the **last number in the text** if no `####` | Mention the fallback (it is why G7 garbage still "extracts" a 2) |
| 15 generations | 10 generations (G0 to G10) | Update, or mark 15 as the Phase 2 plan |
| LoRA "throughout the projection layers" | q, k, v, o, gate, up, down | List them explicitly |
| Not mentioned | warmup ratio 0.05, max seq length 512, bf16, seed 42 | Add |
| Not mentioned | Collapse threshold = 50% of G0 accuracy | Define it in 4.6; the results depend on it |
| Collapsing models produce "shorter" outputs | Yours got **longer** | Keep the hypothesis, then report it was falsified in Results; that is a good finding |

## 4. Design issues to resolve before Phase 2

- **Real Anchor + Window is not size-matched to Sliding Window.** With W=3 and 7,473 per generation: Sliding Window = 22,419 examples, Real Anchor + Window = 29,892. The text says it isolates the anchor "independent of buffer size". Either subsample to match or drop that claim. Same issue for Reservoir (it also keeps D0, so Reservoir vs Sliding Window confounds retention mechanism with the anchor). Compare Reservoir against Real Anchor + Window instead.
- **Verifier admission rate cannot be calibrated freely.** It equals the model's train-set accuracy, which will fall as collapse proceeds. Decide whether the others are matched to it per generation, and what happens when very few samples pass (training set shrinks, and with fixed steps you get many epochs on few examples).
- **Filter order is inconsistent.** Section 2.4 says the buffer is the wide net and the filter then picks what is trained on. Section 4 says the filter decides what *enters* the buffer. Pick one (the code plan in the brief is filter then buffer).
- **Diversity metric is weak as a mode-collapse measure.** Unique answers across 50 *different* questions is high for a random or broken model too (your replace diversity rose while accuracy fell to 3.5%). Consider per-question diversity (sample k answers to the same question) or distinct-n on the text.
- **Matrix arithmetic.** 14 x 3 x 16 = 672 counts G0 to G15 (16 cycles). Say "15 recursive generations plus G0".

## 5. LaTeX / formatting bugs

- `that \pi says to keep` is outside math mode, which is why the PDF shows "πsaystokeep, giventhef ullhistory...". Use `$\pi$`.
- `\theta_{t-1}{q}` should be `\theta_{t-1}(q)`.
- Replace/Accumulate lines use Unicode `Dₜ = D̂ₜ`, which render as "D = D". Use `$D_t = \hat{D}_t$` and `$D_t = D_0 \cup \hat{D}_1 \cup \dots \cup \hat{D}_t$`.
- All bullet lists written with `-` run together into one paragraph in the PDF (see Contributions, 4.3, 4.4, 4.6). Use `\begin{itemize} \item ... \end{itemize}` (or `enumerate` for metrics).
- `2X10-4` should be `$2\times10^{-4}$`.
- `$D_0$.` has a stray period before it ("real dataset. D0.").
- Stray `\` line after the contributions.
- Section 3.1 ends mid-sentence: "This process allows us to x".
- `natbib` is loaded but every citation is plain text and there is no bibliography. Add a `.bib` and use `\citet{}` / `\citep{}`. Also Figure 1 needs `recursive_training_loop.png` next to the .tex.
- Date says August 2026; results finished 2026-09-22.

## 6. Claims to double-check against the sources

- Intro: "synthetic content now constitutes a non-trivial and growing share of the material used to train frontier models (Shumailov et al., 2024)". Shumailov et al. do not measure this. Cite a web-content measurement study or soften.
- Intro says the three error sources are shown across "language models, variational autoencoders, and diffusion models". Related Work (correctly, I believe) says Shumailov covered GMMs, VAEs and LMs. Diffusion comes from later work (e.g. Gerstgrasser). Make these consistent.
- Gerstgrasser et al. "footnote" about a fixed-size buffer diverging logarithmically: verify the exact wording and location, since you call it "the direct predecessor" of this work.
- Dohmatob et al.: "persists regardless of model scale". Their paper's claim is more nuanced (larger models can amplify collapse, with possible mitigation past the interpolation threshold). Check before stating it flatly.
- "Replace ... test error will grow boundlessly" and "accumulation ... bounded" are Gerstgrasser's results in their settings; attribute them rather than stating them as general facts, especially given your accumulate result.

## 7. Typos

bugger to buffer; syntethic (x4) to synthetic; botained to obtained; dessign to design; contrains to contains; "7,473 and 1319" to "7,473 training and 1,319 test"; mathematic to math; delimeter to delimiter; condiditons to conditions; compatability to compatibility; "adapter if re-initialized" to "is"; "help constant" to "held"; suignal to signal; treatement to treatment; probelm to problem; spliys to splits; accross to across; arent to aren't; "et, al" / "et al," to "et al."; "Training uses the only current" to "only the current"; "at a matched budget/" to "."; "The question now becomes what happens when ... is therefore" (two sentences merged); em dashes in the intro (your style guide says no dashes).

## 8. Suggested fill-ins for the two [FILL IN AFTER RESULTS] contributions

If you go with a Phase 1 framing:

> We show that under recursive LoRA fine-tuning of Qwen2.5-0.5B-Instruct on GSM8K, accumulating all real and synthetic data delays collapse but does not prevent it: Replace falls below 50% of baseline accuracy at generation 4 and Accumulate-All at generation 7, reaching 0.010 and 0.100 accuracy respectively by generation 10 (baseline 0.290).

> We show that standard collapse signals can be misleading in this setting: training loss on self-generated data reaches its minimum while accuracy is already near the collapse threshold, and response length and answer diversity *increase* during collapse because of repetition loops and malformed output, contrary to the shrinking-output pattern predicted by prior work.

## 9. How collapse and accuracy are measured (additions from later questions)

- **Collapse** = first generation where accuracy < 50% of that run's G0 accuracy (generations to collapse, GTC). Censored at the final generation if never reached. Diversity and length are not part of the definition.
- **Accumulate's threshold is borrowed.** Its G0 accuracy was never logged, so its 0.145 threshold comes from the replace G0 run. Re-evaluate `runs/phase1_accumulate/gen_0` or disclose it (draft disclosure is in `paper_additions.tex`).
- **Justify the 50% cutoff** in one sentence, and consider reporting a threshold-free measure alongside it (area under the accuracy curve, or mean per-generation drop).
- **Accuracy** = exact string match between extracted answers on the first 200 test questions, one sampled response each (temp 0.7, top-p 0.9, 256 tokens). Quirks: decimals truncated (`9.8` gives `9`), `#### $18` falls to the last-number fallback, truncated output still gets a number.

## 10. Next steps

**Decide first:** Option A (recommended), publish Phase 1 now with the 2D grid as pre-registered future work. Option B, wait for the full grid (weeks of GPU time, likely rented cloud GPUs).

**Files ready for you:**
- `paper.tex`: your draft with LaTeX bugs and typos fixed, content unchanged.
- `paper_additions.tex`: draft text to review before pasting: (A) Collapse Criterion + Deviations subsections for Section 4, (B) full Results section, (C) Limitations for Discussion. Lines marked `% VERIFY` need checking against the Windows logs.

**On the flight (offline):**
1. Review `paper.tex` (sections 5 and 7 of these notes are done there).
2. Fix the Methods mismatches in section 3. Still open in `paper.tex`: "random" subset, "token count", 15 generations, the steps-held-constant paragraph, LoRA layer list, missing hyperparameters.
3. Review and paste the Results section from `paper_additions.tex`.
4. Review and paste the Deviations and Limitations text.
5. Fill in the two contribution lines (section 8), and rewrite contribution 2 (you did not reproduce Gerstgrasser's bounded accumulate result). Soften the claims in section 6.
6. Finish "This process allows us to [TODO]" in 3.1, and update the date.

**When back online (before any Phase 2 compute):**
1. Re-evaluate `runs/phase1_accumulate/gen_0` on the Windows machine.
2. Re-score the saved adapters with greedy decoding (or several samples averaged) and with a strict `####`-only extraction.
3. Build the bibliography (`.bib` + `\citet`/`\citep`) and add `recursive_training_loop.png` next to the .tex.
4. Only for Option B: match optimisation steps across buffer policies, size-match Real Anchor vs Sliding Window, then Milestone 5 (`buffer.py`, `filters.py`), Milestone 7 smoke test, Milestone 8 compute estimate.
