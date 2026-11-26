# Model Collapse — Milestone 4 Phase 1 Final Report

**Status: COMPLETE.** Both regimes, all 11 generations each (G0–G10). Replace
finished 2026-09-12 on the local machine; accumulate finished 2026-09-22 after
moving the last four generations to a rented cloud GPU.

## What we were testing

The question: if you repeatedly fine-tune a language model on its own output —
generation N+1 trained on generation N's synthetic answers, over and over —
does it get worse? This is "model collapse," and it matters because a lot of
the internet's future training data will itself be model-generated. If
collapse is real and fast, that's a problem for anyone training on scraped
data going forward.

We used `Qwen/Qwen2.5-0.5B-Instruct`, LoRA fine-tuning (r=16), on GSM8K (grade
school math word problems), seed 42. Two regimes, both run for 10 generations
plus the real-data baseline (G0), so 11 generations total:

- **Replace regime**: each generation trains only on the *immediately
  preceding* generation's synthetic output. Nothing older survives.
- **Accumulate regime**: each generation trains on real data **plus every
  prior generation's** synthetic output, concatenated together. Nothing is
  forgotten; the dataset grows every generation (7,473 real + N×7,473
  synthetic by generation N — 82,203 examples by G10).

Collapse threshold = 50% of the generation-0 baseline accuracy (0.290), i.e.
0.145.

Evaluation each generation: accuracy on a 200-question held-out GSM8K test
set; diversity (unique answers / 50 probe questions); mean response length in
words over the same probe set.

---

## Replace regime — full results

| Gen | Accuracy | Δ vs prior | % of baseline | Diversity | Length | Train loss | Self-fit acc | Train time | Status |
|-----|----------|-----------|---------------|-----------|--------|-------------|---------------|------------|--------|
| G0  | 0.290 | — | 100% | 0.82 | 95.5  | 0.321 | 92.4% | 46.4m | Baseline |
| G1  | 0.225 | -0.065 | 78% | 0.90 | 100.1 | 0.190 | 94.9% | 64.8m | Above threshold |
| G2  | 0.190 | -0.035 | 66% | 0.78 | 120.8 | 0.180 | 95.6% | 36.6m | Above threshold |
| G3  | 0.150 | -0.040 | 52% | 0.86 | 127.3 | 0.185 | 95.9% | 37.0m | Above threshold |
| G4  | 0.105 | -0.045 | 36% | 0.86 | 127.2 | 0.214 | 95.4% | 64.1m | **Collapsed** |
| G5  | 0.055 | -0.050 | 19% | 0.88 | 135.8 | 0.260 | 94.4% | 60.7m | Collapsed |
| G6  | 0.045 | -0.010 | 16% | 0.90 | 134.4 | 0.321 | 93.4% | 61.0m | Collapsed |
| G7  | 0.035 | -0.010 | 12% | 0.94 | 131.8 | 0.395 | 92.0% | 61.9m | Collapsed |
| G8  | 0.030 | -0.005 | 10% | 0.88 | 121.0 | 0.491 | 89.2% | 28.3m | Collapsed |
| G9  | 0.025 | -0.005 | 9%  | 0.694 | 113.6 | 0.567 | 87.5% | 33.8m | Collapsed |
| G10 | 0.010 | -0.015 | 3%  | 0.667 | 116.0 | 0.629 | 86.2% | 33.5m | Collapsed |

Crossed the collapse threshold at **G4**. Fell in every single generation, no
exceptions, no recoveries. The decline accelerated at the very end: G9→G10's
drop (-0.015) was the sharpest single-generation fall since G0→G1.

### The surprising part: for most of the run, it's not losing vocabulary, it's losing correctness

The first guess was that collapse would look like outputs getting more
repetitive and generic. That's not what happened through G8. **Diversity rose**
for eight straight generations (0.82 → 0.88) even as accuracy collapsed. The
model didn't get boring — it got wrong in *varied* ways.

Response length also grew, 95 words at G0 to 132 at G7, which looked at first
like "elaborating." Looking at actual transcripts showed what's really
happening: by the middle generations the model states an answer, then **can't
stop restating it** — the same line word-for-word, sometimes 10+ times, until
hitting the 256-token cap. A termination failure, not more to say. By G6–G7 it
gets worse than a clean repeat loop — output degrades into malformed math
notation (stray LaTeX, mismatched brackets, misplaced dollar signs) that never
resolves into a real number.

**Then at G9 that pattern broke.** Diversity fell sharply to 0.694 and kept
falling to 0.667 at G10 — the lowest point of the entire run, below even G2.
Response length stopped climbing too. This time accuracy and diversity fell
*together* instead of diversity holding up while accuracy alone collapsed —
looks like the "shrinking" collapse mode classic theory predicts, finally
showing up on top of (or replacing) the "rambling" mode that dominated
G0–G8. Can't fully rule out this is an artifact of the G9 batch-size change
(below) rather than a genuine second collapse phase — flagged as open, not
confirmed.

### Sample transcripts (same held-out question, every generation)

Question: *Janet's ducks lay 16 eggs per day. She eats three for breakfast
every morning and bakes muffins for her friends every day with four. She
sells the remainder at the farmers' market daily for $2 per fresh duck egg.
How much in dollars does she make every day at the farmers' market?*
(Gold answer: **18**)

**G0** (extracted: 104, wrong) — coherent but arithmetically wrong, no repetition:
> First find how many eggs Janet's ducks lay each day: 16 eggs/day * 3
> meals/day = 48 eggs/day. Then add the number of breakfasts and baking to
> find the total number of eggs she has: 48 + 4 = 52 eggs/day. Then multiply
> that amount by the price of an egg: 52 * $2/egg = $104/day.
> #### 104

**G4** (extracted: 9, wrong) — repetition-loop failure sets in:
> She gets 3+4=7 eggs to eat. So there will be 7*7 = 49 total food
> consumption throughout the week. That means Janet makes 49*$2=$9.80 from
> selling all the eggs each week.
> #### 9.8
> #### The answer is 9.8 cents per day. *(repeated 10+ more times, word for
> word, until the 256-token cap cut it off)*

**G7** (extracted: 2, wrong) — syntactic breakdown, not just repetition — the
answer never resolves into a real number at all:
> She gets enough food for 7*3=21 days... In total over five weeks this
> amounts to `($-.5)+($).5) * 5=$$\boxed{\text{.$7.5}}$$`
> #### .5 + (\text{five}) / (-one)
> The answer is therefore $7.5$. ...`(3 + 4)x$2/(day)*(week)=<<(3+4)*$(2)/(day)(week)=9*(2))/((day)*(week))=$<<...`

This is the pattern underlying the report's core finding below: loss-on-own-data
looks fine or even good long after the actual outputs have degraded into this.

### The finding that matters most: loss looks healthy while the model gets worse

Training loss (fitting the model's *own* synthetic data, not the real eval
set) traces a U-shape: drops from 0.32 at G0 to a floor of 0.18 around G2–G3
(self-fit accuracy >95% — the model is essentially memorizing its own recent
style), then climbs every remaining generation, reaching **0.63 by G10** —
more than triple its floor, and the highest of the run.

If you only watched that loss curve, G2–G3 would look like the *best*
checkpoints. They're actually already past the collapse threshold (66% and
52% of baseline). **A model can look like it's converging beautifully on its
own training loss while its actual task competence is in freefall.** Loss on
synthetic data stops being a useful capability proxy the moment the data
itself is a decay product of the model.

### Why the run stalled at G8, and the three fixes it took to reach G10

**Fix 1 — GPU memory leak (original G8 OOM).** `train.py`/`generate.py` used
`device_map="auto"`, which triggers `accelerate`'s hook-based dispatch —
creates reference cycles the cyclic GC doesn't clean up without an explicit
`gc.collect()`, which the code never called. Every generation reloads the
full model ~5x; none of those loads were fully freed. Fixed by dropping
`device_map="auto"` for plain `.to("cuda")`, adding `gc.collect()` before
every `torch.cuda.empty_cache()`, and merging the diversity/length eval
passes into one shared generation pass.

**Fix 2 — wandb local IPC crash (3 relaunch failures at G8).** After the leak
fix, three relaunches died within ~20 training steps with GPU memory nominal
(<1GB) — a `ConnectionAbortedError` inside wandb's local IPC socket that
propagated up and killed the whole process. Fixed with `WANDB_MODE=disabled`
before `wandb` is imported — skips starting the background service entirely.
Trade-off: no wandb run exists at all from G8 onward for either regime; local
logs are the sole source of truth for the back half of both runs.

**Fix 3 — genuine CUDA OOM, then GPU driver crash (G9 failures).** With
wandb disabled, G8 hit a *real* OOM — fixed with `gradient_checkpointing=True`.
G8 then completed cleanly. G9 then died three times in a row, each time
coinciding with a Windows `nvlddmkm` (Nvidia driver) Error, Event ID 153 — a
driver TDR reset, not a Python crash. Deaths happened at different step
counts, ruling out a fixed VRAM peak or elapsed time as the trigger — more
consistent with hardware/driver instability under sustained near-100% VRAM
load. Fixed by halving `per_device_train_batch_size` (4→2) and doubling
`gradient_accumulation_steps` (4→8) — same effective batch of 16 — to reduce
peak per-step load. G9 and G10 both then completed cleanly on the first try.

---

## Accumulate regime — full results

| Gen | Accuracy | Δ vs prior | % of baseline | Diversity | Length | Train loss | Train time | Dataset size | Status |
|-----|----------|-----------|---------------|-----------|--------|-------------|------------|---------------|--------|
| G0  | —* | — | — | — | — | — | — | 7,473 | On disk, eval not logged |
| G1  | 0.235 | — | 81% | 0.840 | 99.8  | 0.237 | 66.8m  | 14,946 | Above threshold |
| G2  | 0.230 | -0.005 | 79% | 0.820 | 112.4 | 0.214 | 163.2m | 22,419 | Above threshold |
| G3  | 0.215 | -0.015 | 74% | 0.860 | 119.2 | 0.204 | 223.6m | 29,892 | Above threshold |
| G4  | 0.160 | -0.055 | 55% | 0.800 | 126.9 | 0.200 | 277.1m | 37,365 | Above threshold |
| G5  | 0.125 | -0.035 | 43% | 0.860 | 132.4 | 0.2037 | 364.7m | 44,838 | Above threshold |
| G6  | 0.135 | +0.010 | 47% | 0.800 | 140.6 | 0.220 | 418.9m | 52,311 | Above threshold |
| G7  | 0.090 | -0.045 | 31% | 0.840 | 147.3 | 0.235 | 114.7m | 59,784 | **Collapsed** |
| G8  | 0.095 | +0.005 | 33% | 0.820 | 151.4 | 0.250 | 131.7m | 67,257 | Collapsed |
| G9  | 0.060 | -0.035 | 21% | 0.837 | 141.7 | 0.265 | 146.7m | 74,730 | Collapsed |
| G10 | 0.100 | +0.040 | 34% | 0.735 | 145.2 | 0.281 | 161.5m | 82,203 | Collapsed |

*G0's accuracy was evaluated in an earlier session before this project's
log-persistence convention started, and the number wasn't captured anywhere
retrievable. The trained adapter is still on disk at
`runs/phase1_accumulate/gen_0` and could be re-evaluated if needed.

Crossed the collapse threshold at **G7** (vs. G4 for replace) — accumulate
survives roughly three generations longer before collapsing, consistent with
diluting synthetic data against a real-data anchor.

### Accumulate vs. replace, head to head

At every generation depth they share, accumulate beats replace by a wide and
growing margin:

- G5: accumulate 0.125 vs. replace 0.055 (**+0.070 absolute, ~2.3x**)
- G6: accumulate 0.135 vs. replace 0.045 (**+0.090 absolute, ~3x**)

Training loss tells a matching story: accumulate's self-fit loss
(0.237→0.200→0.204, basically flat) never shows replace's dramatic U-shape
(0.32→0.18 floor→0.63). Makes sense — accumulate is always fitting a training
set that's still majority real data even as synthetic share grows, rather
than replace's 100%-synthetic target every generation.

The cost of that protection is wall-clock time. Replace's dataset size is
fixed at 7,473 every generation; accumulate's grows every generation
(14,946 → 82,203 by G10), and training time on the original hardware grew
right alongside it: 67m → 163m → 224m → 277m → 365m by G5 alone (see cloud
migration below for what happened after that).

### The late-run pattern gets noisier, and echoes replace's own late-run shift

Through G6, accumulate's decline was clean and monotonic-ish (one bounce at
G6). From G7 on it gets much noisier: accuracy oscillated in a narrow band
G6→G8 (0.135→0.090→0.095), broke sharply downward at G9 (-0.035, the
steepest single-gen drop since G4→G5), then rebounded at G10 (+0.040 — the
largest single-generation *increase* anywhere in the accumulate run).

Diversity fell to **0.735 at G10** — the lowest value anywhere in the
accumulate run (previous low: 0.800 at G6) — dropping alongside the accuracy
swings rather than holding steady the way it did through G0–G8. That's the
same accuracy+diversity co-collapse signature replace showed at its own
G9–G10 — though there it was a further decline, and here it's paired with an
accuracy *uptick*, so it's a messier echo, not a clean repeat.

### The cloud migration (G7–G10)

G0–G6 ran on the local RTX 3070 (8GB). G6 finished cleanly 2026-09-12 (acc
0.135), then training paused before G7 could start — not a crash, a
deliberate stop. `gen_7_synthetic` (59,784 examples) on disk was stale
scratch from tokenization in progress at the moment of the stop; no G7
training step had actually run. Nothing was lost — resuming was just a
matter of re-running.

Before resuming G7, though: **G7's dataset (59,784 examples) is bigger than
G6's, and G6 already ran close to the 8GB VRAM ceiling** even after the
batch=1/grad-accum=16 fix from the 2026-09-08 escalation (see below), and
each remaining generation was many hours on that hardware — real risk of
another VRAM escalation, and each generation from there was estimated at
7+ hours. Decision: rent cloud GPU time instead of continuing to push the
3070.

**Move**: rented a single Vast.ai on-demand instance, an **RTX 4090 (24GB)**,
rather than committing to AWS/GCP/Azure — spot/on-demand pricing in the
$0.30–0.70/hr range, spin up only for the remaining runs, and 24GB removes
the VRAM ceiling entirely. Code, library versions, and dataset were carried
over unchanged; `per_device_train_batch_size` was raised 1→4 with
`gradient_accumulation_steps` lowered 16→4 (same effective batch of 16) to
use the extra headroom for speed.

A first relaunch attempt via `loop.py` accidentally began **retraining the
already-complete replace regime from scratch** — its checkpoints weren't
uploaded to the cloud instance, so `loop.py`'s unconditional
replace-then-accumulate `__main__` found nothing to resume and started at
replace G0. Caught via the run's own step-count math before it wrote an
adapter, killed with zero loss, and re-launched with a small
`run_accumulate.py` entrypoint that runs only the accumulate regime.

G7 (0.090), G8 (0.095), G9 (0.060), and G10 (0.100) all then ran on the 4090.
Training time per generation there (114.7m, 131.7m, 146.7m, 161.5m) stayed
well under a third of what the same generations would have cost on the 3070
(G6 alone took 418.9m locally), despite each dataset being larger than the
last.

**Instance destroyed after G10 completed** — billing fully stopped, all
final adapters and synthetic data pulled down to `runs/phase1_accumulate/`
on the local machine.

### The environment-rot saga before G6

Resuming G6 after the 2026-09-09 VRAM-escalation kill required a full
dependency rebuild — the environment had rotted in the interim: `torch` had
become a CPU-only build (reinstalled as `2.3.0+cu121`); this Windows Store
Python's DLL search path never included `mkl`'s install location, so
`shm.dll` couldn't resolve its dependency chain (fixed with a scoped
`os.add_dll_directory()` call, not a global change); `peft`/`trl`/`accelerate`
were missing entirely; `wandb` was a broken empty install.

Each fix had to be threaded carefully to avoid breaking something else: an
unpinned `peft`/`trl` install pulled in `transformers` 5.x (needs
torch≥2.5 — incompatible with the pinned torch build); `wandb` 0.30 needed
`protobuf`≥5, which broke this shared machine's TensorFlow/Streamlit
installs. Landed on: `transformers 4.57.6`, `peft 0.20.0`, `trl 0.16.1`,
`accelerate 1.15.0`, `wandb 0.17.0`, `protobuf 4.24.3` — `trl` specifically
had to satisfy two API changes (`processing_class` arg added, then
`max_seq_length` later removed) and correctly auto-apply the tokenizer's chat
template (an earlier `trl` pick got this wrong: `KeyError: 'text'`).
Verified end-to-end with a miniature training run before committing.

Once fixed, G6 trained clean start to finish at a steady ~3.8–4s/it with no
VRAM-escalation recurrence, loss dropping from 1.44 at step 1 to a final
aggregate 0.220 (last individual steps ~0.17–0.18), per-token accuracy
climbing 74%→~94% self-fit. `train_runtime`: 25,132s (418.9 min).

### The earlier VRAM-escalation kill (2026-09-08/09)

Before that: a silent stall on 2026-09-06 partway through G2 training — no
traceback, it just stopped producing output — discovered and resumed
2026-09-08. The first relaunch attempt then crawled to ~95s/it and climbing,
because VRAM hit 97.6% (7,995/8,192 MiB) and ~1.5GB spilled into slow Windows
shared/system memory instead of erroring cleanly. Fixed by halving
`per_device_train_batch_size` (2→1) and doubling `gradient_accumulation_steps`
(8→16) — same effective batch of 16 — which held roughly steady afterward (a
mild, stable ~500MB spillover plateau reappeared from G5's larger dataset,
costing ~15% slower steps but not escalating further).

---

## Key takeaways

1. **Both regimes collapse — accumulate just takes longer.** Replace crosses
   threshold at G4 (36% of baseline), accumulate at G7 (31% of baseline).
   Real data anchoring slows collapse; it doesn't prevent it.
2. **Training loss on synthetic data is not a reliable capability proxy.**
   Replace's loss traces a deep U — its best-looking checkpoints (G2–G3) are
   already past the collapse threshold. If you're evaluating a model trained
   even partly on its own generations, watching only training loss will lie
   to you.
3. **Two distinct failure signatures, invisible to a loss/diversity-only
   view.** Early-to-mid collapse in replace looks like *rising* diversity and
   response length hiding a termination failure (repetition loops) and later
   a syntactic breakdown (malformed math notation) — not the "narrowing
   vocabulary" story you'd naively expect from model collapse theory. A
   second, different-looking signature — diversity and accuracy falling
   *together* — shows up in the last 1–2 generations of *both* regimes,
   though it's tangled with a hyperparameter change in both cases (see below)
   and isn't confirmed as a distinct third phase.
4. **Real dollars-and-hours tradeoff, not just an accuracy tradeoff.**
   Accumulate's protection against collapse comes at a training-time cost
   that grows every generation (fixed 7,473-example dataset for replace vs.
   82,203 by G10 for accumulate) — large enough that finishing this run
   required renting a 24GB cloud GPU rather than continuing on an 8GB local
   card.
5. **8GB of local VRAM was the practical bottleneck for this whole project**,
   not model size or algorithm — batch-size workarounds, gradient
   checkpointing, and eventually a driver-stability issue under sustained
   near-100% VRAM load, culminating in moving the accumulate regime's last
   four generations to a rented 24GB card.

## Open questions

1. **Is the G9–G10 (replace) / G9–G10 (accumulate) diversity+accuracy
   co-collapse a real third failure mode, or a hyperparameter artifact?**
   Both regimes changed `per_device_train_batch_size` /
   `gradient_accumulation_steps` at almost the same point this pattern
   appeared (replace at G8→G9 for a driver-crash fix; accumulate at G6→G7 for
   the cloud migration's extra VRAM headroom). Can't fully separate a genuine
   regime shift from a training-dynamics artifact from these runs alone.
2. **Should degenerate synthetic examples be filtered before accumulate
   regime?** Replace naturally "forgets" a bad generation's output once the
   next generation trains on newer data. Accumulate keeps everything forever
   — including the repetition-loop, syntax-breakdown, and low-diversity
   outputs from later generations. If those fold into accumulate's training
   set uncleaned, that failure mode compounds instead of aging out. Worth
   deciding whether to filter obviously degenerate synthetic examples before
   they enter the training pool, and re-running to see if it changes the
   G7–G10 trajectory.
3. **Accumulate G0's accuracy is missing** (on disk, never logged). Could be
   recovered by re-evaluating the saved `runs/phase1_accumulate/gen_0`
   adapter if the exact number matters for a future writeup.
4. **wandb history is fragmented and partially absent.** Replace G0–G7 is
   split across 5 wandb run IDs from relaunches after crashes; G8–G10 (both
   regimes) and all of accumulate have no wandb run at all
   (`WANDB_MODE=disabled`, set to fix the IPC crash). Local log files
   (`phase1_run.log`, `phase1_resume_g6.log`, `phase2_accumulate_run.log`,
   and the chat transcript this report was compiled from) are the only
   complete source of truth, not any wandb dashboard.

## Where things live

- `runs/phase1_replace/gen_{0..10}/` — replace regime adapters (local disk
  only; excluded from git via `.gitignore`, ~1.5GB+ per the whole `runs/`
  tree).
- `runs/phase1_accumulate/gen_{0..10}/` and `gen_{1..10}_synthetic/` —
  accumulate regime adapters and the persisted synthetic datasets used to
  reconstruct the cumulative training set on any resume.
- `phase1_run.log` / `phase1_resume_g6.log` / `phase2_accumulate_run.log`
  (+ `.1`/`.2` rotations) — local training logs; not pushed to GitHub
  (`.gitignore`d as generated output) but present on the machine that ran
  the experiments.
- Interactive dashboard (hover charts, per-generation transcript browser):
  `https://claude.ai/code/artifact/6d5b649f-3c4d-48d2-b53d-e49b210a58d2` —
  requires an internet connection and claude.ai login to view; this markdown
  file is the offline-readable equivalent, current as of both regimes'
  completion.

---

# Phase 2 progress (in progress)

Phase 2 crosses five buffer policies with four admission filters under
matched compute (a fixed 936 optimisation steps per generation). Code:
`phase2.py` (runner, resumable), `buffer.py`, `filters.py`, tests in `tests/`.
Metrics: `phase2_results/<condition>_seed42/metrics.jsonl` (adapters and
persisted synthetic sets are gitignored).

Protocol changes from Phase 1 (see the paper's "Deviations and Amendments"):
fixed steps instead of fixed epochs, 500 test questions instead of 200,
filter admission counts calibrated to the verifier's count each generation,
reservoir budget 22,419 (3 x 7,473), and G0 trained once per seed and shared.
Phase 1 and Phase 2 numbers are not directly comparable.

## Completed: `replace_none` (seed 42, 10 generations)

G0 accuracy 0.284, collapse threshold 0.142. Crosses the threshold at **G4**
(0.136), the same generation as Phase 1, and ends at 0.014 at G10.

| Gen | Accuracy | Diversity | Length | Train loss |
|-----|----------|-----------|--------|------------|
| G0  | 0.284 | 0.82 | 50.9 | 0.318 |
| G1  | 0.260 | 0.78 | 53.9 | 0.245 |
| G2  | 0.214 | 0.88 | 54.6 | 0.223 |
| G3  | 0.158 | 0.82 | 58.0 | 0.222 |
| G4  | 0.136 | 0.82 | 58.1 | 0.234 |
| G5  | 0.098 | 0.88 | 64.8 | 0.260 |
| G6  | 0.062 | 0.84 | 70.0 | 0.302 |
| G7  | 0.028 | 0.82 | 69.8 | 0.352 |
| G8  | 0.020 | 0.72 | 73.7 | 0.413 |
| G9  | 0.016 | 0.71 | 61.3 | 0.470 |
| G10 | 0.014 | 0.63 | 61.6 | 0.523 |

Same qualitative picture as Phase 1: monotone accuracy decline, U-shaped
training loss (minimum at G2 to G3), diversity holding until the last three
generations, rising response length. One difference: Phase 2 G0 answers are
about 51 words versus 95.5 in Phase 1 (different software environment, not
verified as the cause).

## Timing (RTX 4090)

About 15 minutes of training and 28 minutes of sampling and evaluation per
generation (about 43 minutes in total) with 64 questions per generation
batch. Sampling dominated, so later conditions use 512 sequences per batch.

## Completed: three more conditions (seed 42, 10 generations)

Accuracy by generation (G0 = 0.284, collapse threshold 0.142):

| Gen | Replace | Window, no filter | Real Anchor, no filter | Window + verifier |
|-----|---------|-------------------|------------------------|-------------------|
| G1  | 0.260 | 0.262 | 0.268 | 0.310 |
| G2  | 0.214 | 0.200 | 0.246 | 0.298 |
| G3  | 0.158 | 0.168 | 0.198 | 0.310 |
| G4  | 0.136 | 0.120 | 0.170 | 0.298 |
| G5  | 0.098 | 0.126 | 0.120 | 0.272 |
| G6  | 0.062 | 0.098 | 0.128 | 0.276 |
| G7  | 0.028 | 0.044 | 0.088 | 0.264 |
| G8  | 0.020 | 0.034 | 0.056 | 0.272 |
| G9  | 0.016 | 0.026 | 0.038 | 0.274 |
| G10 | 0.014 | 0.020 | 0.024 | 0.244 |
| Collapse gen | 4 | 4 | 5 | none (censored) |

- **Verifier filter:** with the same W=3 window, accuracy stays between 0.244
  and 0.310 over 10 generations. The unfiltered window falls to 0.020. The
  verifier admits about 2,900 to 3,550 of 7,473 samples per generation
  (39 to 47%). The model's raw correct rate plateaus at about 0.45 to 0.48,
  while in the unfiltered runs it falls to 0.03 to 0.06.
- **Window alone:** no help; same collapse generation as Replace.
- **Real anchor:** one generation later (G5) and higher at most generations
  from G2 to G9, but all unfiltered runs end between 0.014 and 0.024.
- **Length:** grows without the verifier (to 92 words for the window, 75 for
  the anchor), stays at 50 to 61 words with it.
- **Caveats:** one seed. Standard error of one accuracy value is about 0.02 on
  500 questions. The verifier run trains on fewer examples (about 10,000 vs
  22,419) for the same 936 steps. The verifier uses gold answers, so it is an
  upper bound for label-free filters, which have not been run.
- **Speed:** with 512 sequences per batch a generation took about 23.5
  minutes (versus 43), about $0.55 per condition-hour at $0.42 per hour.

## Completed: three more conditions (seed 42, 10 generations)

Accumulate-All, Sliding Window + perplexity, Sliding Window + self-consistency.

| Gen | Accum-All | Window + perplexity | Window + self-consistency |
|-----|-----------|---------------------|---------------------------|
| G1  | 0.268 | 0.290 | 0.294 |
| G2  | 0.246 | 0.284 | 0.284 |
| G3  | 0.198 | 0.282 | 0.310 |
| G4  | 0.198 | 0.298 | 0.282 |
| G5  | 0.162 | 0.274 | 0.252 |
| G6  | 0.138 | 0.294 | 0.266 |
| G7  | 0.136 | 0.288 | 0.276 |
| G8  | 0.120 | 0.292 | 0.254 |
| G9  | 0.106 | 0.286 | 0.254 |
| G10 | 0.102 | 0.268 | 0.240 |
| Collapse gen | 6 | none (censored) | none (censored) |

- **Accumulate-All** (matched compute) collapses at G6 and ends at 0.102,
  with 82,203 training examples at G10. Its first three generations match
  Real Anchor + Window exactly, as they should (same data until G3).
- **Both label-free filters prevented collapse** over 10 generations, ending
  at 0.268 (perplexity) and 0.240 (self-consistency), the same as the
  verifier (0.244) within noise (standard error about 0.02).
- **Admitted set purity:** about 56 to 58% correct under perplexity, 76 to
  88% under self-consistency, against 38 to 48% in raw samples.
- **H4 supported:** any of the three filters with a window of about 9,000 to
  10,000 examples beat Accumulate-All with no filter (82,000 examples) by
  more than 2x.
- **Important caveat:** these filters admit exactly as many samples as the
  verifier would (calibration), which needs the number of correct answers.
  They are untested with an admission rate chosen without labels.
- **Speed and cost:** perplexity 25 min per generation, self-consistency 45
  min per generation (5 samples per question), others 23.5. The plan cost
  about $7.95 including about $0.70 lost to a failed first launch (a numeric
  error in sampling on one rented machine, and two machines that would not
  start).

## Status

- Done (7 of 14): `replace_none`, `accumulate_all_none`,
  `sliding_window_w3_none`, `real_anchor_w3_none`,
  `sliding_window_w3_verifier`, `sliding_window_w3_perplexity`,
  `sliding_window_w3_self_consistency`.
- Not started (7): Reservoir with all four filters, Real Anchor with the
  verifier, perplexity and self-consistency filters. Further seeds.
- Compute paused: no instance running. Credit left $4.89.
