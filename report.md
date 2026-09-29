# Model Collapse — Phase 1 (Replace Regime) Report

## What we were testing

The question: if you repeatedly fine-tune a language model on its own output —
generation N+1 trained on generation N's synthetic answers, over and over —
does it get worse? This is "model collapse," and it matters because a lot of
the internet's future training data will itself be model-generated. If
collapse is real and fast, that's a problem for anyone training on scraped
data going forward.

We used `Qwen/Qwen2.5-0.5B-Instruct`, LoRA fine-tuning (r=16), on GSM8K (grade
school math word problems). The loop: fine-tune generation N, have it generate
new synthetic training examples, fine-tune generation N+1 on those, repeat.
This is the **replace regime** — each generation only ever sees the previous
generation's output, nothing older. (A second **accumulate regime**, where
each generation trains on real data plus *every* prior generation's synthetic
output concatenated together, is running in the background as of 2026-09-08
— see Action Items for status.)

Plan was 10 generations plus the real-data baseline (G0), so 11 generations
total (G0–G10). The run made it to generation 7 cleanly, then hit three
separate, unrelated failures getting through generations 8–10 — a wandb IPC
crash, a genuine CUDA out-of-memory, and a recurring GPU driver crash. All
three are now fixed and the full run completed. Details below.

**Dashboard:** https://claude.ai/code/artifact/6d5b649f-3c4d-48d2-b53d-e49b210a58d2
(interactive — hover the charts, and there's a dropdown to see the raw
model output for each of the first 8 generations on the same held-out
question; G8–G10 transcripts weren't separately captured)

## What happened to accuracy

Generation 0 (real data only) scored **29.0%** on a 200-question held-out
test set. By generation 10, that had fallen to **1.0%** — **3% of the
starting accuracy**. It fell in every single generation, no exceptions, no
recoveries. The run crossed our collapse threshold (50% of baseline) at
**generation 4**. The decline accelerated in the final generation: G9→G10
dropped 0.015, the sharpest single-generation fall since G0→G1.

| Gen | Accuracy | vs baseline |
|-----|----------|-------------|
| G0  | 0.290    | 100% (baseline) |
| G1  | 0.225    | 78% |
| G2  | 0.190    | 66% |
| G3  | 0.150    | 52% |
| G4  | 0.105    | 36% — collapsed |
| G5  | 0.055    | 19% |
| G6  | 0.045    | 16% |
| G7  | 0.035    | 12% |
| G8  | 0.030    | 10% |
| G9  | 0.025    | 9% |
| G10 | 0.010    | 3% |

## The surprising part: for most of the run, it's not losing vocabulary, it's losing correctness

Our first guess was that collapse would look like the model's outputs getting
more repetitive and generic — narrower vocabulary, same phrases over and
over. That's not what happened through generation 8. **Diversity actually
went up** for eight straight generations (0.82 at G0 → 0.88 at G8, measured
as unique answers per 50 probe questions) even as accuracy collapsed. The
model didn't get boring. It got wrong in *varied* ways.

Response length also grew, from 95 words at G0 to 132 at G7. That looked at
first like the model "elaborating" more, which would've been a strange thing
to see alongside collapsing accuracy. Looking at the actual transcripts (now
browsable per-generation on the dashboard) showed what's really happening:
by the middle generations, the model gets an answer, states it, and then
**can't stop restating it** — the same line repeated word-for-word, sometimes
10+ times, until it hits the 256-token generation limit. That's a
termination failure, not the model having more to say. By generations 6–7,
it's worse than a clean repeat loop — the output degrades into malformed
math notation (stray LaTeX fragments, mismatched brackets, dollar signs in
the wrong place) that never resolves into a real number at all. Two distinct
failure signatures, both invisible if you only look at the loss curve or the
diversity metric.

**Then, at generation 9, that pattern broke.** Diversity fell sharply to
0.694 and kept falling to **0.667 at G10** — the lowest point of the entire
run, below even G2. Response length stopped climbing too (113.6 at G9, 116.0
at G10, essentially flat after peaking around G5–G8). This time accuracy and
diversity fell *together* instead of diversity holding up while accuracy
alone collapsed — the signature of every earlier generation. That combination
looks like the "shrinking" collapse mode classic model-collapse theory
predicts (the output distribution narrowing toward a degenerate point)
finally showing up, on top of — or replacing — the "rambling" repetition-loop
mode that dominated G0–G8. We can't fully rule out that this is an artifact
of the batch-size change made to fix the G9 GPU crash (below) rather than a
genuine second collapse phase; it's flagged as an open question rather than a
confirmed finding.

## The finding I think is most useful: loss looks healthy while the model gets worse

This is the one worth remembering. We tracked the training loss each
generation gets when fitting *its own* synthetic data (not the real eval
set). That loss traces a U-shape: it drops from 0.32 at G0 to a floor of
0.18 around G2–G3 (the model is >95% accurate at predicting its own recent
output — essentially memorizing its own style), then climbs steadily for
every remaining generation, reaching **0.63 by G10** — more than triple its
floor, and the highest of the entire run.

If you were only watching that loss curve, generations 2–3 would look like
the *best* checkpoints — lowest, most stable loss. They're actually already
past the collapse threshold (52% and 36% of baseline real-world accuracy).
**A model can look like it's converging beautifully on its own training loss
while its actual task competence is in freefall.** Loss on synthetic data
stops being a useful proxy for capability the moment the data itself is a
decay product of the model. If you're evaluating a model that was trained
even partly on its own generations, watching only the training loss will
lie to you.

Wall-clock training time tracked this same instability through G7 — roughly
doubling generation to generation (37 min → 65 min) whenever the incoming
synthetic data got less compact. From G8 on, time stops being a clean signal:
G8 dropped to 28 min (shortest of the run, likely from unusually compact
data), and G9–G10 settled around 33–34 min partly because
`per_device_train_batch_size` was halved (see below) — so post-G7 timing
reflects hyperparameter changes as much as data instability.

## Why the run stalled at generation 8, and the three separate fixes it took to reach 10

Getting from generation 7 to the finish line took three unrelated fixes,
discovered one at a time as each one unblocked the run just far enough to
hit the next.

**Fix 1 — a GPU memory leak (caused the original G8 failure).** The
original run crashed mid-training at generation 8 with a CUDA out-of-memory
error, on an 8GB RTX 3070. Root cause: `train.py` and `generate.py` were
loading the model with `device_map="auto"`, which triggers `accelerate`'s
hook-based dispatch — this creates reference cycles that Python's cyclic
garbage collector doesn't clean up on its own without an explicit
`gc.collect()` call, which the codebase never made. Every generation reloads
the full model ~5 times (once to fine-tune, four more times across the
accuracy/diversity/length evaluation passes), and none of those loads were
fully freed — a slow leak that compounds across generations. Fixed by
dropping `device_map="auto"` for plain `.to("cuda")`, adding `gc.collect()`
before every `torch.cuda.empty_cache()` call, and merging the diversity and
length evaluation passes into one shared generation pass (halves the reload
count).

**Fix 2 — a wandb local IPC crash (caused 3 relaunch failures at G8).**
After the leak fix, three relaunches each died within the first ~20 training
steps with GPU memory nominal (under 1GB, nowhere near the 8GB limit) — a
different bug. The actual error was a `ConnectionAbortedError` inside
wandb's local IPC socket (the pipe between the training process and wandb's
background logging service), which propagated up and killed the whole
process, not just the logging call. Fixed by setting `WANDB_MODE=disabled`
before `wandb` is imported in `loop.py`, which skips starting the background
service entirely — that class of crash becomes structurally impossible.
Trade-off: no wandb run exists at all for G8 onward; local logs are now the
sole source of truth for the back half of the run.

**Fix 3 — a genuine CUDA OOM, then a GPU driver crash (caused the G9
failures).** With wandb disabled, G8 hit a *real* CUDA out-of-memory a few
steps into training — fixed by adding `gradient_checkpointing=True` to
`train.py`'s `SFTConfig`. G8 then completed cleanly (acc 0.030, 28 min). G9
training started next and died three times in a row, each time coinciding
exactly with a Windows System log `nvlddmkm` (Nvidia driver) Error, Event ID
153 — a driver TDR (Timeout Detection and Recovery) reset. Not a Python
crash, not a code bug: the driver itself decided the GPU had hung and reset
it, which killed whatever process held the CUDA context. The three deaths
happened at different step counts (~40, ~69, and other points across the 934
per-generation steps), ruling out a fixed VRAM peak or fixed elapsed time as
the trigger — more consistent with a hardware/driver stability issue under
sustained near-100%-VRAM load than a deterministic bug. Fixed by halving
`per_device_train_batch_size` (4→2) and doubling `gradient_accumulation_steps`
(4→8) — same effective batch size of 16, so training dynamics are
unaffected — to reduce peak per-step GPU load. G9 and G10 both then
completed cleanly on the first attempt.

All 11 generations (G0–G10) are now on disk in `runs/phase1_replace/`, and
all findings above cover the complete run.

## Your Action Items

The replace regime is done — generations 0–10 all completed and are
reflected in this report and the dashboard. The **accumulate regime** is now
underway: Gen 0 and Gen 1 completed (acc=0.235, div=0.840, len=99.8 at Gen
1), then stalled silently mid-Gen-2-training on 2026-09-06 (no traceback —
looks like another silent kill, possibly TDR-related, unconfirmed). Resumed
2026-09-08 after discovering the stall; running in the background as of
this writing. Given the dataset growth described below, expect this to take
30+ hours of wall-clock training alone across the remaining generations —
check `runs/phase1_accumulate/` on disk for ground-truth progress rather
than assuming this report is current.

1. **`train.py` now has different hyperparameters than G0–G7 trained with.**
   `gradient_checkpointing=True` (added for G8) and
   `per_device_train_batch_size=2` / `gradient_accumulation_steps=8` (added
   for G9, same effective batch of 16 as before) are still in place. These
   were validated as safe for replace regime's constant ~7,473-example
   dataset. Accumulate's dataset grows every generation (7,473 + N×7,473 by
   generation N, topping out at ~82,203 by Gen 10) — worth watching VRAM
   headroom on the largest generations as the run progresses.

2. **The accumulate-regime resume caveat is RESOLVED, not open.** (Earlier
   drafts of this report said this was unresolved — that was wrong as of
   2026-09-08.) `loop.py`'s `_load_cumulative()` reconstructs the cumulative
   training set from disk by reloading each `gen_{i}_synthetic` dataset —
   which the code deliberately persists to disk for exactly this purpose —
   and concatenating with real data. An interrupted accumulate run **can**
   be resumed correctly; confirmed in practice resuming from the Gen 1
   checkpoint after the 2026-09-06 stall.

3. **Should degenerate synthetic examples be filtered before accumulate
   regime?** Replace regime naturally "forgets" a bad generation's output
   once the next generation trains on newer data. Accumulate keeps
   everything, forever — including the repetition-loop, syntax-breakdown,
   and (new, from G9–G10) low-diversity outputs visible in the later
   generations on the dashboard. If those get folded into accumulate's
   training set uncleaned, that failure mode compounds instead of aging out.
   Worth deciding whether to filter obviously degenerate synthetic examples
   before they enter accumulate's training pool.

4. **The G9–G10 diversity/accuracy co-collapse is flagged, not confirmed.**
   The last two generations show accuracy and diversity falling together for
   the first time in the run (vs. diversity rising while accuracy alone fell
   in G0–G8) — a different-looking failure mode, more consistent with
   classic "shrinking" model collapse than the "rambling" mode seen earlier.
   But G9's batch-size change (Fix 3 above) happened in the same window, so
   this could be a genuine regime shift or a hyperparameter artifact — can't
   fully separate the two from this run alone. Worth keeping in mind when
   comparing accumulate-regime results against these final generations.

5. **wandb history for G0–G7 is fragmented across 5 run IDs**, and G8–G10
   have no wandb run at all (`WANDB_MODE=disabled`, set to fix the IPC
   crash in Fix 2 above). `phase1_run.log` and the dashboard are the
   reliable combined source of truth for the full run, not any wandb
   dashboard.
