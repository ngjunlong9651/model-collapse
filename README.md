# Model collapse under recursive fine-tuning

[![CI](https://github.com/ngjunlong9651/model-collapse/actions/workflows/ci.yml/badge.svg)](https://github.com/ngjunlong9651/model-collapse/actions/workflows/ci.yml)

If you repeatedly fine-tune a language model on its own output, it gets worse. This project asks what slows that down when you can't keep all your past data: **does filtering what you admit make up for storing less of it?**

The setup is Qwen2.5-0.5B-Instruct with LoRA on GSM8K (grade school maths). Each generation answers the training questions, a filter decides which answers to admit, a buffer policy decides what to train on, and a fresh adapter is trained for a fixed 936 steps.

> **Status:** in progress. Everything below is from one seed (42), so treat it as a pilot result.

## Results so far

![Accuracy, diversity and response length by generation](figures/phase2_seed42.png)

Collapse means falling below 50% of the starting accuracy (0.284).

| Buffer | Filter | Collapsed at | Accuracy at G10 |
|---|---|---|---|
| Replace | none | G4 | 0.014 |
| Sliding window | none | G4 | 0.020 |
| Real anchor + window | none | G5 | 0.024 |
| Accumulate all | none | G6 | 0.102 |
| Sliding window | verifier | not reached | 0.244 |
| Sliding window | perplexity | not reached | 0.268 |
| Sliding window | self-consistency | not reached | 0.240 |
| Sliding window | perplexity, fixed 50% | not reached | 0.194 |
| Sliding window | random, fixed 40% (control) | G7 | 0.068 |

- **No unfiltered buffer prevented collapse**, including the one that kept all 82,203 examples.
- **All three filters avoided collapse for 10 generations** with a small buffer. They are too close to rank against each other.
- **Selection matters, not only volume.** Randomly dropping 60% of samples still collapsed. Perplexity keeps a similar share and did not.
- **Choosing the admission rate without labels costs something.** The verifier, perplexity and self-consistency filters admit a number of samples set using gold answers. With a fixed 50% rate instead, perplexity stayed above the threshold but drifted down to 0.194.

Accuracy uses 500 test questions, so one value near 0.28 has a standard error of about 0.02.

## Quick start

The tests and plots need no GPU:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest
python scripts/plot_metrics.py    # rebuilds the figure and table above
```

Training needs a CUDA GPU (the settings assume 24 GB):

```bash
bash setup_cloud.sh && source .venv/bin/activate
python phase2.py --smoke --out ./runs/smoke
python phase2.py --conditions sliding_window_w3_verifier --seeds 42 --out ./phase2_results
```

Runs resume from the last completed generation, provided the adapters and admitted datasets are still on disk. Those are not in git because of their size.

## Layout

| Path | What it does |
|---|---|
| `phase2.py` | Runs the buffer and filter grid, with resume |
| `buffer.py` | Five retention policies: replace, accumulate all, sliding window, real anchor + window, reservoir |
| `filters.py` | Admission filters: verifier, perplexity, self-consistency, random |
| `train.py`, `generate.py`, `evaluate.py`, `data.py` | Training, sampling, metrics, GSM8K loading |
| `loop.py` | The original Phase 1 experiment |
| `phase2_results/` | Metrics for each condition and generation |
| `scripts/plot_metrics.py` | Figure and summary table |
| `report.md` | Phase 1 report, with transcripts |
| `paper.tex` | Paper draft |

## Still to run

- 7 of the 14 planned conditions: the reservoir with all four filter settings, and the real anchor with the three filters.
- More seeds.
