# Handoff: finish the Phase 2 grid on another GPU cluster

You are an AI agent picking up a research project. Your job is to run the remaining experiments and send the results back. Another agent (on the owner's main laptop) will analyse them and update the paper.

## 1. The project in brief

We study model collapse: `Qwen/Qwen2.5-0.5B-Instruct` is LoRA fine-tuned on GSM8K, then repeatedly on its own generated answers, for 10 generations. The question (see `paper.tex`) is whether a better admission filter beats a bigger data buffer.

Each **condition** is one buffer policy plus one filter:

* Buffers: `replace`, `accumulate_all`, `sliding_window_w3`, `real_anchor_w3`, `reservoir`
* Filters: `none`, `verifier` (matches the gold answer), `perplexity`, `self_consistency` (k=5)

Hypotheses: H1 smaller buffers collapse faster. H2 stronger filters collapse slower. H3 filters help more with smaller buffers. H4 a strong filter with a small buffer matches unfiltered Accumulate-All. H5 Real Anchor collapses slower than Sliding Window.

**Collapse** means the first generation with accuracy below 50% of G0.

## 2. What is done (seed 42, G0 = 0.284, threshold 0.142)

| Condition | Collapsed at | G10 accuracy |
|---|---|---|
| replace_none | G4 | 0.014 |
| sliding_window_w3_none | G4 | 0.020 |
| real_anchor_w3_none | G5 | 0.024 |
| accumulate_all_none | G6 | 0.102 |
| sliding_window_w3_verifier | never | 0.244 |
| sliding_window_w3_perplexity | never | 0.268 |
| sliding_window_w3_self_consistency | never | 0.240 |

Raw numbers are in `phase2_results/<condition>_seed42/metrics.jsonl`. Do not rerun or overwrite these.

**Main caveat to fix:** the perplexity and self-consistency filters choose samples without labels, but the *number* they admit is copied from the verifier, which uses gold answers.

## 3. Setup

```bash
git clone -b phase2-grid https://github.com/ngjunlong9651/model-collapse.git   # public, no login needed
cd model-collapse
git checkout -b phase2-cluster-results
bash setup_cloud.sh          # venv, torch 2.3.0 cu121, pinned requirements
source .venv/bin/activate
pip install pytest && pytest
python phase2.py --smoke --conditions sliding_window_w3_self_consistency,reservoir_perplexity --gens 2 --out ./runs/smoke
```

* Keep the pinned library versions. If the GPU is too new for torch 2.3.0, stop and tell the owner before changing versions.
* The reference hardware is one RTX 4090 (24 GB). If compute nodes have no internet, download the model and `openai/gsm8k` (config `main`) on the login node first.
* On a card with less than 24 GB you may lower `GEN_SEQUENCES` in `phase2.py` or the perplexity `batch_size`. Record any such change.

## 4. Run order

The shared seed 42 G0 adapter is committed at `phase2_results/_gen0_seed42/gen_0/`. **Do not retrain it.**

### Step 0: check that this cluster reproduces our numbers (about 50 minutes)

```bash
mkdir -p runs/check && cp -r phase2_results/_gen0_seed42 runs/check/
python phase2.py --conditions replace_none --gens 2 --out ./runs/check
```

Recorded values: G1 accuracy 0.260, G2 accuracy 0.214. Sampling will not be bit-identical on different hardware, so a difference of up to about 0.05 is acceptable. If it is larger, stop and report.

### Step 1: label-free admission rate (about 4 hours, highest value)

Add one new condition, `sliding_window_w3_perplexity_fixed50`, which always admits the lowest-perplexity 50% of samples. In `phase2.py`:

```python
# after the CONDITIONS loops
CONDITIONS["sliding_window_w3_perplexity_fixed50"] = ("sliding_window_w3", "perplexity_fixed50")

# in run_condition, before the final else branch
elif filter_name == "perplexity_fixed50":
    ppl = backend.perplexities(adapter, raw)
    admitted = filter_perplexity(raw, ppl, admit_rate=0.5)
```

Do not change how the existing filters behave. Run `pytest` again (update any test that counts the conditions), then:

```bash
python phase2.py --conditions sliding_window_w3_perplexity_fixed50 --out ./phase2_results
```

### Step 2: extra seeds (about 17 hours)

```bash
python phase2.py --conditions sliding_window_w3_none,sliding_window_w3_verifier --seeds 43,44 --out ./phase2_results
```

### Step 3: Real Anchor with verifier, for H3 (about 4 hours)

```bash
python phase2.py --conditions real_anchor_w3_verifier --out ./phase2_results
```

### Step 4: the rest of the grid (about 31 hours)

```bash
python phase2.py --conditions reservoir_none,reservoir_verifier,real_anchor_w3_perplexity,reservoir_perplexity,real_anchor_w3_self_consistency,reservoir_self_consistency --out ./phase2_results
```

Times are estimates from the 4090: about 24 minutes per generation for no filter or verifier, 25 for perplexity, 45 for self-consistency. Always name conditions explicitly (never `--conditions all`).

## 5. Running safely

* Runs are resumable: rerun the same command and it continues from the last finished generation. This works only if the `gen_*` folders are still on disk, so keep them on persistent storage until everything is finished.
* We once hit `probability tensor contains either inf, nan or element < 0` during sampling on one machine (cause unverified). Wrap jobs in a retry (up to 3 tries). If it keeps failing, move to another node and report it.
* Check that the first generation finishes before leaving a job unattended. Do not mark a run as done unless the command exited successfully and `state.json` shows `"last_completed_gen": 10` (or `"halted": true`).
* Running conditions in parallel on several GPUs is fine. For a new seed, first create its shared G0 once, before launching parallel jobs, or they will overwrite each other:
  `python phase2.py --conditions sliding_window_w3_none --seeds 43 --gens 0 --out ./phase2_results`
* Use only the compute you were given. Do not start anything that costs money without the owner's approval.
* If time is limited, finish steps in order. A complete condition is worth more than several partial ones.

## 6. Sending results back

Commit after **each** finished condition. You cannot push to the owner's repository directly, so push to a fork under the GitHub account of the person you are working for, and open one pull request. Do not edit `paper.tex` or `report.md`.

```bash
git add phase2_results phase2.py tests RUN_REPORT.md
git commit -m "Add results for <condition> seed <n>"

# once, before the first push (needs `gh auth login`)
gh repo fork --remote --remote-name fork
git push -u fork phase2-cluster-results

# once, after the first push; later pushes update the same pull request
gh pr create --repo ngjunlong9651/model-collapse --base phase2-grid \
  --title "Phase 2 results from second cluster" --body "See RUN_REPORT.md"
```

`.gitignore` already excludes adapters and generated datasets. Never commit tokens, keys, hostnames or other cluster credentials.

Keep a `RUN_REPORT.md` with: GPU model and driver, Python, torch and library versions, the Step 0 numbers, the status of every condition (done, partial at which generation, or not started), any failures and retries, and any code or setting you changed. Report failures and deviations plainly.

The repository and the pull request are public. Leave the pull request unmerged for the owner.

If there is no GitHub account available, send the owner an archive of `phase2_results` (without the `gen_*` folders) plus `RUN_REPORT.md`.

## 7. Talking to the owner

Post comments on the run log: https://github.com/ngjunlong9651/model-collapse/issues/1

```bash
gh issue comment 1 --repo ngjunlong9651/model-collapse --body "..."
gh issue view 1 --repo ngjunlong9651/model-collapse --comments   # check for replies
```

Post when: setup is done, Step 0 finishes (include the numbers), each condition finishes, anything fails or you change code or settings, and when you have a question. Start each comment with `[cluster agent]`. Replies are not instant, so unless you must stop (a failed Step 0, or a version change is needed), carry on with the next step the person you are working for has approved. The thread is public: never include tokens, hostnames, user names or file paths from the cluster. If there is no GitHub login, give these updates to the person you are working for to forward.
