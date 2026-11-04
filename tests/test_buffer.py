from collections import Counter
import pytest
from datasets import Dataset
from data import format_for_sft
from buffer import Replace, AccumulateAll, SlidingWindow, RealAnchorWindow, Reservoir

R = 40  # mock real-data size
N = 10  # mock synthetic samples per generation

def mk(n: int, tag: str) -> Dataset:
    """n examples in the same schema loop.py trains on (question, answer,
    messages); `tag` in the question records which generation it came from."""
    rows = [{"question": f"{tag}-q{i}", "answer": f"#### {i}"} for i in range(n)]
    return Dataset.from_list(rows).map(format_for_sft)

def tags(ds: Dataset) -> Counter:
    return Counter(q.split("-")[0] for q in ds["question"])

REAL = mk(R, "real")

def run(policy, n_gens: int, n: int = N) -> list[Dataset]:
    return [policy.update(REAL, mk(n, f"g{t}")) for t in range(1, n_gens + 1)]

def test_replace_keeps_only_latest():
    outs = run(Replace(), 3)
    assert [len(d) for d in outs] == [N, N, N]
    assert tags(outs[-1]) == {"g3": N}

def test_accumulate_all_keeps_everything():
    outs = run(AccumulateAll(), 3)
    assert [len(d) for d in outs] == [R + N, R + 2 * N, R + 3 * N]
    assert tags(outs[-1]) == {"real": R, "g1": N, "g2": N, "g3": N}

def test_sliding_window_drops_real_and_old_gens():
    outs = run(SlidingWindow(W=3), 5)
    assert [len(d) for d in outs] == [N, 2 * N, 3 * N, 3 * N, 3 * N]
    assert tags(outs[-1]) == {"g3": N, "g4": N, "g5": N}

def test_real_anchor_window_keeps_real_plus_window():
    outs = run(RealAnchorWindow(W=3), 5)
    assert [len(d) for d in outs] == [R + N, R + 2 * N, R + 3 * N, R + 3 * N, R + 3 * N]
    assert tags(outs[-1]) == {"real": R, "g3": N, "g4": N, "g5": N}

def test_reservoir_fills_then_caps_at_budget():
    budget = 25
    outs = run(Reservoir(budget=budget, seed=0), 5)
    # 10, 20 synthetic seen fit under the budget; from 30 onward it is capped.
    assert [len(d) for d in outs] == [R + 10, R + 20, R + 25, R + 25, R + 25]
    assert tags(outs[-1])["real"] == R

def test_reservoir_never_exceeds_budget_over_many_generations():
    budget = 15
    policy = Reservoir(budget=budget, seed=1)
    for t in range(1, 51):
        out = policy.update(REAL, mk(N, f"g{t}"))
        assert len(policy.reservoir) <= budget
        assert len(out) == R + min(t * N, budget)
    assert policy.seen == 50 * N

def test_reservoir_is_uniform_over_all_generations():
    """Algorithm R should leave each generation with an equal expected share
    of the reservoir, not favour recent (or early) generations."""
    budget, n_gens, n_runs = 20, 10, 60
    totals = Counter()
    for seed in range(n_runs):
        policy = Reservoir(budget=budget, seed=seed)
        for t in range(1, n_gens + 1):
            policy.update(REAL, mk(N, f"g{t}"))
        totals.update(ex["question"].split("-")[0] for ex in policy.reservoir)
    expected = budget * n_runs / n_gens  # 120 per generation
    for t in range(1, n_gens + 1):
        assert abs(totals[f"g{t}"] - expected) < 0.25 * expected, totals

def test_reservoir_replay_is_deterministic_per_seed():
    """Resume relies on replaying persisted synthetic sets through a fresh
    instance and getting the identical reservoir back."""
    a = run(Reservoir(budget=15, seed=7), 6)[-1]
    b = run(Reservoir(budget=15, seed=7), 6)[-1]
    c = run(Reservoir(budget=15, seed=8), 6)[-1]
    assert a["question"] == b["question"]
    assert a["question"] != c["question"]

def test_output_concatenates_with_training_schema():
    out = run(Reservoir(budget=15, seed=0), 3)[-1]
    assert out.features == REAL.features

@pytest.mark.parametrize("policy", [SlidingWindow(W=3), RealAnchorWindow(W=3),
                                    Reservoir(budget=15), AccumulateAll()])
def test_empty_admitted_generation_is_tolerated(policy):
    """A strict filter can admit nothing in a generation."""
    empty = Dataset.from_list([])
    out1 = policy.update(REAL, empty)
    out2 = policy.update(REAL, mk(N, "g2"))
    expected_real = 0 if isinstance(policy, SlidingWindow) else R
    assert len(out1) == expected_real
    assert len(out2) == expected_real + N

def test_policies_do_not_share_history():
    a, b = AccumulateAll(), AccumulateAll()
    a.update(REAL, mk(N, "g1"))
    assert len(b.update(REAL, mk(N, "g1"))) == R + N
