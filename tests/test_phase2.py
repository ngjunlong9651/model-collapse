import os
import pytest
from datasets import Dataset
import phase2
from phase2 import Settings, run_condition, CONDITIONS

N_Q = 40

def make_train():
    return Dataset.from_list([
        {"question": f"q{i}", "answer": f"work #### {i}"} for i in range(N_Q)])

class FakeBackend:
    """No GPU. Correct on the first `n_right` questions (by index), wrong on the
    rest. Self-consistency candidates: question i gets 5 samples whose votes
    for the right answer decrease with i, so ranking by votes is checkable."""
    def __init__(self, n_right=10):
        self.n_right = n_right
        self.trained_gens = []
        self.crash_at_gen = None

    def train(self, dataset, gen, out_dir, seed, steps):
        if self.crash_at_gen == gen:
            self.crash_at_gen = None
            raise RuntimeError("simulated crash")
        self.trained_gens.append(gen)
        os.makedirs(f"{out_dir}/gen_{gen}", exist_ok=True)
        return f"{out_dir}/gen_{gen}", {"train_loss": 0.1, "train_runtime": 1.0, "steps": steps}

    def generate(self, adapter, questions, k, seed):
        out = []
        for i, q in enumerate(questions):
            right = f"x #### {i}"
            for c in range(k):
                if k == 1:
                    out.append({"question": q, "answer": right if i < self.n_right else "x #### -1"})
                else:
                    votes = max(0, 5 - i // 4)  # earlier questions agree more
                    out.append({"question": q,
                                "answer": right if c < votes else f"x #### {-10 - c}"})
        return out

    def perplexities(self, adapter, samples):
        return [float(i) for i in range(len(samples))]

    def evaluate(self, adapter, n_test, probe_questions, seed):
        return 0.5, 0.5, 10.0

S = Settings(steps=4, n_test=4, n_probe=4, min_train_examples=1)

def run(name, tmp_path, backend=None, gens=3):
    backend = backend or FakeBackend()
    rows = run_condition(name, 42, gens, str(tmp_path), backend, S, train=make_train())
    return backend, rows

def test_conditions_cover_the_grid():
    assert len(CONDITIONS) == 14 + len(phase2.FIXED_RATES)
    assert list(CONDITIONS)[:2] == ["replace_none", "accumulate_all_none"]

def test_gen0_shared_across_conditions(tmp_path):
    b = FakeBackend()
    run("replace_none", tmp_path, b, gens=1)
    run("accumulate_all_none", tmp_path, b, gens=1)
    assert b.trained_gens.count(0) == 1

def test_verifier_admits_only_correct_and_buffer_sizes(tmp_path):
    b, rows = run("real_anchor_w3_verifier", tmp_path)
    assert [r["admitted"] for r in rows[1:]] == [10, 10, 10]
    assert [r["train_size"] for r in rows[1:]] == [N_Q + 10, N_Q + 20, N_Q + 30]
    assert all(r["admitted_correct_rate"] == 1.0 for r in rows[1:])

def test_sliding_window_has_no_anchor_and_caps_at_w(tmp_path):
    b, rows = run("sliding_window_w3_none", tmp_path, gens=5)
    assert [r["train_size"] for r in rows[1:]] == [N_Q, 2 * N_Q, 3 * N_Q, 3 * N_Q, 3 * N_Q]

def test_perplexity_and_consistency_match_verifier_count(tmp_path):
    for name in ("sliding_window_w3_perplexity", "sliding_window_w3_self_consistency"):
        _, rows = run(name, tmp_path / name, gens=2)
        assert all(r["target_admitted"] == r["admitted"] for r in rows[1:]), name
        assert rows[1]["target_admitted"] > 0

def test_fixed_rate_conditions_ignore_gold_answers(tmp_path):
    for filt, rate in phase2.FIXED_RATES.items():
        counts = []
        for n_right in (0, 10, N_Q):
            _, rows = run(f"sliding_window_w3_{filt}", tmp_path / f"{filt}{n_right}",
                          FakeBackend(n_right), gens=2)
            counts += [(r["target_admitted"], r["admitted"]) for r in rows[1:]]
        assert set(counts) == {(round(rate * N_Q),) * 2}, filt

def test_self_consistency_target_uses_per_question_rate(tmp_path):
    _, rows = run("sliding_window_w3_self_consistency", tmp_path, gens=1)
    r = rows[1]
    assert r["target_admitted"] == round(r["raw_correct_rate"] * N_Q)
    assert r["admitted"] <= N_Q

def test_reservoir_never_exceeds_budget(tmp_path, monkeypatch):
    monkeypatch.setitem(phase2.BUFFERS, "reservoir",
                        lambda seed: phase2.Reservoir(budget=15, seed=seed))
    _, rows = run("reservoir_none", tmp_path, gens=4)
    assert [r["train_size"] for r in rows[1:]] == [N_Q + 15] * 4

def test_resume_after_crash_matches_uninterrupted(tmp_path):
    _, clean = run("real_anchor_w3_verifier", tmp_path / "a", gens=4)
    b = FakeBackend()
    b.crash_at_gen = 3
    with pytest.raises(RuntimeError):
        run("real_anchor_w3_verifier", tmp_path / "b", b, gens=4)
    _, resumed = run("real_anchor_w3_verifier", tmp_path / "b", b, gens=4)
    key = lambda rows: [(r["generation"], r["admitted"], r["train_size"]) for r in rows if r["generation"] > 0]
    assert key(resumed) == key(clean)
    assert b.trained_gens.count(3) == 1

def test_halts_when_nothing_to_train_on(tmp_path):
    b = FakeBackend(n_right=0)
    rows = run_condition("sliding_window_w3_verifier", 42, 3, str(tmp_path), b, S,
                         train=make_train())
    assert rows[-1].get("halted") is True
    assert rows[-1]["generation"] == 1
    assert b.trained_gens == [0]
