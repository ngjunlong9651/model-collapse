from __future__ import annotations
import random
from abc import ABC, abstractmethod
from datasets import Dataset, concatenate_datasets

def _concat(parts: list[Dataset]) -> Dataset:
    """concatenate_datasets, but tolerant of empty parts -- a strict filter
    (e.g. verifier late in a collapsing run) can admit zero samples, and
    Dataset.from_list([]) has no columns to align with the others."""
    parts = [p for p in parts if len(p) > 0]
    if not parts:
        return Dataset.from_list([])
    return concatenate_datasets(parts) if len(parts) > 1 else parts[0]

class BufferPolicy(ABC):
    """Decides the training set D_t from the real data D_0 and every admitted
    synthetic set seen so far.

    Unlike the brief's sketch, each policy owns its own history instead of
    mutating a list passed in by the caller. update() is called exactly once
    per generation t >= 1, in order, with that generation's *already filtered*
    synthetic data. Because every policy (including Reservoir, via its seeded
    RNG) is a deterministic function of that call sequence, a resumed run can
    rebuild a policy's state by replaying the persisted per-generation
    synthetic sets through a fresh instance."""

    def __init__(self):
        self.history: list[Dataset] = []

    @abstractmethod
    def update(self, real_data: Dataset, new_synthetic: Dataset) -> Dataset:
        ...

class Replace(BufferPolicy):
    def update(self, real_data, new_synthetic):
        self.history.append(new_synthetic)
        return new_synthetic

class AccumulateAll(BufferPolicy):
    def update(self, real_data, new_synthetic):
        self.history.append(new_synthetic)
        return _concat([real_data] + self.history)

class SlidingWindow(BufferPolicy):
    """No real anchor -- pure recency-bounded synthetic buffer."""
    def __init__(self, W: int):
        super().__init__()
        self.W = W

    def update(self, real_data, new_synthetic):
        self.history.append(new_synthetic)
        return _concat(self.history[-self.W:])

class RealAnchorWindow(BufferPolicy):
    """Real anchor always kept in full, plus a bounded synthetic window."""
    def __init__(self, W: int):
        super().__init__()
        self.W = W

    def update(self, real_data, new_synthetic):
        self.history.append(new_synthetic)
        return _concat([real_data] + self.history[-self.W:])

class Reservoir(BufferPolicy):
    """Fixed-budget uniform sample (Algorithm R) over ALL synthetic data seen,
    real anchor always kept in full. Uses its own seeded RNG rather than the
    global `random` module so the reservoir's contents are reproducible per
    seed and reconstructible by replay on resume."""
    def __init__(self, budget: int, seed: int = 42):
        super().__init__()
        self.budget = budget
        self.rng = random.Random(seed)
        self.reservoir: list[dict] = []
        self.seen = 0
        self.features = None

    def update(self, real_data, new_synthetic):
        self.history.append(new_synthetic)
        if len(new_synthetic) > 0:
            self.features = new_synthetic.features
        for ex in new_synthetic:
            self.seen += 1
            if len(self.reservoir) < self.budget:
                self.reservoir.append(ex)
            else:
                # Keeps the new item with probability budget / seen.
                j = self.rng.randint(0, self.seen - 1)
                if j < self.budget:
                    self.reservoir[j] = ex
        # Rebuild with the synthetic sets' own schema, not one re-inferred from
        # python dicts, so it concatenates cleanly with real_data.
        sample = Dataset.from_list(self.reservoir, features=self.features) if self.reservoir else Dataset.from_list([])
        return _concat([real_data, sample])
