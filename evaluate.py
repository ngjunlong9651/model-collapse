from __future__ import annotations
from data import extract_answer, load_gsm8k
from generate import generate_synthetic

def evaluate_accuracy(adapter_path: str, n_test: int = 200, seed: int | None = None) -> float:
    _, test = load_gsm8k()
    test_subset = test.select(range(n_test))
    predictions = generate_synthetic(adapter_path, test_subset["question"], seed=seed)
    correct = sum(
        extract_answer(p["answer"]) == extract_answer(g)
        for p, g in zip(predictions, test_subset["answer"])
    )
    return correct / n_test

def evaluate_probe(adapter_path: str, probe_questions: list[str],
                   seed: int | None = None) -> tuple[float, float]:
    """Diversity and length off one shared generation pass over the probe set --
    they used to reload the model separately for each metric."""
    results = generate_synthetic(adapter_path, probe_questions, seed=seed)
    answers = [extract_answer(r["answer"]) for r in results]
    answers = [a for a in answers if a is not None]
    diversity = len(set(answers)) / len(answers) if answers else 0.0
    lengths = [len(r["answer"].split()) for r in results]
    length = sum(lengths) / len(lengths) if lengths else 0.0
    return diversity, length
