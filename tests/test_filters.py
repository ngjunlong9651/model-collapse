import pytest
from filters import (filter_none, filter_perplexity, filter_self_consistency,
                     filter_verifier, build_gold_lookup, admission_rate)

def s(q: str, ans: str) -> dict:
    return {"question": q, "answer": f"Some working.\n#### {ans}"}

def test_none_admits_everything_as_a_copy():
    samples = [s("a", "1"), s("b", "2")]
    out = filter_none(samples)
    assert out == samples and out is not samples

def test_verifier_admits_only_correct_answers():
    gold = build_gold_lookup({"question": ["a", "b", "c"],
                              "answer": ["#### 18", "#### 1,000", "#### 5"]})
    samples = [
        s("a", "18"),                      # correct
        s("b", "1000"),                    # correct, comma normalised away
        s("c", "6"),                       # wrong
        {"question": "c", "answer": "no number at all"},
        s("unknown", "18"),                # question not in D0
    ]
    out = filter_verifier(samples, gold_lookup=gold)
    assert [ex["question"] for ex in out] == ["a", "b"]

def test_self_consistency_keeps_one_majority_sample():
    samples = [s("a", "3"), s("a", "4"), s("a", "3"), s("a", "3"), s("a", "5")]
    out = filter_self_consistency(samples)
    assert out == [samples[0]]

def test_self_consistency_drops_ties():
    samples = [s("a", "3"), s("a", "4"), s("a", "3"), s("a", "4"), s("a", "5")]
    assert filter_self_consistency(samples) == []

def test_self_consistency_ignores_unextractable_votes():
    samples = [s("a", "3"), {"question": "a", "answer": "???"},
               {"question": "a", "answer": "???"}, s("a", "4"), s("a", "3")]
    assert filter_self_consistency(samples) == [samples[0]]
    assert filter_self_consistency([{"question": "b", "answer": "???"}] * 5) == []

def test_self_consistency_min_votes():
    samples = [s("a", "3"), s("a", "3"), s("a", "4"), s("a", "5"), s("a", "6")]
    assert filter_self_consistency(samples, min_votes=2) == [samples[0]]
    assert filter_self_consistency(samples, min_votes=3) == []

def test_self_consistency_max_per_question_and_multiple_questions():
    samples = [s("a", "3"), s("b", "7"), s("a", "3"), s("b", "7"), s("a", "1")]
    out = filter_self_consistency(samples, max_per_question=5)
    assert out == [samples[0], samples[2], samples[1], samples[3]]
    assert filter_self_consistency(samples) == [samples[0], samples[1]]

def test_perplexity_threshold():
    samples = [s(q, "1") for q in "abcd"]
    out = filter_perplexity(samples, perplexities=[1.5, 9.0, 2.0, 3.0], threshold=2.5)
    assert [ex["question"] for ex in out] == ["a", "c"]

def test_perplexity_admit_rate_keeps_lowest_in_input_order():
    samples = [s(q, "1") for q in "abcd"]
    out = filter_perplexity(samples, perplexities=[4.0, 1.0, 3.0, 2.0], admit_rate=0.5)
    assert [ex["question"] for ex in out] == ["b", "d"]

def test_perplexity_requires_exactly_one_criterion():
    samples = [s("a", "1")]
    with pytest.raises(AssertionError):
        filter_perplexity(samples, perplexities=[1.0])
    with pytest.raises(AssertionError):
        filter_perplexity(samples, perplexities=[1.0], threshold=2.0, admit_rate=0.5)

def test_admission_rate_is_per_question():
    assert admission_rate([{}] * 3, n_questions=10) == 0.3
    assert admission_rate([], n_questions=0) == 0.0


def test_self_consistency_admit_rate_keeps_most_agreed_questions():
    # q0: 5/5 agree, q1: 3/5, q2: 4/5, q3: no unique plurality (2-2-1).
    answers = {"q0": ["1"] * 5, "q1": ["2"] * 3 + ["8", "9"], "q2": ["3"] * 4 + ["7"],
               "q3": ["4", "4", "5", "5", "6"]}
    samples = [s(q, f"#### {a}") for q, cands in answers.items() for a in cands]
    kept = filter_self_consistency(samples, admit_rate=0.5)  # 0.5 * 4 questions = 2
    assert [ex["question"] for ex in kept] == ["q0", "q2"]
    # A target larger than the number of clear winners keeps all of them.
    kept = filter_self_consistency(samples, admit_rate=1.0)
    assert [ex["question"] for ex in kept] == ["q0", "q1", "q2"]

def test_random_filter_is_seeded_and_keeps_order():
    from filters import filter_random
    samples = [{"question": f"q{i}", "answer": str(i)} for i in range(100)]
    a = filter_random(samples, admit_rate=0.4, seed=1)
    assert len(a) == 40
    assert a == filter_random(samples, admit_rate=0.4, seed=1)
    assert a != filter_random(samples, admit_rate=0.4, seed=2)
    assert [int(ex["answer"]) for ex in a] == sorted(int(ex["answer"]) for ex in a)
