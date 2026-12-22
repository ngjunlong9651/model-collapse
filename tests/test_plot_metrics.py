import json
from scripts.plot_metrics import generations_to_collapse, load_runs, summary_table

def rows(*accuracies):
    return [{"generation": i, "accuracy": a} for i, a in enumerate(accuracies)]

def test_collapse_is_first_generation_strictly_below_half_of_g0():
    # G1 sits exactly on the threshold, G3 recovers: neither changes the answer.
    assert generations_to_collapse(rows(0.28, 0.14, 0.13, 0.2)) == 2

def test_run_that_never_crosses_is_not_reached():
    assert generations_to_collapse(rows(0.28, 0.2, 0.15)) is None

def test_load_orders_rows_and_drops_halted_ones(tmp_path):
    run = tmp_path / "replace_none_seed7"
    run.mkdir()
    data = [{"generation": 1, "accuracy": 0.1}, {"generation": 0, "accuracy": 0.3},
            {"generation": 2, "halted": True}]
    (run / "metrics.jsonl").write_text("\n".join(map(json.dumps, data)) + "\n")
    runs = load_runs(tmp_path, seed=7)
    assert [r["generation"] for r in runs["replace_none"]] == [0, 1]
    assert load_runs(tmp_path, seed=8) == {}
    assert "| Replace | none | 1 | G1 | 0.100 |" in summary_table(runs)
