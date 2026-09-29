from loop import run_experiment

if __name__ == "__main__":
    # loop.py's own __main__ runs replace before accumulate unconditionally
    # (loop.py:103-104). The replace regime is already complete (Gen 0-10,
    # see report.md) and its checkpoints were deliberately not uploaded to
    # this cloud instance -- calling loop.py directly here would make the
    # replace-regime resume-skip logic find nothing and retrain it from
    # scratch. This entrypoint runs only the regime we're actually resuming.
    run_experiment("accumulate", n_generations=10, output_dir="./runs/phase1_accumulate", seed=42)
