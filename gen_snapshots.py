import io
import json
import sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from data import load_gsm8k, extract_answer
from generate import generate_synthetic

_, test = load_gsm8k()
q = test[0]["question"]
gold = test[0]["answer"]

print("QUESTION:", q)
print("GOLD:", gold)

snapshots = []
for gen in range(8):
    adapter = f"./runs/phase1_replace/gen_{gen}"
    result = generate_synthetic(adapter, [q])[0]
    pred = extract_answer(result["answer"])
    correct = pred == extract_answer(gold)
    snapshots.append({
        "gen": gen,
        "answer": result["answer"],
        "extracted": pred,
        "correct": correct,
    })
    print(f"--- gen {gen} (extracted={pred}, correct={correct}) ---")
    print(result["answer"])
    print()
    with open("gen_snapshots.json", "w", encoding="utf-8") as f:
        json.dump({"question": q, "gold": gold, "gold_extracted": extract_answer(gold), "snapshots": snapshots}, f, indent=2)
