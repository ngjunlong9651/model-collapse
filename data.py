from __future__ import annotations
from datasets import load_dataset
import re

def load_gsm8k():
    ds = load_dataset("openai/gsm8k", "main")
    return ds["train"], ds["test"]

def format_for_sft(example):
    return {
        "messages": [
            {"role": "user", "content": example["question"]},
            {"role": "assistant", "content": example["answer"]},
        ]
    }

def extract_answer(text: str) -> str | None:
    match = re.search(r'####\s*(-?\d[\d,]*)', text)
    if match:
        return match.group(1).replace(",", "")
    nums = re.findall(r'-?\d[\d,]*', text)
    return nums[-1].replace(",", "") if nums else None
