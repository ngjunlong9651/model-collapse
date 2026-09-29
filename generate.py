import gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
BATCH_SIZE = 64

def generate_synthetic(adapter_path: str, questions: list[str]) -> list[dict]:
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16).to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()

    results = []
    for i in range(0, len(questions), BATCH_SIZE):
        batch_questions = questions[i:i + BATCH_SIZE]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": q}],
                tokenize=False, add_generation_prompt=True)
            for q in batch_questions
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=256, do_sample=True,
                                 temperature=0.7, top_p=0.9,
                                 pad_token_id=tokenizer.eos_token_id)
        input_len = inputs["input_ids"].shape[1]
        for q, seq in zip(batch_questions, out):
            decoded = tokenizer.decode(seq[input_len:], skip_special_tokens=True)
            results.append({"question": q, "answer": decoded})

    del model, base
    gc.collect()
    torch.cuda.empty_cache()
    return results
