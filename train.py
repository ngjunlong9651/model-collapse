from __future__ import annotations
import gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
from datasets import Dataset

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

LORA_CONFIG = LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
)

def fine_tune(train_dataset: Dataset, generation: int, output_dir: str,
              max_steps: int | None = None, seed: int = 42,
              return_stats: bool = False):
    """max_steps: fixed number of optimisation steps (Phase 2 uses this so
    compute is matched across buffer policies). None keeps the Phase 1
    behaviour of 2 epochs over whatever dataset it is given.
    return_stats: also return {"train_loss", "train_runtime", "steps"}."""
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16).to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token

    adapter_path = f"{output_dir}/gen_{generation}"
    training_args = SFTConfig(
        output_dir=adapter_path, num_train_epochs=2, max_steps=max_steps or -1,
        seed=seed, data_seed=seed,
        per_device_train_batch_size=4, gradient_accumulation_steps=4,
        learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.05,
        bf16=True, logging_steps=20, save_strategy="no",
        max_seq_length=512, report_to="wandb",
        gradient_checkpointing=True,
    )
    trainer = SFTTrainer(model=model, args=training_args,
                         train_dataset=train_dataset,
                         peft_config=LORA_CONFIG, processing_class=tokenizer)
    result = trainer.train()
    trainer.save_model(adapter_path)
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    if return_stats:
        return adapter_path, {"train_loss": result.training_loss,
                              "train_runtime": result.metrics["train_runtime"],
                              "steps": result.global_step}
    return adapter_path
