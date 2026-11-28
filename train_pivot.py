"""Bounded SFT pilot for BotPsy. Run in a CUDA Molab session."""
import argparse
import hashlib
import json
from pathlib import Path

MODEL = "qvac/BotPsy-0.8B"
SOURCES = [
    "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1",
    "nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1",
]

def normalize(row):
    request = row["responses_create_params"]
    action = row["expected_action"]
    if not isinstance(request, dict) or not isinstance(action, dict):
        return None
    history = []
    for item in request.get("input") or []:
        if not isinstance(item, dict) or item.get("role") not in ("system", "user", "assistant"):
            return None
        content = item.get("content")
        if not isinstance(content, str):
            return None
        history.append({"role": item["role"], "content": content})
    if not history or history[-1]["role"] != "user":
        return None
    tools = [
        {"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters") if k in t}}
        for t in request.get("tools") or []
        if isinstance(t, dict) and t.get("type") == "function" and "name" in t
    ]
    if action.get("type") != "function_call" or action.get("name") not in {t["function"]["name"] for t in tools}:
        return None
    args = action.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if not isinstance(args, dict):
        return None
    target = {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": action["name"], "arguments": args}}
    ]}
    return history, tools, target

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--rows", type=int, default=384, help="Accepted rows per dataset")
    opt = parser.parse_args()
    import torch
    from datasets import Dataset, load_dataset
    from huggingface_hub import HfApi
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with BF16 support is required")
    if opt.steps < 1 or opt.rows < 32:
        raise ValueError("Use at least one step and 32 rows per dataset")
    opt.output.mkdir(parents=True, exist_ok=False)
    api = HfApi()
    revision = api.model_info(MODEL).sha
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    data = {"train": [], "validation": []}
    provenance = {"model": MODEL, "revision": revision, "sources": {}, "steps": opt.steps,
                  "gpu": torch.cuda.get_device_name(0), "seed": 42}
    for source in SOURCES:
        pin = api.dataset_info(source).sha
        provenance["sources"][source] = pin
        count = 0
        for row in load_dataset(source, revision=pin, split="train", streaming=True).shuffle(seed=42, buffer_size=512).take(30000):
            sample = normalize(row)
            if sample is None or row.get("trajectory_id") is None:
                continue
            history, tool_menu, target = sample
            prompt = tokenizer.apply_chat_template(history, tools=tool_menu, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            full = tokenizer.apply_chat_template(history + [target], tools=tool_menu, tokenize=False, enable_thinking=False)
            if full.startswith(prompt):
                completion = full[len(prompt):]
            else:
                assistant_marker = "<|im_start|>assistant\n"
                before, marker, completion = full.rpartition(assistant_marker)
                if not marker or not prompt.startswith(before + marker):
                    continue
                prompt = before + marker
            if "<tool_call>" not in completion:
                continue
            prefix_ids = tokenizer.encode(prompt, add_special_tokens=False)
            target_ids = tokenizer.encode(completion, add_special_tokens=False)
            if not target_ids or len(prefix_ids) + len(target_ids) > 2048:
                continue
            key = f"{source}:{row['trajectory_id']}"
            split = "validation" if hashlib.sha256(key.encode()).digest()[0] < 32 else "train"
            data[split].append({"input_ids": prefix_ids + target_ids, "labels": [-100] * len(prefix_ids) + target_ids})
            count += 1
            if count >= opt.rows:
                break
        if count < opt.rows:
            raise RuntimeError(f"{source}: accepted only {count}/{opt.rows} examples")
    if min(map(len, data.values())) < 8:
        raise RuntimeError("Insufficient accepted examples in at least one split")
    provenance["split_counts"] = {k: len(v) for k, v in data.items()}
    provenance["split_sha256"] = {k: hashlib.sha256(json.dumps(v).encode()).hexdigest() for k, v in data.items()}
    (opt.output / "manifest.json").write_text(json.dumps(provenance, indent=2))
    print(provenance, flush=True)

    def collate(rows):
        length = max(len(r["input_ids"]) for r in rows)
        def pad(key, value):
            return torch.tensor([r[key] + [value] * (length - len(r[key])) for r in rows])
        return {
            "input_ids": pad("input_ids", tokenizer.pad_token_id or tokenizer.eos_token_id),
            "labels": pad("labels", -100),
            "attention_mask": torch.tensor([[1] * len(r["input_ids"]) + [0] * (length - len(r["input_ids"])) for r in rows]),
        }
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=revision, dtype=torch.bfloat16)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    args = TrainingArguments(output_dir=str(opt.output), max_steps=opt.steps, per_device_train_batch_size=2,
                             per_device_eval_batch_size=2, gradient_accumulation_steps=4, learning_rate=1e-4,
                             bf16=True, logging_steps=5, save_steps=max(1, opt.steps // 4), save_total_limit=2,
                             seed=42, report_to="none")
    trainer = Trainer(model=model, args=args, train_dataset=Dataset.from_list(data["train"]),
                      eval_dataset=Dataset.from_list(data["validation"]), data_collator=collate)
    with model.disable_adapter():
        baseline = trainer.evaluate(metric_key_prefix="baseline")
    trainer.train()
    adapted = trainer.evaluate(metric_key_prefix="adapted")
    path = opt.output / "adapter"
    trainer.save_model(str(path))
    tokenizer.save_pretrained(path)
    model.delete_adapter("default")
    reloaded = PeftModel.from_pretrained(model.get_base_model(), path)
    trainer.model = reloaded
    trainer.model_wrapped = reloaded
    reload_metrics = trainer.evaluate(metric_key_prefix="reload")
    metrics = {"baseline": baseline, "adapted": adapted, "reload": reload_metrics, "history": trainer.state.log_history}
    (opt.output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics, flush=True)

if __name__ == "__main__":
    main()
