"""LoRA fine-tuning for Malte-style title generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

DEFAULT_BASE_MODEL = "dbmdz/german-gpt2"
DEFAULT_DATASET = Path("datasets/sample_malte_rides_train.jsonl")
DEFAULT_OUTPUT = Path("models/malte-title-v1")


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def format_example(record: dict) -> str:
    return f"{record['input']} {record['target']}"


def tokenize_function(examples: dict, tokenizer, max_length: int) -> dict:
    texts = [format_example({"input": i, "target": t}) for i, t in zip(examples["input"], examples["target"])]
    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding="max_length",
    )
    labels = []
    for input_ids, attention_mask in zip(tokenized["input_ids"], tokenized["attention_mask"]):
        label = input_ids.copy()
        for idx, mask in enumerate(attention_mask):
            if mask == 0:
                label[idx] = -100
        labels.append(label)
    tokenized["labels"] = labels
    return tokenized


def train(
    dataset_path: Path,
    output_dir: Path,
    base_model: str = DEFAULT_BASE_MODEL,
    epochs: int = 5,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    max_length: int = 128,
) -> Path:
    records = load_jsonl(dataset_path)
    if not records:
        raise ValueError(f"No records found in {dataset_path}")

    dataset = Dataset.from_list(records)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    model = AutoModelForCausalLM.from_pretrained(base_model)
    model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = min(tokenizer.eos_token_id or 0, len(tokenizer) - 1)
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["c_attn"],
    )
    model = get_peft_model(model, lora_config)

    tokenized = dataset.map(
        lambda batch: tokenize_function(batch, tokenizer, max_length),
        batched=True,
        remove_columns=dataset.column_names,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=2,
        learning_rate=learning_rate,
        logging_steps=5,
        save_strategy="epoch",
        report_to="none",
        fp16=torch.cuda.is_available(),
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()

    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(output_dir / "tokenizer")

    config = {
        "base_model": base_model,
        "dataset": str(dataset_path),
        "max_length": max_length,
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Malte title generator")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    if not args.dataset.exists():
        from ml.data.prepare_dataset import create_sample_dataset

        create_sample_dataset()

    output = train(args.dataset, args.output, base_model=args.base_model, epochs=args.epochs)
    print(f"Model saved to {output}")


if __name__ == "__main__":
    main()
