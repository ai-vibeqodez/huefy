from pathlib import Path
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

MAX_SEQ_LENGTH = 256
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATA = "huefy.dataset/train.jsonl"
OUT_DIR = Path("huefy.model")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=False,
)
model = FastLanguageModel.get_peft_model(
    model,
    r=32,
    lora_alpha=64,
    target_modules="all-linear",
    lora_dropout=0.0,
    bias="none",
)

dataset = load_dataset("json", data_files=DATA, split="train")

def format_example(example):
    return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}

dataset = dataset.map(format_example)

args = SFTConfig(
    output_dir="outputs/huefy-lora",
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    num_train_epochs=3,
    learning_rate=2e-4,
    lr_scheduler_type="linear",
    warmup_steps=10,
    logging_steps=10,
    save_strategy="no",
    optim="adamw_8bit",
    bf16=True,
    dataset_text_field="text",
)

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=dataset,
    args=args,
)
trainer.train()

OUT_DIR.mkdir(parents=True, exist_ok=True)
model.save_pretrained_gguf(str(OUT_DIR), tokenizer, quantization_method="q4_k_m")

for f in OUT_DIR.glob("*.gguf"):
    if f.name != "huefy.q4_k_m.gguf":
        f.rename(OUT_DIR / "huefy.q4_k_m.gguf")
        break

print("Готово! Модель сохранена в huefy.model/huefy.q4_k_m.gguf")