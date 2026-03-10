# filename: 3_fine_tune_dual_task_model.py (Final Version for Known-Good Environment)

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer
import json
import os

print("Starting Phase 3: Fine-Tuning with a Stable Environment...")

# --- 1. CONFIGURATION ---
MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"
TRAINING_DATASET = "training_dataset_v2.jsonl"
OUTPUT_DIR = "./results/final_dual_task_model_adapter"

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

USE_4BIT = True
BNB_4BIT_COMPUTE_DTYPE = "bfloat16"
BNB_4BIT_QUANT_TYPE = "nf4"

NUM_TRAIN_EPOCHS = 3
PER_DEVICE_TRAIN_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 2e-4
LOGGING_STEPS = 10
FP16_ENABLED = True

# --- 2. LOAD MODEL, TOKENIZER, AND CONFIGURE ---

bnb_config = BitsAndBytesConfig(
    load_in_4bit=USE_4BIT,
    bnb_4bit_quant_type=BNB_4BIT_QUANT_TYPE,
    bnb_4bit_compute_dtype=getattr(torch, BNB_4BIT_COMPUTE_DTYPE),
)

print(f"Loading base model: {MODEL_NAME}")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    trust_remote_code=True,
    device_map="auto"
)
model.config.use_cache = False

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    target_modules=LORA_TARGET_MODULES,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type="CAUSAL_LM",
)

print("Applying LoRA adapter to the model...")
model = get_peft_model(model, lora_config)

# --- 3. PREPARE THE DATASET ---

def format_prompt_dual_task(example):
    system_prompt = """You are an expert text analysis assistant. Your task is to analyze user feedback and perform two actions:
1. Classify the text into ONE of the following categories: Bug Report, Complaint, Feature Request, Question, Positive Feedback.
2. Provide a concise, one-sentence summary of the user's main point.
You must respond with only a single, valid JSON object containing two keys: "category" and "summary"."""
    user_message = example["text"]
    assistant_response = json.dumps({"category": example["category"], "summary": example["summary"]})
    full_prompt = f"<|system|>\n{system_prompt}<|end|>\n<|user|>\n{user_message}<|end|>\n<|assistant|>\n{assistant_response}"
    return {"prompt": full_prompt}

print(f"Loading and formatting dataset from: {TRAINING_DATASET}")
dataset = load_dataset("json", data_files=TRAINING_DATASET, split="train")
formatted_dataset = dataset.map(format_prompt_dual_task)

# --- 4. CONFIGURE AND RUN THE TRAINER ---

# `max_seq_length` is REMOVED from TrainingArguments for this specific library version.
training_arguments = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_TRAIN_EPOCHS,
    per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    learning_rate=LEARNING_RATE,
    logging_steps=LOGGING_STEPS,
    fp16=FP16_ENABLED,
    save_strategy="epoch",
    optim="paged_adamw_32bit",
)

# This is the correct SFTTrainer signature for the library versions in requirements.txt
trainer = SFTTrainer(
    model=model,
    args=training_arguments,
    train_dataset=formatted_dataset,
    peft_config=lora_config,
    dataset_text_field="prompt",
    max_seq_length=1024,
    tokenizer=tokenizer,
)

print("\n🚀🚀🚀 Starting the dual-task fine-tuning process! 🚀🚀🚀")
trainer.train()

print("\n✅ Dual-task fine-tuning complete!")

# --- 5. SAVE THE FINAL MODEL ---
print(f"Saving the fine-tuned model adapter to {OUTPUT_DIR}...")
trainer.save_model(OUTPUT_DIR)
print("Adapter saved successfully.")

print("\n🎉🎉🎉 Phase 3 is complete! Your advanced, dual-task LLM is ready. 🎉🎉🎉")