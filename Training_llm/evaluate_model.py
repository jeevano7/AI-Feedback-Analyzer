# filename: 4_evaluate_model.py

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import json
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

print("Starting Phase 4: Evaluating the Fine-Tuned Model...")

# --- 1. CONFIGURATION ---
BASE_MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"
ADAPTER_PATH = "./results/final_dual_task_model_adapter" # Path to your fine-tuned adapter
TEST_DATASET_PATH = "testing_dataset_v2.jsonl"

# --- 2. LOAD THE FINE-TUNED MODEL AND TOKENIZER ---
# We load the base model in 4-bit and then merge the adapter into it.

print("Loading base model and tokenizer...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    quantization_config=bnb_config,
    trust_remote_code=True,
    device_map="auto"
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

print(f"Loading fine-tuned adapter from: {ADAPTER_PATH}")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model = model.eval() # Set the model to evaluation mode

# --- 3. LOAD THE TEST DATASET ---
print(f"Loading test dataset from: {TEST_DATASET_PATH}")
test_dataset = load_dataset("json", data_files=TEST_DATASET_PATH, split="train")

# --- 4. RUN INFERENCE AND EVALUATION ---

# NEW, IMPROVED generate_prediction function

def generate_prediction(text_input):
    """Generates a prediction for a single text input."""
    system_prompt = """You are an expert text analysis assistant. Your task is to analyze user feedback and perform two actions:
1. Classify the text into ONE of the following categories: Bug Report, Complaint, Feature Request, Question, Positive Feedback.
2. Provide a concise, one-sentence summary of the user's main point.

You must respond with only a single, valid JSON object containing two keys: "category" and "summary"."""
    
    prompt = f"<|system|>\n{system_prompt}<|end|>\n<|user|>\n{text_input}<|end|>\n<|assistant|>\n"
    
    # --- CHANGE 1: Tokenizer settings ---
    # We explicitly tell the tokenizer NOT to add a special "beginning of sentence" token,
    # as our prompt format already handles this structure.
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    
    # --- CHANGE 2: Generation settings ---
    # This is the most important change. We tell the model to stop generating
    # once it produces the end-of-sequence token. This prevents it from rambling on
    # after it has produced the JSON output.
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        eos_token_id=tokenizer.eos_token_id,  # <--- CRITICAL FIX
        do_sample=False, # We want deterministic output, not random sampling
    )
    
    # The decoding and parsing logic remains the same, but will now be more reliable.
    raw_output = tokenizer.decode(outputs[0], skip_special_tokens=False) # Keep special tokens to find the end
    
    try:
        # We look for the content between <|assistant|> and <|end|>
        assistant_part = raw_output.split("<|assistant|>")[1]
        json_part = assistant_part.split("<|end|>")[0].strip()

        # Clean up potential markdown formatting that the model might add
        if json_part.startswith("```json"):
            json_part = json_part[7:]
        if json_part.endswith("```"):
            json_part = json_part[:-3]
        
        prediction = json.loads(json_part)
        return prediction
    except (IndexError, json.JSONDecodeError) as e:
        # This will help us debug if parsing still fails
        # print(f"\n--- PARSING FAILED ---")
        # print(f"Raw output: {raw_output}")
        # print(f"Error: {e}")
        # print(f"----------------------")
        return {"category": "Parsing Error", "summary": "Failed to parse model output."}

# --- Loop through the test set and get predictions ---
true_labels = []
predicted_labels = []

print("\nRunning model on the test set... (This will take a few minutes)")
for example in tqdm(test_dataset):
    text = example['text']
    true_category = example['category']
    
    prediction = generate_prediction(text)
    predicted_category = prediction.get('category', 'Parsing Error') # Use .get for safety
    
    true_labels.append(true_category)
    predicted_labels.append(predicted_category)

    # Optional: Print some examples as it runs
    if len(predicted_labels) % 10 == 0:
         print(f"\nText: {text[:80]}...")
         print(f"  -> True Category: {true_category}")
         print(f"  -> Predicted Category: {predicted_category}")
         print(f"  -> Predicted Summary: {prediction.get('summary', 'N/A')}")

# --- 5. CALCULATE AND DISPLAY METRICS ---
print("\n--- MODEL EVALUATION RESULTS ---")

# Overall Accuracy
accuracy = accuracy_score(true_labels, predicted_labels)
print(f"\nOverall Accuracy: {accuracy:.2%}")

# Detailed Classification Report (Precision, Recall, F1-Score)
print("\nClassification Report:")
# Get unique labels from both true and predicted to handle parsing errors
labels = sorted(list(set(true_labels) | set(predicted_labels)))
print(classification_report(true_labels, predicted_labels, labels=labels, zero_division=0))

# Confusion Matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(true_labels, predicted_labels, labels=labels)
cm_df = pd.DataFrame(cm, index=labels, columns=labels)

plt.figure(figsize=(10, 7))
sns.heatmap(cm_df, annot=True, fmt='g', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('Actual Category')
plt.xlabel('Predicted Category')
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
confusion_matrix_path = './results/confusion_matrix.png'
plt.savefig(confusion_matrix_path)
print(f"Confusion matrix saved to '{confusion_matrix_path}'")
plt.show()

print("\n🎉🎉🎉 Phase 4 is complete! You have scientifically validated your model's performance. 🎉🎉🎉")