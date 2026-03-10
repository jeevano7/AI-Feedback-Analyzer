# filename: model_inference.py (Version 2.0 with Batch Processing)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import json

class FeedbackAnalyzer:
    def __init__(self, base_model_name, adapter_path):
        print("Initializing Feedback Analyzer...")
        self.base_model_name = base_model_name
        self.adapter_path = adapter_path
        self.model = None
        self.tokenizer = None
        self._load_model()

    def _load_model(self):
        """Loads the base model and merges the fine-tuned adapter."""
        print("Loading base model and tokenizer...")
        
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            quantization_config=bnb_config,
            trust_remote_code=True,
            device_map="auto"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_name, trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left" # Use left-padding for batch generation

        print(f"Loading fine-tuned adapter from: {self.adapter_path}")
        self.model = PeftModel.from_pretrained(base_model, self.adapter_path)
        self.model = self.model.eval()
        print("✅ Model loaded and ready.")
    
    def _create_prompt(self, text_input):
        system_prompt = """You are an expert text analysis assistant. Your task is to analyze user feedback and perform two actions:
1. Classify the text into ONE of the following categories: Bug Report, Complaint, Feature Request, Question, Positive Feedback.
2. Provide a concise, one-sentence summary of the user's main point.

You must respond with only a single, valid JSON object containing two keys: "category" and "summary"."""
        return f"<|system|>\n{system_prompt}<|end|>\n<|user|>\n{text_input}<|end|>\n<|assistant|>\n"

    def _parse_output(self, raw_output):
        try:
            assistant_part = raw_output.split("<|assistant|>")[1]
            json_part = assistant_part.split("<|end|>")[0].strip()

            if json_part.startswith("```json"):
                json_part = json_part[7:]
            if json_part.endswith("```"):
                json_part = json_part[:-3]
            
            prediction = json.loads(json_part)
            
            if 'category' not in prediction or 'summary' not in prediction:
                raise ValueError("JSON missing required keys.")
            return prediction
        except (IndexError, json.JSONDecodeError, ValueError) as e:
            return {"category": "Parsing Error", "summary": f"Failed to parse model output. Error: {e}"}

    def analyze(self, text_input):
        """Analyzes a single piece of text."""
        prompt = self._create_prompt(text_input)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        
        outputs = self.model.generate(
            **inputs, max_new_tokens=150, eos_token_id=self.tokenizer.eos_token_id, do_sample=False
        )
        
        raw_output = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
        return self._parse_output(raw_output)

    # In model_inference.py

# ... (rest of the file is the same) ...

    def analyze_batch(self, text_inputs):
        """Analyzes a batch of texts for higher throughput."""
        # --- ADD THIS LINE ---
        # This tells PyTorch to release any cached memory that is no longer in use.
        # It's a good practice before running a memory-intensive batch operation.
        torch.cuda.empty_cache()
        # ---------------------

        prompts = [self._create_prompt(text) for text in text_inputs]
        
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")

        outputs = self.model.generate(
            **inputs, max_new_tokens=150, eos_token_id=self.tokenizer.eos_token_id, do_sample=False
        )

        raw_outputs = self.tokenizer.batch_decode(outputs, skip_special_tokens=False)
        
        parsed_results = [self._parse_output(raw_output) for raw_output in raw_outputs]
        return parsed_results

# ... (the if __name__ == '__main__': part is the same) ...

# This allows you to test the script directly
if __name__ == '__main__':
    BASE_MODEL = "microsoft/Phi-3-mini-4k-instruct"
    ADAPTER = "./results/final_dual_task_model_adapter"
    
    analyzer = FeedbackAnalyzer(base_model_name=BASE_MODEL, adapter_path=ADAPTER)

    print("\n--- Testing BATCH analysis ---")
    test_comments = [
        "The app crashes when I upload a video.",
        "I wish there was a dark mode, my eyes hurt at night.",
        "Your new update is fantastic, everything feels so much smoother!"
    ]
    results = analyzer.analyze_batch(test_comments)
    
    for i, result in enumerate(results):
        print(f"\nInput Text: {test_comments[i]}")
        print(f"  -> Predicted Category: {result['category']}")
        print(f"  -> Predicted Summary: {result['summary']}")