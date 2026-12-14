import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel, PeftConfig

import utils.transport
import utils.session
# Model Configuration
BASE_MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_PATH = "./medical_assistant_adapter" # Path to the saved adapter

def load_model():
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token

    # Check device availability
    if torch.cuda.is_available():
        print("CUDA detected. Loading in 4-bit...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            quantization_config=bnb_config,
            device_map="auto"
        )
    else:
        print("CUDA not detected. Loading in full precision (CPU/MPS)...")
        # For Mac (MPS) or CPU, we skip bitsandbytes 4-bit quantization
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            device_map="auto"
        )

    # Try loading the adapter if available
    try:
        model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
        print("Loaded Fine-Tuned Adapter!")
    except Exception as e:
        print(f"Could not load adapter: {e}. Using base model.")
        model = base_model

    return model, tokenizer

# Load model and tokenizer
model, tokenizer = load_model()

def generate_response(message, history):
    # Format message for ChatML
    prompt = f"<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n"
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # Generate response
    outputs = model.generate(
        **inputs, 
        max_new_tokens=150, 
        do_sample=True, 
        temperature=0.7, 
        top_p=0.9
    )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the assistant's part (remove the prompt)
    response = response.split("<|im_start|>assistant\n")[-1].strip()
    return response

# Create Gradio Interface
chat_interface = gr.ChatInterface(
    fn=generate_response,
    title="Medical AI Assistant (TinyLlama + LoRA)",
    description="Ask medical questions. This model was fine-tuned on the Medical Flashcards dataset.",
    examples=[
        "What are the symptoms of diabetes?",
        "How can I treat a severe headache?",
        "What is the function of the heart?"
    ]
)

if __name__ == "__main__":
    chat_interface.launch()
