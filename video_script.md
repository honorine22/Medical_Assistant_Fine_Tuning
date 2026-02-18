# Demo Video Script: Medical AI Assistant

**Duration**: 5-7 Minutes

## 1. Introduction (0:00 - 1:00)
- **Visual**: Show the title slide or the GitHub repository `README.md`.
- **Script**:
    - "Hi, I'm [Your Name]. This is my project: a **Domain-Specific Medical AI Assistant**."
    - "The goal was to create a chatbot that can answer medical questions accurately."
    - "I used the **TinyLlama-1.1B** model and fine-tuned it on the **Medical Flashcards** dataset using **LoRA** (Low-Rank Adaptation) for efficiency."

## 2. Walkthrough of the Notebook (1:00 - 3:00)
- **Visual**: Open `Medical_Assistant_Fine_Tuning.ipynb` in Google Colab.
- **Script**:
    - "Here is the Jupyter Notebook used for training."
    - **Step 1 (Data)**: "First, I loaded the `medalpaca/medical_meadow_medical_flashcards` dataset from Hugging Face. You can see how I formatted the data into the ChatML template here." (Scroll to the preprocessing cell).
    - **Step 2 (Model)**: "I loaded the TinyLlama model with 4-bit quantization to fit on the free T4 GPU."
    - **Step 3 (LoRA)**: "Here is the LoRA configuration. I'm training only a small subset of parameters (r=16), which makes this very efficient."
    - **Step 4 (Training)**: "This is the training loop using the `SFTTrainer`. I trained for [X] epochs/steps."
    - **Step 5 (Evaluation)**: "Finally, I evaluated the model using quantitative metrics like ROUGE/BLEU and qualitative inference."

## 3. Web Interface Demo (3:00 - 5:00)
- **Visual**: Switch to the tab running the Gradio app (`app.py`).
- **Script**:
    - "To make this accessible, I built a simple web interface using Gradio."
    - "Let's ask it a few questions."
    - **Demo 1**: ask "What are the common symptoms of the flu?" -> Show the response.
    - **Demo 2**: ask "How should I treat a minor burn?" -> Show the response.
    - "As you can see, the model serves direct, relevant medical information, adhering to the style of the flashcards dataset."

## 4. Conclusion (5:00 - End)
- **Visual**: Show the `report_draft.md` or a key takeaway slide.
- **Script**:
    - "In conclusion, fine-tuning a small language model like TinyLlama allows for powerful domain-specific applications without needing massive hardware."
    - "The model learned to answer medical queries effectively."
    - "Thank you for watching!"
