# FLAN-T5 NLP Task Documentation

## Overview
This notebook implements **Text-to-Text Transfer Transformer (FLAN-T5)** using Hugging Face Transformers for NLP tasks.

---

## Installation & Setup

### Install Required Dependencies
```python
!pip install transformers torch accelerate sentencepiece -q
```

**Packages:**
- **transformers**: Hugging Face models library
- **torch**: Deep learning framework
- **accelerate**: Inference optimization
- **sentencepiece**: Tokenization library

---

## How to Run

### Step 1: Device Configuration & Load Model
```python
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

device = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_NAME = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)

model.eval()
```

**What each line does:**
- **`device`**: Detects GPU availability, uses GPU if available, CPU otherwise
- **`tokenizer`**: Converts text to tokens the model understands
- **`model`**: Loads pre-trained FLAN-T5 model from Hugging Face
- **`.to(device)`**: Moves model to GPU/CPU
- **`model.eval()`**: Puts model in evaluation mode (disables dropout, ensures consistent results)

---

### Step 2: Create T5NLP Class
```python
class T5NLP:

    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def generate(self, prompt, max_tokens=128):
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                num_beams=4
            )

        return tokenizer.decode(outputs[0], skip_special_tokens=True)
```

**How the `generate()` method works:**

1. **Tokenize Input**:
   - `prompt`: Input text describing the task
   - `return_tensors="pt"`: Returns PyTorch tensors
   - `truncation=True`: Cuts off text longer than 512 tokens
   - Result: Tensor of token IDs sent to GPU/CPU

2. **Generate Output**:
   - `with torch.no_grad()`: Disables gradient computation (faster inference, less memory)
   - `max_new_tokens=128`: Maximum length of generated text
   - `num_beams=4`: Uses beam search (explores 4 best paths instead of greedy selection)

3. **Decode Result**:
   - Converts token IDs back to human-readable text
   - `skip_special_tokens=True`: Removes special characters

---

## Parameter Effects

### `max_tokens` Parameter
- **Default**: 128
- **Effect**: Maximum length of generated text
- **Increase**: For longer outputs (summaries, explanations)
- **Decrease**: For shorter outputs (answers, sentiment)

### `num_beams` Parameter
- **Default**: 4
- **Effect**: Number of candidate sequences to track
- **How it works**: Instead of picking most likely token at each step, explores top 4 paths
- **Trade-off**: Higher num_beams = better quality but slower

---

## Task Examples (as in notebook)

### Example 1: Summarization
```python
t5 = T5NLP(model, tokenizer, device)

text = "Artificial intelligence is transforming healthcare by automating diagnosis and improving accuracy."

t5.generate(f"summarize: {text}")
```

**How it works:**
- Task prefix `"summarize: "` tells model to summarize
- Model compresses the input text

---

### Example 2: Translation
```python
t5.generate("translate English to French: I love machine learning")
```

**How it works:**
- Task prefix `"translate English to French: "` instructs translation
- Returns French translation

---

### Example 3: Sentiment Analysis
```python
t5.generate("sentiment: This movie is amazing!")
```

**How it works:**
- Task prefix `"sentiment: "` instructs sentiment analysis
- Returns sentiment label (positive, negative, neutral)

---

### Example 4: Question Answering
```python
context = "Python was created by Guido van Rossum."

t5.generate("question: Who created Python? context: " + context)
```

**How it works:**
- Task prefix `"question: {QUESTION} context: {CONTEXT}"`
- Extracts answer from provided context
- Returns: "Guido van Rossum"

---

## Key Components Explained

### Device Selection
```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```
- **GPU (CUDA)**: 10-100x faster
- **CPU**: Slower but works on any computer
- Automatically detects and selects available device

### Model Evaluation Mode
```python
model.eval()
```
- Disables dropout (randomness)
- Disables batch normalization training updates
- Ensures consistent, predictable outputs

### No Gradient Context
```python
with torch.no_grad():
```
- Disables automatic differentiation
- ~50% memory savings
- 2-3x faster inference
- Used only during inference, not training

---

## Summary

This notebook demonstrates:
1. Loading pre-trained FLAN-T5 model
2. Creating wrapper class for easy task execution
3. Performing summarization, translation, sentiment, and QA tasks
4. Using task prefixes to control model behavior
5. Customizing output length with `max_tokens`
