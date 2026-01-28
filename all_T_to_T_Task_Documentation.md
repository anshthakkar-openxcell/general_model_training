# FLAN-T5 NLP Task Documentation

## Overview
This notebook implements a **Text-to-Text Transfer Transformer (FLAN-T5)** model using Hugging Face Transformers. FLAN-T5 is a pretrained model that can handle multiple NLP tasks including summarization, translation, sentiment analysis, and question answering through a unified text-to-text interface.

---

## Model Information

### Model Name: `google/flan-t5-base`
- **Type**: Sequence-to-Sequence (Seq2Seq) Transformer
- **Size**: Base variant (220M parameters)
- **Architecture**: Encoder-Decoder
- **Purpose**: Instruction-following NLP tasks
- **Training**: Fine-tuned with instructions to follow task-specific prompts

---

## Installation & Setup

### Step 1: Install Required Dependencies
```python
!pip install transformers torch accelerate sentencepiece -q
```

**Package Details:**
- **transformers**: Hugging Face library containing pre-trained models
- **torch**: PyTorch deep learning framework (the backend)
- **accelerate**: Optimization library for faster inference
- **sentencepiece**: Tokenization library used by T5 model (quiet install with `-q` flag)

---

## Implementation Details

### Step 2: Device Configuration & Model Loading

```python
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

device = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_NAME = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)

model.eval()
```

**Component Breakdown:**

#### Device Detection
- **`device = "cuda" if torch.cuda.is_available() else "cpu"`**: 
  - Checks if GPU (CUDA) is available
  - Uses GPU for faster inference if available
  - Falls back to CPU if no GPU is present
  - **Impact**: GPU inference is 10-100x faster than CPU

#### Tokenizer
- **`AutoTokenizer.from_pretrained(MODEL_NAME)`**:
  - Automatically selects correct tokenizer for the model
  - Converts text strings to numerical tokens that the model understands
  - Uses SentencePiece vocabulary with ~32K tokens
  - **Purpose**: Bridge between human-readable text and model input

#### Model Loading
- **`AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)`**:
  - Loads pre-trained FLAN-T5 weights from Hugging Face Hub
  - `ForSeq2SeqLM` = designed for sequence-to-sequence tasks
  - Downloads ~990MB of model weights on first run
  - **`.to(device)`**: Moves model to GPU/CPU for inference

#### Model Evaluation Mode
- **`model.eval()`**:
  - Disables dropout layers
  - Disables batch normalization updates
  - Ensures deterministic, production-ready outputs
  - **Impact**: Reduces randomness, improves consistency

---

### Step 3: T5NLP Wrapper Class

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

#### **Constructor (`__init__`)**
- **Inputs**:
  - `model`: Pre-loaded FLAN-T5 model
  - `tokenizer`: Pre-loaded tokenizer matching the model
  - `device`: "cuda" or "cpu" string
- **Purpose**: Store references for use in generation methods

#### **Generate Method**

##### Tokenization
```python
inputs = self.tokenizer(
    prompt,
    return_tensors="pt",
    truncation=True
).to(self.device)
```

**Parameters:**
- **`prompt`**: Input text string describing the task
- **`return_tensors="pt"`**: Returns PyTorch tensors (not Python lists)
- **`truncation=True`**: Truncates inputs longer than 512 tokens (model max length)
- **`.to(self.device)`**: Moves tokenized tensors to GPU/CPU

**Returns**: Dictionary with keys:
- `input_ids`: Token indices (shape: 1 × sequence_length)
- `attention_mask`: Mask indicating real tokens vs padding (1s for real, 0s for padding)

##### Generation
```python
with torch.no_grad():
    outputs = self.model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        num_beams=4
    )
```

**Purpose of `with torch.no_grad()`:**
- Disables gradient computation
- Saves ~50% memory
- Makes inference 2-3x faster (not computing backpropagation)

**`generate()` Parameters:**

| Parameter | Value | Purpose | Impact |
|-----------|-------|---------|--------|
| `max_new_tokens` | 128 (default) | Maximum output length | Increase for longer answers, decrease for shorter. Too high wastes computation. |
| `num_beams` | 4 | Beam search width | Higher values (8, 10) = better quality but slower; lower (1-2) = faster but lower quality. |

**Beam Search Explanation:**
- **Concept**: Tracks top-K (4) most likely sequences at each step
- **Advantage**: Avoids greedy mistakes, finds higher-quality sequences
- **Tradeoff**: 4x slower than greedy decoding (num_beams=1)

##### Decoding
```python
return tokenizer.decode(outputs[0], skip_special_tokens=True)
```

- **`outputs[0]`**: Selects first (only) output sequence
- **`skip_special_tokens=True`**: Removes `<pad>`, `</s>`, `<unk>` tokens
- **Returns**: Human-readable text string

---

## Task Examples & Usage

### Example 1: Summarization
```python
t5 = T5NLP(model, tokenizer, device)

text = "Artificial intelligence is transforming healthcare by automating diagnosis and improving accuracy."

t5.generate(f"summarize: {text}")
```

**How it works:**
- The prompt `"summarize: {text}"` tells FLAN-T5 to perform summarization
- FLAN-T5 has been instruction-tuned to recognize these task prefixes
- Output will be a compressed version of the input text

**Task Prefix Format:** `{TASK}: {INPUT}`

---

### Example 2: Machine Translation
```python
t5.generate("translate English to French: I love machine learning")
```

**How it works:**
- Task prefix: `"translate English to French: "`
- Input: `"I love machine learning"`
- Output: French translation of the input text

**Expected Output:** `"J'aime l'apprentissage automatique"`

**Parameters Affecting Output:**
- **`max_tokens`**: Higher values allow longer translations with more nuance
- **`num_beams`**: Higher values produce more grammatically correct translations

---

### Example 3: Sentiment Analysis
```python
t5.generate("sentiment: This movie is amazing!")
```

**How it works:**
- Task prefix: `"sentiment: "` instructs the model to analyze sentiment
- Output will be sentiment label (e.g., "positive", "negative", "neutral")

**Common Output Formats:**
- `"positive"`, `"negative"`, `"neutral"`
- Or numerical representations

---

### Example 4: Question Answering
```python
context = "Python was created by Guido van Rossum."

t5.generate("question: Who created Python? context: " + context)
```

**How it works:**
- Task prefix: `"question: {QUESTION} context: {CONTEXT}"`
- Model extracts answer from context
- Uses span selection or generation depending on answer type

**Expected Output:** `"Guido van Rossum"`

**Parameter Considerations:**
- **`max_tokens`**: Keep reasonable (64-128) as answers should be concise
- **Context length**: If context exceeds 512 tokens (after tokenization), it gets truncated

---

## Parameter Tuning Guide

### `max_tokens` Parameter

**What it does**: Controls maximum length of generated text

**Values & Effects:**
| Value | Use Case | Pros | Cons |
|-------|----------|------|------|
| 32-64 | Short answers, sentiment | Fast, concise | Incomplete outputs |
| 128 (default) | Balanced tasks | Good quality, reasonable speed | May be too short for essays |
| 256+ | Long summaries, essays | Comprehensive outputs | Slower, more computational cost |

**How to set:**
- Start with 128
- If outputs get cut off, increase to 256
- If outputs are too verbose, decrease to 64

---

### `num_beams` Parameter

**What it does**: Beam search width for decoding

**Values & Effects:**
| Value | Speed | Quality | Use Case |
|-------|-------|---------|----------|
| 1 | Very Fast | Lower | Real-time applications |
| 2-4 | Balanced | Good | Most tasks (recommended) |
| 8+ | Slow | Better | High-quality content generation |

**How Beam Search Works:**
1. Generate first token: keep top 4 candidates
2. For each candidate, generate next token: keep top 4
3. Track 4 best sequences throughout
4. Return highest-probability sequence

**Trade-off Explanation:**
- `num_beams=1` (greedy): Picks most likely token at each step = FAST but shortsighted
- `num_beams=4`: Explores multiple paths = BETTER quality but 4x slower

---

## Advanced Usage Tips

### 1. Batch Processing Multiple Inputs
```python
texts = [
    "summarize: AI is transforming technology",
    "translate English to Spanish: Hello world"
]

results = [t5.generate(text) for text in texts]
```

**Performance Note**: Process in batches of 8-16 for GPU efficiency

### 2. Custom Task Formats
```python
# Any task FLAN-T5 was trained on works:
t5.generate("paraphrase: The cat sat on the mat")
t5.generate("simplify: Photosynthesis is the process...")
t5.generate("grammar: He go to school")
```

### 3. Controlling Output Length
```python
# Short answer
short_answer = t5.generate("question: What is AI?", max_tokens=20)

# Long answer
long_answer = t5.generate("question: What is AI?", max_tokens=256)
```

---

## Performance Considerations

### Memory Requirements
- **Model Size**: ~990MB on disk
- **GPU VRAM**: ~2-3GB (batch_size=1)
- **CPU RAM**: ~4-5GB

### Speed Benchmarks (approx)
- **GPU (CUDA)**: ~0.5-1 second per inference
- **CPU**: ~5-10 seconds per inference
- **Batch of 8 on GPU**: ~1.5-2 seconds total

### Optimization Tips
1. Use GPU if available (10-20x speedup)
2. Use batch processing (better throughput)
3. Lower `num_beams` for speed (1-2 for speed, 4-8 for quality)
4. Set `max_tokens` conservatively (only what you need)

---

## Common Issues & Solutions

| Issue | Cause | Solution |
|-------|-------|----------|
| Out of memory | Batch too large or GPU too small | Reduce batch size, use CPU, or lower max_tokens |
| Slow inference | Using CPU instead of GPU | Install CUDA/check device detection |
| Truncated output | max_tokens too low | Increase max_tokens |
| Poor quality | num_beams=1 or model size too small | Increase num_beams or use flan-t5-large |
| Irrelevant output | Wrong task prefix | Check format: "task: input" |

---

## Summary

This implementation provides a flexible wrapper around FLAN-T5 for multiple NLP tasks:
- **Simple API**: `t5.generate(prompt)` handles everything
- **Versatile**: Supports summarization, translation, sentiment, QA
- **Customizable**: Adjust `max_tokens` and `num_beams` for your needs
- **Production-Ready**: Uses `model.eval()` and `torch.no_grad()` for efficiency
- **Device-Aware**: Automatically uses GPU if available
