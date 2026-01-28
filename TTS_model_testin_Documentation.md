# SpeechT5 Text-to-Speech (TTS) System Documentation

## Overview
This notebook implements **Text-to-Speech (TTS)** using Microsoft's SpeechT5 model. It converts text to natural-sounding audio.

---

## Installation & Setup

### Install Required Dependencies
```python
!pip install transformers datasets soundfile accelerate torch -q
```

**Packages:**
- **transformers**: Hugging Face models library
- **torch**: Deep learning framework
- **soundfile**: Audio file I/O (for saving .wav files)
- **datasets**: Data utility
- **accelerate**: Inference optimization

---

## How to Run

### Step 1: Device Detection
```python
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)
```

**What it does:**
- Checks if GPU (CUDA) is available
- GPU: ~50-100x faster
- CPU: Slower but works on any computer

---

### Step 2: Load Model Components
```python
from transformers import (
    SpeechT5Processor,
    SpeechT5ForTextToSpeech,
    SpeechT5HifiGan
)

MODEL_NAME = "microsoft/speecht5_tts"

processor = SpeechT5Processor.from_pretrained(MODEL_NAME)
model = SpeechT5ForTextToSpeech.from_pretrained(MODEL_NAME).to(device)
vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(device)

model.eval()
```

**What each component does:**

- **`SpeechT5Processor`**: Converts text to tokens
  - Tokenizes input text
  - Normalizes punctuation
  - Returns PyTorch tensors

- **`SpeechT5ForTextToSpeech`**: Main TTS model
  - Converts text tokens to acoustic features (melspectrograms)
  - Trained on speech data

- **`SpeechT5HifiGan`**: Vocoder
  - Converts acoustic features to audio waveform
  - Produces final audio output

- **`.to(device)`**: Moves to GPU/CPU

- **`model.eval()`**: Puts model in inference mode
  - Disables dropout
  - Ensures consistent predictions

---

### Step 3: Create Speaker Embedding
```python
speaker_embedding = torch.randn(1, 512).to(device)
```

**What it does:**
- Creates a 512-dimensional vector representing the speaker
- `torch.randn(1, 512)`: Random vector from normal distribution
- `.to(device)`: Moves to GPU/CPU
- Controls voice characteristics (pitch, timbre, etc.)

---

### Step 4: Create TextToSpeech Class
```python
import soundfile as sf

class TextToSpeech:

    def __init__(self, model, processor, vocoder, speaker_embedding, device):
        self.model = model
        self.processor = processor
        self.vocoder = vocoder
        self.speaker_embedding = speaker_embedding
        self.device = device

    def synthesize(self, text, output_file="output.wav"):
        inputs = self.processor(text=text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            speech = self.model.generate_speech(
                inputs["input_ids"],
                self.speaker_embedding,
                vocoder=self.vocoder
            )

        sf.write(output_file, speech.cpu().numpy(), samplerate=16000)

        return output_file
```

---

## How the `synthesize()` Method Works

### Step 1: Process Text
```python
inputs = self.processor(text=text, return_tensors="pt").to(self.device)
```

**What happens:**
- Converts text string to token IDs
- `return_tensors="pt"`: Returns PyTorch tensors
- `.to(self.device)`: Moves to GPU/CPU
- Output: Dictionary with `input_ids` and `attention_mask`

### Step 2: Disable Gradients
```python
with torch.no_grad():
```

**Why:**
- Disables gradient computation
- Saves ~50% memory
- Makes inference 2-3x faster
- Used only during inference, not training

### Step 3: Generate Speech
```python
speech = self.model.generate_speech(
    inputs["input_ids"],
    self.speaker_embedding,
    vocoder=self.vocoder
)
```

**Parameters:**
- `inputs["input_ids"]`: Tokenized text
- `self.speaker_embedding`: Speaker characteristics (1, 512) tensor
- `vocoder=self.vocoder`: Converts acoustic features to audio

**Process:**
1. Text encoder processes tokens
2. TTS decoder generates melspectrogram (acoustic features)
3. Vocoder converts melspectrogram to audio waveform
4. Result: Audio samples [-1, 1] range

### Step 4: Save Audio File
```python
sf.write(output_file, speech.cpu().numpy(), samplerate=16000)
```

**Parameters:**
- `output_file`: File path to save (default: "output.wav")
- `speech.cpu().numpy()`: Converts tensor to NumPy array
- `samplerate=16000`: 16kHz sample rate

**Output Format:**
- **File type**: WAV (PCM)
- **Channels**: Mono (1 channel)
- **Sample rate**: 16,000 Hz (16kHz)
- **Bit depth**: 16-bit
- **File size**: ~32KB per second

### Step 5: Return File Path
```python
return output_file
```

---

## Usage Examples (from notebook)

### Example 1: Create TTS Instance
```python
tts = TextToSpeech(
    model,
    processor,
    vocoder,
    speaker_embedding,
    device
)
```

### Example 2: Synthesize Text
```python
tts.synthesize("Hello, this is a professional text to speech system.")
```

**What happens:**
1. Takes text string as input
2. Converts to speech
3. Saves to "output.wav"
4. Returns file path

### Example 3: Play Audio in Notebook
```python
from IPython.display import Audio

Audio("output.wav")
```

**Displays:** Audio player in notebook for playback

---

## Understanding the Parameters

### Text Input
- **Type**: String of text
- **Length**: 1-500 words (longer = more time)
- **Format**: Normal text with punctuation
- **Supported**: English language

### Speaker Embedding
- **Type**: (1, 512) tensor
- **Purpose**: Controls voice characteristics
- **Effect**: Different embedding = different voice
- **Default**: Random vector

### Output File
- **Default name**: "output.wav"
- **Can be changed**: Pass custom filename to `synthesize()`
- **Format**: WAV file at 16kHz

---

## Key Components Explained

### Device Selection
```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```
- GPU (CUDA): Much faster
- CPU: Slower but works everywhere

### SpeechT5Processor
- Converts text to tokens the model understands
- Example: "Hello" → [1, 23, 445]

### SpeechT5 Model
- Converts text tokens to acoustic features
- Outputs: Melspectrogram (compression of audio)

### HiFi-GAN Vocoder
- Converts acoustic features to actual audio
- Produces high-quality waveform

### No Gradient Context
```python
with torch.no_grad():
```
- Disables automatic differentiation
- Saves memory and speeds up inference

### Softmax (implicit in model)
- Converts raw scores to probabilities
- Ensures meaningful audio features

---

## Summary

This notebook demonstrates:
1. Loading SpeechT5 model and vocoder
2. Creating speaker embedding for voice control
3. Converting text to audio waveform
4. Saving audio as WAV file (16kHz)
5. Playing audio in Jupyter notebook

**Key Features:**
- ✅ Converts text to natural speech
- ✅ Customizable speaker voice
- ✅ GPU-accelerated synthesis
- ✅ Saves to WAV audio files
- ✅ Easy-to-use API
