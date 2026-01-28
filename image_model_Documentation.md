# Vision Transformer Image Classification Documentation

## Overview
This notebook implements **Image Classification** using Vision Transformer (ViT) from Google.

---

## Installation & Setup

### Install Required Dependencies
```python
!pip install transformers torch pillow accelerate -q
```

**Packages:**
- **transformers**: Hugging Face models library
- **torch**: Deep learning framework
- **pillow**: Image processing library
- **accelerate**: Inference optimization

---

## How to Run

### Step 1: Device Detection
```python
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
```

**What it does:**
- Checks if GPU (CUDA) is available
- Uses GPU if available (much faster)
- Falls back to CPU otherwise

---

### Step 2: Load Model & Processor
```python
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_NAME = "google/vit-base-patch16-224"

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForImageClassification.from_pretrained(MODEL_NAME).to(device)

model.eval()
```

**What each component does:**

- **`AutoImageProcessor`**: Prepares images for model
  - Resizes to 224×224 pixels
  - Normalizes pixel values
  - Converts to PyTorch tensors

- **`AutoModelForImageClassification`**: Loads pre-trained ViT model
  - Trained on ImageNet (1000 classes)
  - `.to(device)`: Moves to GPU/CPU

- **`model.eval()`**: Puts model in inference mode
  - Disables dropout
  - Ensures consistent predictions

---

### Step 3: Create ImageClassifier Class
```python
from PIL import Image
import torch.nn.functional as F

class ImageClassifier:

    def __init__(self, model, processor, device):
        self.model = model
        self.processor = processor
        self.device = device

    def predict(self, image_paths):
        images = [Image.open(p).convert("RGB") for p in image_paths]

        inputs = self.processor(images=images, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        probs = F.softmax(outputs.logits, dim=1)

        results = []

        for p in probs:
            idx = p.argmax().item()
            label = self.model.config.id2label[idx]
            conf = float(p[idx])
            results.append((label, conf))

        return results
```

---

## How the `predict()` Method Works

### Step 1: Load Images
```python
images = [Image.open(p).convert("RGB") for p in image_paths]
```

- Opens image files from paths
- Converts all to RGB format
- Handles different formats (JPG, PNG, etc.)

### Step 2: Preprocess Images
```python
inputs = self.processor(images=images, return_tensors="pt").to(self.device)
```

**What happens:**
- Resizes all images to 224×224
- Normalizes pixel values
- Converts to PyTorch tensors
- Moves to GPU/CPU

### Step 3: Run Model
```python
with torch.no_grad():
    outputs = self.model(**inputs)
```

**`with torch.no_grad()`:**
- Disables gradient computation
- Saves ~50% memory
- Makes inference 2-3x faster
- Used only during inference

### Step 4: Convert to Probabilities
```python
probs = F.softmax(outputs.logits, dim=1)
```

- Converts raw model scores (logits) to probabilities
- Results in probabilities [0, 1] for each of 1000 ImageNet classes
- All probabilities sum to 1

### Step 5: Extract Results
```python
for p in probs:
    idx = p.argmax().item()           # Find highest probability class
    label = self.model.config.id2label[idx]  # Get class name
    conf = float(p[idx])              # Get confidence score
    results.append((label, conf))
```

**Returns:** List of tuples `(class_name, confidence_score)`

Example output:
```
[('tabby cat', 0.876)]
```

---

## Usage Example (from notebook)

### Step 4: Upload Image & Predict
```python
from google.colab import files
files.upload()
```

This opens a file upload dialog to upload images to the notebook.

### Step 5: Run Prediction
```python
clf = ImageClassifier(model, processor, device)

clf.predict(["cat.jpeg"])
```

**What it does:**
1. Creates classifier instance
2. Loads image from path
3. Predicts class and confidence
4. Returns: `[('class_name', 0.xxx)]`

---

## Understanding the Parameters

### Image Input
- **Path**: File path to image (JPG, PNG, BMP supported)
- **Format**: Automatically converted to RGB
- **Size**: Resized to 224×224 by processor

### Model Output
- **Predictions**: 1000 ImageNet classes
- **Format**: Class name (e.g., "tabby cat")
- **Confidence**: Probability 0-1 (1.0 = 100% confident)

---

## Key Components Explained

### Device Selection
```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```
- **GPU**: ~20-50x faster than CPU
- **CPU**: Works on any computer but slower

### Image to RGB Conversion
```python
Image.open(p).convert("RGB")
```
- Converts grayscale → RGB (repeats channel 3 times)
- Converts RGBA → RGB (removes transparency)
- Already RGB images pass through unchanged

### Softmax
- Converts raw scores to probabilities
- Ensures all probabilities sum to 1
- Mathematical: $\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}$

### argmax
- Finds the index of highest probability
- `.item()` converts tensor to Python number

---

## Summary

This notebook demonstrates:
1. Loading Vision Transformer image classification model
2. Preprocessing images for the model
3. Running inference on images
4. Getting class predictions and confidence scores
5. Handling device selection (GPU/CPU) automatically
