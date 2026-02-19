# Multilingual Depression Detection System

This project implements a **Multilingual Depression Detection System** using Deep Learning (XLM-RoBERTa) and is designed to be expanded into a comprehensive **Multimodal System** incorporating Audio and Visual data.

## Features
- **Multilingual Support**: Detects depression indicators in text across multiple languages (English, Spanish, French, German, Portuguese, Italian).
- **Deep Learning Model**: Utilizes `malexandersalazar/xlm-roberta-base-cls-depression`, a fine-tuned XLM-RoBERTa model.
- **Easy Inference**: Simple Python API for text analysis.

## Project Architecture
```
depression detection/
├── data/               # Raw and processed datasets
├── models/             # Locally saved models (optional)
├── notebooks/          # Jupyter notebooks for experimentation
├── src/
│   ├── text_module/    # Text processing and inference logic
│   │   ├── model.py    # Model loader class
│   │   ├── preprocess.py # Text cleaning utilities
│   │   └── inference.py # Batch inference script
├── main.py             # CLI entry point for testing
├── requirements.txt    # Python dependencies
└── README.md           # Documentation
```

## Getting Started

### 1. Prerequisites
Ensure you have Python 3.8+ installed.

### 2. Installation
Install the required dependencies:
```bash
pip install -r requirements.txt
```
*Note: If you are running on a machine with a GPU, ensure you install the CUDA-enabled version of PyTorch.*

### 3. Usage
**To run the interactive web application:**
```bash
streamlit run app.py
```
This will launch the enhanced frontend on your local browser (usually at `http://localhost:8501`).

**To run the CLI test script:**
```bash
python main.py
```

### 4. How It Works
The system uses the Hugging Face `transformers` library to download and run the pre-trained model. 
- The model is automatically downloaded on the first run.
- It classifies text into labels (e.g., `LABEL_1` for depressed, `LABEL_0` for not depressed).

## Future Roadmap: Multimodal Integration
To expand this into a full multimodal system (Text + Audio + Vision), the following modules will be added:

### **Audio Module**
- **Goal**: Analyze speech patterns (tone, pitch, pauses) for depression markers.
- **Tools**: `librosa` (feature extraction), `opensmile`, PyTorch Audio.
- **Models**: WAV2VEC 2.0, HuBERT fine-tuned on emotion datasets (e.g., IEMOCAP).

### **Visual Module**
- **Goal**: Analyze facial expressions and body language.
- **Tools**: `OpenCV`, `MediaPipe` (for face landmarks).
- **Models**: ResNet or EfficientNet fine-tuned on FER-2013 (Facial Emotion Recognition).

## Data Sources
For training your own models, consider these datasets:
- **Text**: DAIC-WOZ (text transcripts), detecting-depression-in-tweets (Kaggle).
- **Audio/Video**: DAIC-WOZ (standard dataset for multimodal depression detection).

## Frontend Enhancements (v2.0)
The latest version includes a modern, engaging UI built with **Streamlit**, featuring:
- **Interactive Dashboard** with real-time analysis.
- **Multimodal Support**: Dedicated sections for Text, Audio, and Visual data.
- **Visual Feedback**: Confidence scores, color-coded results, and animated indicators.
- **Responsive Design**: Optimized for desktop and efficient usage.

## License
MIT
