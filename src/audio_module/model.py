import librosa
import torch
import numpy as np
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2Processor

class AudioDepressionDetector:
    def __init__(self, model_name="superb/wav2vec2-base-superb-er"):
        """
        Initializes the Audio Emotion Recognition model.
        Using 'superb/wav2vec2-base-superb-er' (Emotion Recognition).
        Detects emotions like 'neu' (neutral), 'hap' (happy), 'sad', 'ang' (angry).
        High 'sad' or consistent 'neutral' (flat affect) can indicate depression.
        """
        print(f"Loading Audio Model: {model_name}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self.processor = Wav2Vec2Processor.from_pretrained(model_name)
            self.model = Wav2Vec2ForSequenceClassification.from_pretrained(model_name)
            self.model.to(self.device)
            print("Audio Model loaded successfully.")
        except Exception as e:
            print(f"Error loading audio model: {e}")
            raise

    def preprocess_audio(self, audio_path):
        """
        Loads and preprocesses audio file to 16kHz mono.
        """
        try:
            # Load audio (resample to 16kHz)
            y, sr = librosa.load(audio_path, sr=16000)
            return y
        except Exception as e:
            print(f"Error loading audio file {audio_path}: {e}")
            return None

    def predict(self, audio_path):
        """
        Predicts emotion from audio file.
        Returns:
            dict: { 'label': 'sad', 'score': 0.85, 'all_scores': {...} }
        """
        audio_input = self.preprocess_audio(audio_path)
        if audio_input is None:
            return None

        # Process input
        inputs = self.processor(audio_input, sampling_rate=16000, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(self.device)

        with torch.no_grad():
            logits = self.model(input_values).logits

        # Get probabilities
        scores = torch.nn.functional.softmax(logits, dim=1).cpu().detach().numpy()[0]
        
        # Map labels (Model specific)
        # The superb/wav2vec2-base-superb-er model labels are usually: 
        # 0: neu (neutral), 1: hap (happy), 2: ang (angry), 3: sad (sadness)
        # Let's verify with id2label if available, otherwise use standard mapping for this model.
        id2label = self.model.config.id2label
        if not id2label:
             id2label = {0: 'neutral', 1: 'happy', 2: 'angry', 3: 'sad'}

        results = {id2label[i]: float(scores[i]) for i in range(len(scores))}
        
        # Get top prediction
        top_label_id = np.argmax(scores)
        top_label = id2label[top_label_id]
        
        return {
            'label': top_label,
            'score': float(scores[top_label_id]),
            'all_scores': results
        }

if __name__ == "__main__":
    # Test (You need a sample .wav file for this to work)
    print("Audio Detector initialized. Run main.py with a .wav file path to test.")
