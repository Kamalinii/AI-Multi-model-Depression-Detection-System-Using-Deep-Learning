from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
import torch

class DepressionDetector:
    def __init__(self, model_name="nlptown/bert-base-multilingual-uncased-sentiment"):
        """
        Initializes the multilingual depression detection model (using sentiment as a proxy).
        Model: nlptown/bert-base-multilingual-uncased-sentiment
        Output: 1-5 stars (1=Very Negative/Depressed, 5=Very Positive)
        """
        print(f"Loading model: {model_name}...")
        self.device = 0 if torch.cuda.is_available() else -1
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.classifier = pipeline("sentiment-analysis", model=self.model, tokenizer=self.tokenizer, device=self.device)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise

    def predict(self, text):
        """
        Predicts sentiment/depression likelihood.
        Returns:
            list: [{'label': '1 star', 'score': 0.95}, ...]
        """
        if isinstance(text, str):
            text = [text]
        
        # Detect and translate if needed (Indic support: hi, ta, te)
        from deep_translator import GoogleTranslator
        
        translated_texts = []
        for t in text:
            try:
                # Basic check: if non-ascii, translate to English
                # This ensures Hindi/Tamil/Telugu are processed with high accuracy model
                if any(ord(c) > 127 for c in t):
                    print(f"Translating: {t}")
                    trans = GoogleTranslator(source='auto', target='en').translate(t)
                    print(f"Translated to: {trans}")
                    translated_texts.append(trans)
                else:
                    translated_texts.append(t)
            except Exception as e:
                print(f"Translation error: {e}")
                translated_texts.append(t)

        try:
            results = self.classifier(translated_texts, truncation=True, max_length=512)
            return results
        except Exception as e:
            print(f"Error during prediction: {e}")
            return []

if __name__ == "__main__":
    detector = DepressionDetector()
    sample_text = "I feel hopeless and I don't see a point in anything anymore."
    print(detector.predict(sample_text))
