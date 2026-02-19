from src.text_module.model import DepressionDetector
from src.text_module.preprocess import clean_text

def main():
    print("Initializing Multilingual Depression Detection System...")
    
    # 1. Load Model
    detector = DepressionDetector()

    # 2. Define Sample Texts (Multilingual)
    samples = [
        "I feel hopeless and I don't see a point in anything anymore.",  # English (Depressed)
        "Today is a beautiful day, full of joy and happiness!",       # English (Not Depressed)
        "Me siento muy triste y no tengo energía para nada.",           # Spanish (Depressed)
        "Estoy emocionado por el futuro, todo va a salir bien.",        # Spanish (Not Depressed)
        "Ich bin so müde vom Leben, alles ist dunkel.",                 # German (Depressed)
        "Je suis désespéré, la vie n'a plus de sens.",                  # French (Depressed)
    ]

    print("\n--- Running Predictions on Multilingual Text ---")
    
    for text in samples:
        # 3. Preprocess
        processed_text = clean_text(text)
        
        # 4. Predict
        # Returns [{'label': '1 star', 'score': 0.99}, ...]
        prediction_result = detector.predict(processed_text)[0] 
        
        label = prediction_result['label'] # e.g., '1 star' (very neg) to '5 stars' (very pos)
        score = prediction_result['score']
        
        # Simple Interpretation Mapping
        # 1-2 stars -> High Depression Risk
        # 3 stars   -> Neutral/Moderate
        # 4-5 stars -> Low Depression Risk (Happy/Positive)
        
        interpretation = "UNKNOWN"
        if label in ['1 star', '2 stars']:
            interpretation = "High Depression Indication (Negative Sentiment)"
        elif label == '3 stars':
            interpretation = "Neutral/Moderate"
        else:
            interpretation = "Low Depression Indication (Positive Sentiment)"

        print(f"Text: \"{text}\"")
        print(f"Prediction: {label} -> {interpretation} (Confidence: {score:.4f})\n")

    print("\n--- Audio Depression Detection (Feature Preview) ---")
    data_dir = "data"
    audio_path = f"{data_dir}/test_audio.wav"
    try:
        from src.audio_module.model import AudioDepressionDetector
        audio_detector = AudioDepressionDetector() 
        result = audio_detector.predict(audio_path)
        print(f"File: {audio_path}")
        print(f"Prediction: {result['label']} (Warning: Synthetic tone used for test - result is meaningless)")
    except Exception as e:
        print(f"Audio Module Error: {e}")

    print("\n--- Visual Depression Detection (Feature Preview) ---")
    image_path = f"{data_dir}/test_face.jpg"
    try:
        from src.image_module.model import VisualDepressionDetector
        visual_detector = VisualDepressionDetector() 
        result = visual_detector.predict(image_path)
        print(f"File: {image_path}")
        if result:
            print(f"Top Emotion: {result['label']} (Confidence: {result['score']:.4f})")
            # Depression Check
            if result['label'] in ['sadness', 'fear', 'disgust']:
                print("-> High Indication of Distress/Depression")
            elif result['label'] == 'neutral':
                print("-> Neutral/Flat Affect (Monitor)")
            else:
                print("-> Likely Positive State")
        else:
            print("No face detected or error processing image.")
    except Exception as e:
        print(f"Visual Module Error: {e}")

    print("\n--- System Ready for Further Input ---")
    print("Multimodal System Initialized: Text (Ready), Audio (Ready), Visual (Ready).") 

if __name__ == "__main__":
    main()
