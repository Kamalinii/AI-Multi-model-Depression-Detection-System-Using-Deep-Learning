import cv2
import mediapipe as mp
from transformers import pipeline
from PIL import Image

class VisualDepressionDetector:
    def __init__(self):
        """
        Initializes the Visual Emotion Recognition model.
        Uses a pre-trained Vision Transformer (ViT) model for facial expression recognition.
        Model: 'dima806/facial_emotions_image_detection' (or similar FER model on HF)
        Detects emotions like: Sadness, Anger, Surprise, Fear, Happiness, Disgust, Neutral.
        """
        print("Loading Visual Emotion Model...")
        try:
            # Load pipeline for image classification
            self.classifier = pipeline("image-classification", model="dima806/facial_emotions_image_detection")
            
            # Initialize MediaPipe Face Mesh for face detection/cropping (optional but good for focus)
            try:
                self.mp_face_detection = mp.solutions.face_detection
                self.face_detection = self.mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
            except AttributeError:
                 print("Warning: mediapipe.solutions not found. Face cropping will be disabled.")
                 self.face_detection = None

            print("Visual Model loaded successfully.")
        except Exception as e:
            print(f"Error loading visual model: {e}")
            raise

    def detect_face(self, image_path):
        """
        Detects and crops the face from an image.
        Returns PIL Image of the face.
        """
        image = cv2.imread(image_path)
        if image is None:
            return None
            
        if self.face_detection is None:
            return None

        results = self.face_detection.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        if not results.detections:
            print("No face detected.")
            return None

        # Crop the first detected face
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box
            ih, iw, _ = image.shape
            x, y, w, h = int(bboxC.xmin * iw), int(bboxC.ymin * ih), int(bboxC.width * iw), int(bboxC.height * ih)
            
            # Ensure crop is within bounds
            x, y = max(0, x), max(0, y)
            w, h = min(iw - x, w), min(ih - y, h)
            
            face_img = image[y:y+h, x:x+w]
            return Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))

        return None

    def predict(self, image_path):
        """
        Predicts emotion from an image file.
        """
        # 1. Detect and Crop Face
        face_pil = self.detect_face(image_path)
        
        if face_pil is None:
            # Fallback: Try predicting on the whole image if face detection fails/is skipped
            try:
                face_pil = Image.open(image_path).convert("RGB")
            except:
                return None

        # 2. Predict Emotion
        results = self.classifier(face_pil)
        
        # Results is a list of dicts: [{'score': 0.99, 'label': 'sadness'}, ...]
        # Sort by score descending
        results = sorted(results, key=lambda x: x['score'], reverse=True)
        
        top_result = results[0]
        return {
            'label': top_result['label'],
            'score': top_result['score'],
            'all_scores': results
        }

if __name__ == "__main__":
    print("Visual Detector initialized.")
