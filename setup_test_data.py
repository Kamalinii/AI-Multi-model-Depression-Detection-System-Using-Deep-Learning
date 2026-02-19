import requests
import io
import soundfile as sf
import numpy as np
from PIL import Image

def download_sample_data():
    """
    Downloads sample image and generates a dummy audio file for testing.
    """
    data_dir = "data"
    
    print("--- Downloading/Generating Sample Data ---")

    # 1. Image: Download a sample 'sad face' image from a public URL
    # Using a generated placeholder or public domain image
    image_url = "https://raw.githubusercontent.com/microsoft/FERPlus/master/fer2013new/fer2013new.csv" 
    # Actually, let's use a known image URL that works.
    # Placeholder: A random face from Unsplash or similar (safe/SFW).
    # EfficientNet author's repo often has test images.
    # Let's try downloading the standard 'Lenna' or similar, but we need a face.
    # We'll use a specific open-source image URL for a face.
    
    # Using a generic face image URL (safe, open)
    try:
        # A sample image from standard computer vision datasets
        img_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e6/Sad_face_frown.svg/1200px-Sad_face_frown.svg.png" # Just a drawing, might not work well with real-face models.
        # Better: A real photo. 
        img_url = "https://images.pexels.com/photos/568021/pexels-photo-568021.jpeg?auto=compress&cs=tinysrgb&dpr=2&h=650&w=940" # A person looking sad
        
        response = requests.get(img_url, headers={'User-Agent': 'Mozilla/5.0'})
        if response.status_code == 200:
            img = Image.open(io.BytesIO(response.content))
            img_path = f"{data_dir}/test_face.jpg"
            img.save(img_path)
            print(f"✅ Saved sample image to {img_path}")
        else:
            print(f"❌ Failed to download image (Status: {response.status_code})")
    except Exception as e:
        print(f"❌ Error downloading image: {e}")

    # 2. Audio: Generate a synthetic sine wave audio (Tone) just to test the pipeline flow
    # It won't sound like a human, so the prediction will be random/neutral, 
    # but it verifies the code works without crashing.
    try:
        sr = 16000
        t = np.linspace(0, 3, sr * 3) # 3 seconds
        audio = 0.5 * np.sin(2 * np.pi * 440 * t) # 440Hz tone
        audio_path = f"{data_dir}/test_audio.wav"
        sf.write(audio_path, audio, sr)
        print(f"✅ Generated sample audio to {audio_path}")
    except Exception as e:
        print(f"❌ Error generating audio: {e}")

if __name__ == "__main__":
    download_sample_data()
