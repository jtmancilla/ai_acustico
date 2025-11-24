import os
from transformers import pipeline, AutoModelForAudioClassification, AutoFeatureExtractor

def download_model():
    model_id = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
    output_dir = os.path.join("models", "wav2vec2-emotion")
    
    print(f"Downloading {model_id}...")
    
    # Create directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Download and save model and feature extractor
    try:
        model = AutoModelForAudioClassification.from_pretrained(model_id)
        feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
        
        model.save_pretrained(output_dir)
        feature_extractor.save_pretrained(output_dir)
        
        print(f"Model saved to {output_dir}")
    except Exception as e:
        print(f"Error downloading model: {e}")

if __name__ == "__main__":
    download_model()
