import os
import time
import numpy as np
import sounddevice as sd
import librosa
import cv2
from tensorflow.keras.models import load_model
from vision_detection import AmbulanceVision

def capture_and_predict(model, sr=22050, duration=3, target_shape=(128, 128), threshold=0.85):
    """Captures audio from microphone and makes a prediction."""
    print("\nListening for 3 seconds...")
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1)
    sd.wait()
    audio = audio.flatten()
    
    # Create Mel Spectrogram
    spectrogram = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
    s_db = librosa.power_to_db(spectrogram, ref=np.max)
    
    # Normalize
    s_db_norm = (s_db - s_db.min()) / (s_db.max() - s_db.min())
    
    # Resize
    resized_spec = cv2.resize(s_db_norm, target_shape)
    input_data = resized_spec.reshape(1, target_shape[0], target_shape[1], 1)
    
    # Predict
    prediction = model.predict(input_data, verbose=0)
    prob = prediction[0][0] # Assuming index 0 is ambulance
    
    return prob

def run_realtime_detection(model_path='models/siren_model.h5', threshold=0.70):
    print(f"Loading model from {model_path}...")
    if not os.path.exists(model_path):
        print(f"Error: Model file {model_path} not found. Please train the model first.")
        return
        
    model = load_model(model_path)
    vision = AmbulanceVision()
    print("Real-time detection with Multi-Modal Confirmation started.")
    print("Logic: Audio Detection + Visual Verification.")
    print("Press Ctrl+C to stop.")
    
    consecutive_detections = 0
    REQUIRED_CONSECUTIVE = 2
    
    try:
        while True:
            prob = capture_and_predict(model, threshold=threshold)
            
            if prob > threshold:
                consecutive_detections += 1
                print(f"Potential Siren! (Confidence: {prob:.2f}, Count: {consecutive_detections})")
                
                if consecutive_detections >= REQUIRED_CONSECUTIVE:
                    print("🔔 Siren Pattern Confirmed! Initializing Visual Verification...")
                    
                    if vision.confirm_ambulance(timeout_secs=40):
                        print("🚨 AMBULANCE SIREN DETECTED & VISUALLY CONFIRMED 🚑")
                        # You could trigger traffic lights here
                    else:
                        print("⚠️ False Alarm: Siren heard but no ambulance seen on camera.")
                    
                    # Reset counter after a confirmation attempt (success or fail)
                    consecutive_detections = 0
            else:
                if consecutive_detections > 0:
                    print(f"Normal Sound (Confidence: {prob:.2f}). Resetting counter.")
                else:
                    print(f"Normal Traffic Sound (Confidence: {prob:.2f})")
                consecutive_detections = 0
            
            time.sleep(0.5) # Short pause between windows
            
    except KeyboardInterrupt:
        print("\nDetection stopped.")

if __name__ == "__main__":
    run_realtime_detection()
