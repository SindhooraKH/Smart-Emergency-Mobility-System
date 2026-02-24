import os
import cv2
import numpy as np
import sounddevice as sd
import librosa
import threading
import time
from video_processor import VideoAmbulanceDetector

class LiveAmbulanceDetector:
    def __init__(self):
        print("Initializing Live AI Detector...")
        self.detector = VideoAmbulanceDetector()
        self.sr = 22050
        self.duration = 3
        self.is_running = True
        self.siren_active = False
        self.siren_expiry = 0
        self.last_capture_time = 0
        
        # Create captures directory if not exists
        os.makedirs('captures', exist_ok=True)
        
        # Start background audio thread
        self.audio_thread = threading.Thread(target=self._audio_listener, daemon=True)
        self.audio_thread.start()

    def _audio_listener(self):
        """Continuously listens to the microphone for sirens."""
        print("🎤 Audio Scanner Active: Listening for sirens...")
        while self.is_running:
            try:
                # Capture 3 seconds of audio
                recording = sd.rec(int(self.duration * self.sr), samplerate=self.sr, channels=1)
                sd.wait()
                audio = recording.flatten()
                
                # Check for siren
                # Create Mel Spectrogram (using local logic to avoid temp files if possible, 
                # but for consistency we use the detector's model)
                spectrogram = librosa.feature.melspectrogram(y=audio, sr=self.sr, n_mels=128)
                s_db = librosa.power_to_db(spectrogram, ref=np.max)
                s_db_norm = (s_db - s_db.min()) / (s_db.max() - s_db.min())
                resized_spec = cv2.resize(s_db_norm, (128, 128))
                spec_input = resized_spec.reshape(1, 128, 128, 1)
                
                prob = self.detector.audio_model.predict(spec_input, verbose=0)[0][0]
                
                if prob > self.detector.audio_threshold:
                    self.siren_active = True
                    self.siren_expiry = time.time() + 5 # Stay active for 5 seconds after hearing
                    print(f"🔔 SIREN DETECTED! (Confidence: {prob:.2f})")
                
                # Check for expiry
                if time.time() > self.siren_expiry:
                    self.siren_active = False
                    
            except Exception as e:
                print(f"Audio Error: {e}")
                time.sleep(1)

    def start_camera(self):
        print("📷 Camera Feed Starting...")
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open camera.")
            return

        cv2.namedWindow("Live AI Ambulance Detector", cv2.WINDOW_NORMAL)
        
        print("\n--- Live Monitoring Started ---")
        print("Press 'q' to exit.")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            h, w = frame.shape[:2]
            is_emergency = self.siren_active
            
            # 1. Vision Detection
            # Use adaptive threshold if siren is active
            current_conf = self.detector.vision_threshold - 0.15 if is_emergency else self.detector.vision_threshold
            results = self.detector.vision_model(frame, conf=current_conf, verbose=False)
            
            ambulance_found = False
            for result in results:
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    if class_id == 0: # Ambulance
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        
                        # Heuristic check
                        crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                        is_ok, reason = self.detector.is_visually_ambulance(crop, h*w, is_emergency=is_emergency)
                        
                        if is_ok:
                            ambulance_found = True
                            color = (0, 0, 255) if is_emergency else (0, 255, 255)
                            label = "AMBULANCE CONFIRMED" if is_emergency else "Ambulance"
                            
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                            cv2.putText(frame, f"{label} ({conf:.2f})", (x1, y1-10), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                            
                            # Save capture for evidence (original idea)
                            if is_emergency and (time.time() - self.last_capture_time > 10):
                                cap_path = os.path.join('captures', f'LIVE_AMBULANCE_{int(time.time())}.jpg')
                                cv2.imwrite(cap_path, frame)
                                print(f"📸 EVIDENCE CAPTURED: {cap_path}")
                                self.last_capture_time = time.time()

            # 2. UI Overlays
            if is_emergency:
                status_color = (0, 0, 255)
                msg = "!!! EMERGENCY SIREN ACTIVE !!!"
                if not ambulance_found:
                    msg += " - SEARCHING..."
                cv2.rectangle(frame, (0, 0), (w, 50), status_color, -1)
                cv2.putText(frame, msg, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            else:
                cv2.putText(frame, "Monitoring: Normal Traffic", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.imshow("Live AI Ambulance Detector", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.is_running = False
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    live_detector = LiveAmbulanceDetector()
    live_detector.start_camera()
