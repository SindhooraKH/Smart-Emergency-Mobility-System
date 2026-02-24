import os
import cv2
import numpy as np
import librosa
from tensorflow.keras.models import load_model
from ultralytics import YOLO
from .preprocessing import create_spectrogram
from .model import build_model

class VisionDetector:
    def __init__(self, audio_model_path='models/siren_model.h5', vision_model_path='models/yolov8n.pt'):
        print("Initializing Vision Detector...")
        
        # Load Siren Audio Model
        self.audio_model = build_model()
        try:
            self.audio_model.load_weights(audio_model_path)
            print("Audio model weights loaded.")
        except Exception:
            self.audio_model = load_model(audio_model_path, compile=False)
        
        # Load vision model
        if not os.path.exists(vision_model_path):
             vision_model_path = 'yolov8n.pt' # Fallback
        self.vision_model = YOLO(vision_model_path)
        
        self.sr = 22050
        self.audio_threshold = 0.70
        self.vision_threshold = 0.45

    def analyze_frame(self, frame, is_siren_active=False):
        """
        Processes a single frame:
        1. Detects all vehicles.
        2. Counts them.
        3. Identifies ambulances.
        4. Validates ambulance with heuristics.
        """
        height, width = frame.shape[:2]
        frame_area = width * height
        
        # We'll use a slightly lower threshold if siren is active
        current_conf = self.vision_threshold - 0.15 if is_siren_active else self.vision_threshold
        results = self.vision_model(frame, conf=current_conf, verbose=False)
        
        detections = []
        counts = {
            'car': 0,
            'truck': 0,
            'bus': 0,
            'motorcycle': 0,
            'ambulance': 0,
            'total_vehicles': 0
        }
        
        ambulance_confirmed = False
        
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                label = self.vision_model.names[class_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Check if it's a vehicle we care about
                if label in ['car', 'truck', 'bus', 'motorcycle', 'ambulance']:
                    counts['total_vehicles'] += 1
                    if label in counts:
                        counts[label] += 1
                    
                    is_ambulance = (label == 'ambulance' or class_id == 0) # Adjust based on custom model labels
                    
                    if is_ambulance:
                        # Heuristic validation
                        crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
                        is_ok, reason = self.is_visually_ambulance(crop, frame_area, is_siren_active)
                        
                        if is_ok:
                            ambulance_confirmed = True
                            detections.append({
                                'type': 'ambulance',
                                'bbox': [x1, y1, x2, y2],
                                'conf': conf,
                                'confirmed': is_siren_active
                            })
                        else:
                            # Might be a regular white truck
                             detections.append({
                                'type': label,
                                'bbox': [x1, y1, x2, y2],
                                'conf': conf,
                                'confirmed': False
                            })
                    else:
                        detections.append({
                            'type': label,
                            'bbox': [x1, y1, x2, y2],
                            'conf': conf,
                            'confirmed': False
                        })

        return {
            'detections': detections,
            'counts': counts,
            'ambulance_detected': ambulance_confirmed,
            'emergency_active': is_siren_active and ambulance_confirmed
        }

    def is_visually_ambulance(self, crop, frame_area, is_emergency=False):
        if crop.size == 0: return False, "Empty crop"
        crop_h, crop_w = crop.shape[:2]
        crop_area = crop_h * crop_w
        area_ratio = crop_area / frame_area
        
        if area_ratio < 0.005: # Lenient for distant vehicles
            return False, "Too small"
            
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        lower_white = np.array([0, 0, 100])
        upper_white = np.array([180, 60, 255])
        
        mask = cv2.inRange(hsv, lower_white, upper_white)
        white_pixels = cv2.countNonZero(mask)
        white_ratio = white_pixels / crop_area
        
        required_ratio = 0.08 if is_emergency else 0.30
        if white_ratio < required_ratio:
            return False, "Color mismatch"
            
        return True, "OK"

    def analyze_audio_segment(self, audio_segment):
        """Analyze a 3-second audio segment for sirens"""
        temp_path = "temp_audio_val.wav"
        import soundfile as sf
        sf.write(temp_path, audio_segment, self.sr)
        
        spec = create_spectrogram(temp_path, target_shape=(128, 128))
        if os.path.exists(temp_path): os.remove(temp_path)
        
        if spec is not None:
            spec_input = spec.reshape(1, 128, 128, 1)
            prob = self.audio_model.predict(spec_input, verbose=0)[0][0]
            return prob > self.audio_threshold
        return False
