import os
import cv2
import numpy as np
import librosa
from moviepy.editor import VideoFileClip
from tensorflow.keras.models import load_model
from ultralytics import YOLO
from preprocessing import create_spectrogram
from model import build_model

class VideoAmbulanceDetector:
    def __init__(self, audio_model_path='models/siren_model.h5', vision_model_path=None):
        print("Initializing Video Ambulance Detector...")
        
        # 0. Find latest YOLO model if not provided
        if vision_model_path is None:
            import glob
            train_runs = glob.glob('runs/detect/train*')
            if train_runs:
                # Sort by folder name (train, train2, train3...) to get most recent
                # We need to sort numerically carefully
                def get_num(s):
                    # Use regex to find the number at the end of 'train' or 'trainX'
                    import re
                    match = re.search(r'train(\d+)$', s.replace('\\', '/'))
                    return int(match.group(1)) if match else (1 if 'train' in s else 0)
                
                latest_train = max(train_runs, key=get_num)
                vision_model_path = os.path.join(latest_train, 'weights', 'best.pt')
                if not os.path.exists(vision_model_path):
                    vision_model_path = 'yolov8n.pt'
            else:
                vision_model_path = 'yolov8n.pt'
        
        print(f"Using Vision Model: {vision_model_path}")
        # Build model and load weights for better compatibility across versions
        self.audio_model = build_model()
        try:
            self.audio_model.load_weights(audio_model_path)
            print("Audio model weights loaded successfully.")
        except Exception as e:
            print(f"Warning: Could not load weights directly: {e}")
            print("Attempting to load full model (fallback)...")
            self.audio_model = load_model(audio_model_path, compile=False)
        
        # Load custom trained YOLO model
        if not os.path.exists(vision_model_path):
            print(f"Warning: Custom YOLO model not found at {vision_model_path}. Using fallback yolov8n.pt")
            vision_model_path = 'yolov8n.pt'
        self.vision_model = YOLO(vision_model_path)
        
        self.sr = 22050
        self.duration = 3 # 3-second windows
        self.audio_threshold = 0.70
        self.vision_threshold = 0.45 # Increased from 0.25 for better precision

    def is_visually_ambulance(self, crop, frame_area, is_emergency=False):
        """
        Heuristic check:
        1. Size: Must be at least 1.0% of total frame area
        2. Color: Check for high presence of white/light pixels characteristic of ambulances
        """
        crop_h, crop_w = crop.shape[:2]
        crop_area = crop_h * crop_w
        area_ratio = crop_area / frame_area
        
        # 1. Size Check - slightly more lenient for far-away vehicles
        if area_ratio < 0.010: 
            return False, f"Small ({area_ratio:.3f})"
            
        # 2. Color Analysis
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # Define ranges for "white/light" - broadened for night shots
        # Low saturation, moderate to high value
        lower_white = np.array([0, 0, 100])
        upper_white = np.array([180, 60, 255])
        
        mask = cv2.inRange(hsv, lower_white, upper_white)
        white_pixels = cv2.countNonZero(mask)
        white_ratio = white_pixels / crop_area
        
        # Adaptive Color Threshold
        # If siren is active, we only need 8% white/light pixels (night/flashing lights)
        # If no siren, we need 30% white (to filter regular cars)
        required_ratio = 0.08 if is_emergency else 0.30
        
        if white_ratio < required_ratio:
            return False, f"Color ({white_ratio:.2f}w < {required_ratio})"
            
        return True, f"OK ({white_ratio:.2f}w)"

    def process_video(self, input_path, output_path='output_annotated.mp4'):
        if not os.path.exists(input_path):
            print(f"Error: Video file {input_path} not found.")
            return

        print(f"Step 1 & 2: Loading video and extracting audio from {input_path}...")
        video_clip = VideoFileClip(input_path)
        audio_path = "temp_audio.wav"
        video_clip.audio.write_audiofile(audio_path, fps=self.sr, verbose=False, logger=None)
        
        print("Step 3 & 4: Segmenting audio and detecting sirens...")
        audio, _ = librosa.load(audio_path, sr=self.sr)
        total_seconds = int(video_clip.duration)
        siren_timestamps = []

        # Sliding window for audio detection
        for start_sec in range(0, total_seconds - self.duration, 1):
            start_sample = start_sec * self.sr
            end_sample = (start_sec + self.duration) * self.sr
            audio_segment = audio[start_sample:end_sample]
            
            temp_segment_path = "temp_segment.wav"
            import soundfile as sf
            sf.write(temp_segment_path, audio_segment, self.sr)
            
            spec = create_spectrogram(temp_segment_path, target_shape=(128, 128))
            if spec is not None:
                spec_input = spec.reshape(1, 128, 128, 1)
                prob = self.audio_model.predict(spec_input, verbose=0)[0][0]
                
                if prob > self.audio_threshold:
                    siren_timestamps.append(start_sec)
                    print(f"Siren detected at {start_sec}s (Prob: {prob:.2f})")
            
            if os.path.exists(temp_segment_path):
                os.remove(temp_segment_path)

        print("Step 5, 6, 7: Visual detection and annotation...")
        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        temp_output = "temp_processed.mp4"
        # Try multiple common codecs for Windows stability
        codecs = ['mp4v', 'XVID', 'MJPG', 'avc1']
        out = None
        for c in codecs:
            try:
                fourcc = cv2.VideoWriter_fourcc(*c)
                out = cv2.VideoWriter(temp_output, fourcc, fps, (width, height))
                if out.isOpened():
                    print(f"VideoWriter initialized with codec: {c}")
                    break
            except:
                continue
        
        if out is None or not out.isOpened():
            raise Exception("Fatal: Could not initialize any VideoWriter codec. Check your OpenCV/FFMPEG installation.")

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            current_time = frame_idx / fps
            is_siren_active = any(ts <= current_time <= ts + self.duration + 2 for ts in siren_timestamps)
            
            # Run vision detection with adaptive confidence
            # If siren is active, we can trust lower confidence detections
            current_vision_threshold = self.vision_threshold - 0.15 if is_siren_active else self.vision_threshold
            results = self.vision_model(frame, conf=current_vision_threshold, verbose=False)
            ambulance_detected = False
            
            for result in results:
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    # Assuming Class 0 is ambulance, Class 1 is non_ambulance
                    label = self.vision_model.names[class_id]
                    conf = float(box.conf[0])
                    
                    # Detect ONLY 'ambulance' (Class 0)
                    if class_id == 0:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        # Crop for heuristic check
                        crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
                        is_ok, reason = self.is_visually_ambulance(crop, width * height, is_emergency=is_siren_active)
                        
                        if not is_ok:
                            if frame_idx % 60 == 0:
                                print(f"Skipping potential false positive at {current_time:.2f}s: {reason}")
                            continue

                        ambulance_detected = True
                        
                        if is_siren_active:
                            color = (0, 0, 255) # Red for confirmed
                            status_text = "AMBULANCE CONFIRMED"
                            print(f"!!! AMBULANCE CONFIRMED at {current_time:.2f}s (Conf: {conf:.2f}) !!!")
                        else:
                            color = (0, 255, 255) # Yellow for no siren
                            status_text = "Ambulance (No Siren)"
                            if frame_idx % 30 == 0: # Reduce log spam
                                print(f"Visual Detection: Ambulance found at {current_time:.2f}s (No siren)")
                        
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, f"{status_text} ({conf:.2f})", (x1, y1 - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    # Do NOT draw boxes for Class 1 (non_ambulance)

            # Global notification overlay logic
            if is_siren_active:
                if not ambulance_detected:
                    cv2.putText(frame, "SIREN ACTIVE - SEARCHING", (50, 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                else:
                    cv2.putText(frame, "!!! EMERGENCY SIREN ACTIVE !!!", (50, 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

            out.write(frame)
            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f"Processed {frame_idx} frames...")

        cap.release()
        out.release()
        
        print("Step 8: Finalizing video with audio and compatible codec...")
        try:
            from moviepy.editor import AudioFileClip
            final_clip = VideoFileClip(temp_output)
            final_clip.audio = AudioFileClip(audio_path)
            # Force re-encoding with libx264 for widest visibility
            final_clip.write_videofile(output_path, codec='libx264', audio_codec='aac', 
                                       temp_audiofile='temp_audio_final.m4a',
                                       remove_temp=True, verbose=False, logger=None)
            print(f"✅ Success! Exported final video to {output_path}")
        except Exception as e:
            print(f"Warning: Re-encoding failed: {e}")
            print("Attempting simple copy (might lack audio or compatibility)...")
            import shutil
            shutil.copy(temp_output, output_path)

        # Cleanup
        for f in [audio_path, temp_output]:
            if os.path.exists(f):
                os.remove(f)

if __name__ == "__main__":
    import sys
    video_file = "sample_video.mp4" # Default for testing
    if len(sys.argv) > 1:
        video_file = sys.argv[1]
    
    detector = VideoAmbulanceDetector()
    detector.process_video(video_file)
