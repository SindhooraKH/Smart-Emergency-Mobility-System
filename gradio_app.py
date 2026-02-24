import gradio as gr
import os
import cv2
import tempfile
import librosa
import numpy as np
from moviepy.editor import VideoFileClip
import soundfile as sf
from video_processor import VideoAmbulanceDetector
from preprocessing import create_spectrogram

def analyze_video(input_video):
    if input_video is None:
        return None, "Please upload a video file."

    # Initialize Detector
    detector = VideoAmbulanceDetector()
    output_path = "output_detection.mp4"
    
    # Gradio provides the file path
    video_path = input_video
    
    # 1. Extract Audio
    video_clip = VideoFileClip(video_path)
    audio_path = "temp_gradio_audio.wav"
    video_clip.audio.write_audiofile(audio_path, fps=22050, verbose=False, logger=None)
    
    # 2. Analyze Audio
    audio, _ = librosa.load(audio_path, sr=22050)
    total_seconds = int(video_clip.duration)
    siren_timestamps = []
    
    log = ["Starting Analysis..."]
    for start_sec in range(total_seconds - 3):
        start_sample = start_sec * 22050
        end_sample = (start_sec + 3) * 22050
        audio_segment = audio[start_sample:end_sample]
        
        temp_segment_path = f"temp_{start_sec}.wav"
        sf.write(temp_segment_path, audio_segment, 22050)
        
        spec = create_spectrogram(temp_segment_path)
        if spec is not None:
            spec_input = spec.reshape(1, 128, 128, 1)
            prob = detector.audio_model.predict(spec_input, verbose=0)[0][0]
            if prob > 0.70:
                siren_timestamps.append(start_sec)
                log.append(f"🔔 Siren Audio detected at {start_sec}s")
        
        os.remove(temp_segment_path)

    # 3. Process Video & Detect
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        current_time = frame_idx / fps
        is_siren = any(ts <= current_time <= ts + 5 for ts in siren_timestamps)
        
        results = detector.vision_model(frame, verbose=False)
        ambulance_found = False
        
        for result in results:
            for box in result.boxes:
                label = detector.vision_model.names[int(box.cls[0])]
                conf = float(box.conf[0])
                
                if label in ['ambulance', 'truck', 'bus', 'car']:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    # Choose color based on siren status
                    color = (0, 0, 255) if is_siren else (0, 255, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    if is_siren and label in ['ambulance', 'truck', 'bus']:
                        ambulance_found = True
                        txt = "AMBULANCE CONFIRMED"
                        if f"🚑 Visual Confirmation at {int(current_time)}s" not in log:
                            log.append(f"🚑 Visual Confirmation at {int(current_time)}s")
                    else:
                        txt = f"{label} {conf:.2f}"
                    
                    cv2.putText(frame, txt, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        if is_siren:
            cv2.putText(frame, "!!! EMERGENCY SIREN ACTIVE !!!", (10, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()
    
    # Cleanup
    if os.path.exists(audio_path): os.remove(audio_path)
    
    log.append("Analysis Complete!")
    return output_path, "\n".join(log)

# Build Gradio UI
with gr.Blocks(title="AI Ambulance Detector") as demo:
    gr.Markdown("# 🚨 Smart AI Emergency Vehicle Priority System (EVPS)")
    gr.Markdown("Upload a video and the AI will scan for sirens and ambulances simultaneously.")
    
    with gr.Row():
        with gr.Column():
            video_input = gr.Video(label="Upload Traffic Video")
            analyze_btn = gr.Button("🚀 Start AI Analysis", variant="primary")
        
        with gr.Column():
            video_output = gr.Video(label="Annotated Result")
            log_output = gr.Textbox(label="Detection Logs", interactive=False, lines=10)

    analyze_btn.click(
        fn=analyze_video,
        inputs=video_input,
        outputs=[video_output, log_output]
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True)
