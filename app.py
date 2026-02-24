import streamlit as st
import os
import cv2
import tempfile
import time
from video_processor import VideoAmbulanceDetector

# Page Config
st.set_page_config(page_title="🚨 Smart AI Ambulance Detector", layout="wide")

st.title("🚨 Smart AI Emergency Vehicle Priority System (EVPS)")
st.markdown("""
Upload a traffic intersection video to detect ambulance sirens and confirm their presence using AI.
""")

# Sidebar for Settings
st.sidebar.header("System Settings")
audio_threshold = st.sidebar.slider("Audio Confidence Threshold", 0.0, 1.0, 0.70)
vision_threshold = st.sidebar.slider("Vision Confidence Threshold", 0.0, 1.0, 0.40)

# Main UI
uploaded_file = st.file_uploader("Upload Traffic Video (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Save uploaded file to temp
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    st.info("Video uploaded successfully. Click 'Start Analysis' below.")

    if st.button("🚀 Start AI Analysis"):
        st.divider()
        st.subheader("Analysis Results")
        
        # Placeholders for video and logs
        col1, col2 = st.columns([2, 1])
        with col1:
            video_placeholder = st.empty()
        with col2:
            log_placeholder = st.empty()
            st.write("### Detection Events")
            event_list = st.empty()

        # Initialize Detector
        detector = VideoAmbulanceDetector()
        detector.audio_threshold = audio_threshold
        detector.vision_threshold = vision_threshold
        
        # We need a modified version of process_video to yield frames for streamlit
        # For simplicity, we'll run the analysis and show the output video OR
        # Stream it here.
        
        with st.spinner("Step 1: Analyzing Audio for Sirens..."):
            # Extract and analyze audio (reuse logic from video_processor)
            # This is a bit slow, so we provide progress
            import librosa
            from moviepy.editor import VideoFileClip
            import soundfile as sf
            from preprocessing import create_spectrogram
            
            video_clip = VideoFileClip(video_path)
            audio_path = "temp_dashboard_audio.wav"
            video_clip.audio.write_audiofile(audio_path, fps=22050, verbose=False, logger=None)
            
            audio, _ = librosa.load(audio_path, sr=22050)
            total_seconds = int(video_clip.duration)
            siren_timestamps = []

            pbar = st.progress(0)
            for start_sec in range(total_seconds - 3):
                pbar.progress((start_sec + 1) / (total_seconds - 3))
                start_sample = start_sec * 22050
                end_sample = (start_sec + 3) * 22050
                audio_segment = audio[start_sample:end_sample]
                
                temp_segment_path = "temp_seg_dash.wav"
                sf.write(temp_segment_path, audio_segment, 22050)
                
                spec = create_spectrogram(temp_segment_path)
                if spec is not None:
                    spec_input = spec.reshape(1, 128, 128, 1)
                    prob = detector.audio_model.predict(spec_input, verbose=0)[0][0]
                    if prob > audio_threshold:
                        siren_timestamps.append(start_sec)
                        log_placeholder.warning(f"Siren detected at {start_sec}s")
                
                os.remove(temp_segment_path)

        st.success(f"Audio analysis complete. Found sirens at {len(siren_timestamps)} points.")
        
        with st.spinner("Step 2: Performing Visual Confirmation & Rendering..."):
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            events = []
            
            frame_idx = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                
                current_time = frame_idx / fps
                is_siren = any(ts <= current_time <= ts + 5 for ts in siren_timestamps)
                
                # YOLO Detection
                results = detector.vision_model(frame, verbose=False)
                ambulance_found = False
                
                for result in results:
                    for box in result.boxes:
                        label = detector.vision_model.names[int(box.cls[0])]
                        conf = float(box.conf[0])
                        
                        if label in ['ambulance', 'truck', 'bus', 'car']:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            color = (255, 0, 0) if is_siren else (0, 255, 0) # BGR or RGB? Streamlit uses RGB
                            # Streamlit expects RGB, so let's convert or draw carefully
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                            
                            if is_siren and label in ['ambulance', 'truck', 'bus']:
                                ambulance_found = True
                                txt = "AMBULANCE CONFIRMED"
                            else:
                                txt = f"{label} {conf:.2f}"
                            
                            cv2.putText(frame, txt, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                if is_siren:
                    cv2.putText(frame, "!!! EMERGENCY SIREN ACTIVE !!!", (10, 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    if ambulance_found:
                        events.append(f"Confirmed Ambulance at {current_time:.1f}s")
                
                # Convert BGR to RGB for Streamlit
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(frame_rgb, channels="RGB")
                
                event_list.write("\n".join(events[-10:])) # Show last 10 events
                frame_idx += 1

            cap.release()
            st.balloons()
            st.success("Analysis Complete!")
            
        # Cleanup
        if os.path.exists(audio_path): os.remove(audio_path)
        if os.path.exists(video_path): os.remove(video_path)

else:
    st.info("Please upload a video file to begin.")
