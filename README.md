# Ambulance Siren Detection System

This project is a deep learning-based system that detects ambulance sirens in real-time using audio classification.

## Folder Structure
- `data/`: Place `.wav` files in `ambulance/` and `normal/` subfolders.
- `models/`: Stores the trained `.h5` model.
- `plots/`: Stores training history and evaluation charts.
- `preprocessing.py`: Handles audio conversion to Mel spectrograms.
- `model.py`: Defines the CNN architecture.
- `train.py`: Pipeline for training the model.
- `evaluate.py`: Generates performance metrics and confusion matrices.
- `realtime_detection.py`: Live inference using microphone input.
- `run_analysis.py`: Main entry point for analyzing video files.
- `live_camera_detection.py`: Dedicated script for real-time camera/mic monitoring.
- `video_processor.py`: Core logic for audio-visual detection.
- `process_folder.py`: Script to process all videos in the `uploads/` folder.

## Setup Instructions

### 1. Install Dependencies
Ensure you have Python 3.10+ installed. Run:
```bash
pip install tensorflow librosa numpy opencv-python matplotlib sklearn sounddevice seaborn
```

### 2. Prepare Data
Add 3-5 second `.wav` clips to the following directories:
- `data/ambulance/`: Siren sounds.
- `data/normal/`: Traffic noise, horn sounds, ambient environment.

### 3. Training
Run the training script to build and save the model:
```bash
python train.py
```

### 4. Evaluation
Evaluate the model's accuracy and view metrics:
```bash
python evaluate.py
```

### 5. Real-Time Detection
Start the live detection system:
```bash
python realtime_detection.py
```

### 6. Video File Analysis (Recommended)
To process a video file and detect both sirens and ambulances:
```bash
python run_analysis.py uploads/your_video.mp4
```
*This will generate a high-compatibility `.mp4` file in the `outputs/` folder with synchronized audio and visual bounding boxes.*

### 7. Live Camera Detection (Separate)
To monitor in real-time using your computer's camera and microphone:
```bash
python live_camera_detection.py
```
*This opens a live window and scans for sirens in the background.*

### 8. Batch Process Folder
To process all videos in the `uploads/` folder:
```bash
python process_folder.py
```
*All results will be saved in the `outputs/` folder.*

## How It Works -- Multi-Modal Confirmation
1. **Video/Audio Input**: The system takes live audio or a video file.
2. **Preprocessing**: Audio is converted to a log-scaled Mel Spectrogram.
3. **Dual-Check Logic**:
    - **Stage 1 (Audio)**: Scans for siren frequencies using the CNN.
    - **Stage 2 (Vision)**: If a siren is found at a specific timestamp, it uses YOLOv8 to find the ambulance in the crowd.
4. **Final Export**: Annotated images or video clips are saved as evidence.
