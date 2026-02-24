import os
import glob
from video_processor import VideoAmbulanceDetector

def main():
    # 1. Setup Folders
    input_folder = "uploads"
    output_folder = "outputs"
    
    if not os.path.exists(input_folder):
        os.makedirs(input_folder)
        print(f"Created {input_folder} folder. Put your videos there!")
        return

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 2. Find all videos
    video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv']
    files_to_process = []
    for ext in video_extensions:
        files_to_process.extend(glob.glob(os.path.join(input_folder, ext)))

    if not files_to_process:
        print(f"No videos found in '{input_folder}/'. Please copy your video file there and run this again.")
        return

    # 3. Initialize Detector
    detector = VideoAmbulanceDetector()

    # 4. Process each file
    for video_path in files_to_process:
        filename = os.path.basename(video_path)
        output_path = os.path.join(output_folder, f"PROCESSED_{filename}")
        
        print(f"\n--- Processing: {filename} ---")
        try:
            detector.process_video(video_path, output_path)
            print(f"✅ Success! Result saved to: {output_path}")
        except Exception as e:
            print(f"❌ Error processing {filename}: {e}")

    print("\nAll videos in 'uploads/' have been checked.")

if __name__ == "__main__":
    main()
