import cv2
from ultralytics import YOLO

class AmbulanceVision:
    def __init__(self, model_name='yolov8n.pt'):
        # Load a pretrained YOLOv8 model (small/nano version is faster)
        print(f"Loading YOLOv8 model: {model_name}")
        self.model = YOLO(model_name)
        # YOLOv8 default COCO classes that could be ambulances
        self.candidate_classes = ['car', 'bus', 'truck']

    def confirm_ambulance(self, timeout_secs=5):
        """
        Opens camera and tries to detect a vehicle within the given timeout.
        """
        cap = cv2.VideoCapture(0)  # Use primary camera
        if not cap.isOpened():
            print("Error: Could not open camera for visual confirmation.")
            return False

        print(f"Visual Confirmation: Scanning for vehicle patterns {self.candidate_classes}...")
        start_time = cv2.getTickCount() / cv2.getTickFrequency()
        detected = False

        try:
            print(f"Camera feed started. Watching for {timeout_secs} seconds...")
            while (cv2.getTickCount() / cv2.getTickFrequency() - start_time) < timeout_secs:
                ret, frame = cap.read()
                if not ret:
                    break

                # Run YOLOv8 inference
                results = self.model(frame, verbose=False)
                
                # Check detections
                frame_contains_vehicle = False
                best_conf = 0
                for result in results:
                    for box in result.boxes:
                        class_id = int(box.cls[0])
                        label = self.model.names[class_id]
                        conf = float(box.conf[0])
                        
                        if label in self.candidate_classes and conf > 0.4:
                            # Draw bounding box and label
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            color = (0, 255, 0)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                            cv2.putText(frame, f"Candidate: {label} {conf:.2f}", (x1, y1 - 10), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                            
                            frame_contains_vehicle = True
                            best_conf = max(best_conf, conf)
                            
                if frame_contains_vehicle:
                    print(f"🔥 Vehicle Pattern Sighted! (Conf: {best_conf:.2f})")
                    detected = True
                    os.makedirs('captures', exist_ok=True)
                    cv2.imwrite('captures/vehicle_detected.jpg', frame)
                    break
                
                cv2.imshow('Ambulance Verification', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'): break

        finally:
            cap.release()
            cv2.destroyAllWindows()

        if not detected:
            print("❌ Visual Confirmation FAILED: No candidate vehicle seen.")
        
        return detected

if __name__ == "__main__":
    # Test alone
    vision = AmbulanceVision()
    vision.confirm_ambulance()
