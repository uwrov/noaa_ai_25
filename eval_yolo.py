import os

import torch
from ultralytics import YOLO
import cv2

# Load all the frames
dir = "frames"
files = sorted(os.listdir(dir))

MODEL_PATH = "./best.pt"
# MODEL_PATH = "./runs/detect/yolo_bass_detector_run4/weights/best.pt"
OUTPUT_VIDEO_PATH = './output_video.mp4'
IMG_SIZE = 896
CONFIDENCE_THRESHOLD = 0.1
IOU_THRESHOLD = 0.8
VIDEO_FPS = 30

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = YOLO(MODEL_PATH)

# Take the first frame to set up video and scaling factors
first_frame_path = os.path.join(dir, files[0])
first_frame_img = cv2.imread(first_frame_path)
height, width = first_frame_img.shape[:2]

x_scale = width / IMG_SIZE
y_scale = height / IMG_SIZE

# Set up video
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out_video = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, VIDEO_FPS, (width, height))

for i, frame in enumerate(files, start=1):
    # Load image twice, once for the model and once for the video
    frame_path = os.path.join(dir, frame)
    original_frame = cv2.imread(frame_path)
    inference_frame = cv2.resize(original_frame, (IMG_SIZE, IMG_SIZE))

    # Pass through YOLO
    results = model.track(inference_frame, persist=True, conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD, verbose=False)

    # Annotate frame with bounding boxes and count
    annotated_frame = original_frame.copy()
    boxes = results[0].boxes
    if boxes.id is not None:
        xyxys = boxes.xyxy.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        
        for xyxy, conf in zip(xyxys, confs):
            # We have to scale because the original frame was resized to pass through YOLO
            x1_scaled = int(xyxy[0] * x_scale)
            y1_scaled = int(xyxy[1] * y_scale)
            x2_scaled = int(xyxy[2] * x_scale)
            y2_scaled = int(xyxy[3] * y_scale)
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (x1_scaled, y1_scaled), (x2_scaled, y2_scaled), (0, 255, 0), thickness=2)
            
            # Write likelihood
            label = f"{conf:.2f}"
            
            font_scale = 0.5
            font_thickness = 1
            
            label_position = (x1_scaled, y1_scaled - 10)
            
            cv2.putText(annotated_frame, label, label_position, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)

    # Count number of fish and write it in the top left
    fish_count = 0
    if results[0].boxes.id is not None:
        fish_count = len(results[0].boxes.id)
    
    count_text = f"Black Sea Bass Count: {fish_count}"
    cv2.putText(annotated_frame, count_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

    # Log number of fish every second for spreadsheet
    timestamp_sec = i / VIDEO_FPS
    
    if timestamp_sec % 1 == 0:
        print(f"Fish at {timestamp_sec} seconds: {fish_count}")
    
    out_video.write(annotated_frame)

out_video.release()
