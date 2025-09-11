import os

import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import random
from ultralytics import YOLO
import time
import cv2

IMG_SIZE = 896

device = 'cuda' if torch.cuda.is_available() else 'cpu'

dir = "frames"

PIL_to_tensor = transforms.Compose([
    transforms.PILToTensor()
])

files = os.listdir(dir)
RANDOM = False
MODEL_PATH = "./runs/detect/yolo_bass_detector_run4/weights/best.pt"
OUTPUT_VIDEO_PATH = './output_video.mp4'

CONFIDENCE_THRESHOLD = 0.01
IOU_THRESHOLD = 0.8
VIDEO_FPS = 30
MAX_FRAME = 500000

if RANDOM:
    random.shuffle(files)
else:
    files = sorted(files)

files = files[:MAX_FRAME]

model = YOLO(MODEL_PATH)

first_frame_path = os.path.join(dir, files[0])
first_frame_img = cv2.imread(first_frame_path)
height, width, _ = cv2.resize(first_frame_img, (IMG_SIZE, IMG_SIZE)).shape
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out_video = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, VIDEO_FPS, (IMG_SIZE, IMG_SIZE))
count_data = []

for i, frame in enumerate(files, start=1):
    start = time.time()

    # First frame a fish appears is 188
    # if i < 190:
    #     continue

    # Process every few frames for now
    # if i % 10 != 0:
    #     continue

    # if i != 730:
    #     continue

    # print(f"Processing frame {i}...")
    frame_path = os.path.join(dir, frame)
    img = Image.open(frame_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    frame = np.array(img)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    results = model.track(frame, persist=True, conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD, verbose=False)

    annotated_frame = frame.copy()
    boxes = results[0].boxes
    if boxes.id is not None:
        xyxys = boxes.xyxy.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        
        for xyxy, conf in zip(xyxys, confs):
            cv2.rectangle(annotated_frame, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 255, 0), thickness=2)
            
            label = f"{conf:.2f}"
            
            font_scale = 0.5
            font_thickness = 1
            
            label_position = (xyxy[0], xyxy[1] - 10)
            
            cv2.putText(annotated_frame, label, label_position, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)

    fish_count = 0
    if results[0].boxes.id is not None:
        fish_count = len(results[0].boxes.id)
    
    timestamp_sec = i / VIDEO_FPS
    count_data.append({'timestamp_sec': timestamp_sec, 'fish_count': fish_count})
    
    count_text = f"Black Sea Bass Count: {fish_count}"

    if timestamp_sec % 1 == 0:
        print(f"Fish at {timestamp_sec} seconds: {fish_count}")

    cv2.putText(annotated_frame, count_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    
    out_video.write(annotated_frame)

out_video.release()

