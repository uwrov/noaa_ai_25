import os
import random
from PIL import Image
import json

from viz import plot_image_for_labeling

dir = "./frames/"
all_frames = os.listdir(dir)
random.shuffle(all_frames)

DIFT_IMG_SIZE = 896

canon_frames = []
pos_points = []
neg_points = []

try:
    for frame in all_frames:
        frame_path = os.path.join(dir, frame)

        img = Image.open(frame_path)
        img = img.convert('RGB')
        img = img.resize((DIFT_IMG_SIZE, DIFT_IMG_SIZE))

        pos_points.append(plot_image_for_labeling(img, pos=True))
        neg_points.append(plot_image_for_labeling(img, pos=False))
        canon_frames.append(frame_path)
finally:
    output_file = "bass_annotations.json"
    if os.path.exists(output_file):
        with open(output_file, 'r') as f:
            annotation_data = json.load(f)
        print(f"Loaded existing annotations: {len(annotation_data['annotations'])} frames")
    else:
        annotation_data = {"annotations": []}
        print("Creating new annotation file")
    
    for i, frame_path in enumerate(canon_frames):
        frame_data = {
            "frame_path": frame_path,
            "positive_points": pos_points[i],
            "negative_points": neg_points[i]
        }
        annotation_data["annotations"].append(frame_data)
    
    with open(output_file, 'w') as f:
        json.dump(annotation_data, f, indent=2)
    
