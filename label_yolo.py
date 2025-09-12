import os
import random
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

SOURCE_DIR = "./frames/"
OUTPUT_DIR = "./bass_dataset/"
IMG_SIZE = 896
VAL_SPLIT = 0.2

train_img_dir = os.path.join(OUTPUT_DIR, 'images', 'train')
val_img_dir = os.path.join(OUTPUT_DIR, 'images', 'val')
train_label_dir = os.path.join(OUTPUT_DIR, 'labels', 'train')
val_label_dir = os.path.join(OUTPUT_DIR, 'labels', 'val')

os.makedirs(train_img_dir, exist_ok=True)
os.makedirs(val_img_dir, exist_ok=True)
os.makedirs(train_label_dir, exist_ok=True)
os.makedirs(val_label_dir, exist_ok=True)

def convert_xyxy_to_yolo(xyxy_boxes, image_width, image_height):
    yolo_boxes = []
    for box in xyxy_boxes:
        x_min, y_min, x_max, y_max = box

        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2
        width = x_max - x_min
        height = y_max - y_min

        x_center_norm = x_center / image_width
        y_center_norm = y_center / image_height
        width_norm = width / image_width
        height_norm = height / image_height
        
        class_id = 0
        
        yolo_boxes.append([class_id, x_center_norm, y_center_norm, width_norm, height_norm])
        
    return yolo_boxes

def plot_and_label_image(img_path, img_size):
    img = Image.open(img_path).convert('RGB').resize((img_size, img_size))
    img_for_viz = np.array(img)
    
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(img_for_viz)
    ax.axis('off')
    ax.set_title("Click two points to draw a box. Press 'q' when done. 'Backspace' to undo last box.")

    xyxy_boxes = []
    top_left = None
    crosshair_lines = []
    
    def on_click(event):
        nonlocal top_left, crosshair_lines
        if event.inaxes != ax: return
        
        x, y = event.xdata, event.ydata

        # First click per rectangle, draw crosshair
        if top_left is None:
            top_left = (x, y)
            h_line = ax.axhline(y=y, color='white', linewidth=1, linestyle='--')
            v_line = ax.axvline(x=x, color='white', linewidth=1, linestyle='--')
            crosshair_lines = [h_line, v_line]

            plt.draw()

        # Second click per rectangle, draw box and remove crosshair
        else:
            # Ensure x_min < x_max and y_min < y_max
            x_min = min(top_left[0], x)
            y_min = min(top_left[1], y)
            x_max = max(top_left[0], x)
            y_max = max(top_left[1], y)
            xyxy_boxes.append([x_min, y_min, x_max, y_max])
            top_left = None
            for line in crosshair_lines:
                line.remove()
            crosshair_lines = []
            
            box = xyxy_boxes[-1]
            ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, edgecolor='black', linewidth=1, alpha=0.5))
            plt.draw()

    def on_key(event):
        nonlocal top_left, crosshair_lines

        # Handle backspace:
        # If the crosshair is drawn, remove that
        # Else, remove the last drawn box
        if event.key == 'backspace':
            if top_left is not None:
                for line in crosshair_lines:
                    line.remove()
                crosshair_lines = []
                top_left = None
            elif xyxy_boxes:
                xyxy_boxes.pop()
                ax.patches[-1].remove()

            plt.draw()

    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('key_press_event', on_key)
    
    plt.show()
    return xyxy_boxes

def main():
    # Load and randomize all frames
    all_frames = os.listdir(SOURCE_DIR)
    random.shuffle(all_frames)

    annotated_files = {f.replace('.txt', '.jpg') for f in os.listdir(train_label_dir)} | \
                      {f.replace('.txt', '.png') for f in os.listdir(train_label_dir)} | \
                      {f.replace('.txt', '.jpg') for f in os.listdir(val_label_dir)} | \
                      {f.replace('.txt', '.png') for f in os.listdir(val_label_dir)}

    total_annotated_files = len(annotated_files) / 2
    print(f"Starting with {total_annotated_files} files")

    for frame_name in all_frames:
        # Don't want to label the same frame twice
        if frame_name in annotated_files:
            print(f"Skipping already annotated frame: {frame_name}")
            continue

        frame_path = os.path.join(SOURCE_DIR, frame_name)
        
        xyxy_pixel_boxes = plot_and_label_image(frame_path, IMG_SIZE)

        if not xyxy_pixel_boxes:
            print(f"No boxes drawn for {frame_name}. Skipping.")
            continue
        
        print(f"Annotated {frame_name} with {len(xyxy_pixel_boxes)} boxes.")

        yolo_formatted_boxes = convert_xyxy_to_yolo(xyxy_pixel_boxes, IMG_SIZE, IMG_SIZE)

        # Here's where we do the validation split
        if random.random() > VAL_SPLIT:
            target_img_dir = train_img_dir
            target_label_dir = train_label_dir
        else:
            target_img_dir = val_img_dir
            target_label_dir = val_label_dir
        
        # Save image
        img_to_save = Image.open(frame_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
        base_name = os.path.splitext(frame_name)[0]
        img_save_path = os.path.join(target_img_dir, base_name + '.jpg')
        img_to_save.save(img_save_path, 'JPEG')

        # Save labels
        label_save_path = os.path.join(target_label_dir, base_name + '.txt')
        with open(label_save_path, 'w') as f:
            for box in yolo_formatted_boxes:
                class_id, x_c, y_c, w, h = box
                f.write(f"{class_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")

        total_annotated_files += 1
        print(f"Now {total_annotated_files} files")

if __name__ == '__main__':
    main()

