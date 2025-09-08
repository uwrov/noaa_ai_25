import os

import hydra
from hydra.core.global_hydra import GlobalHydra
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import json
import random
import time

from sam2_dir.sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2_dir.sam2.build_sam import build_sam2

from sam2_dir.sam2.sam2_image_predictor import SAM2ImagePredictor
from skimage.feature import blob_log, blob_dog
import torch.nn as nn
import torch.nn.functional as F
import cv2

try:
    profile
except NameError:
    def profile(func):
        return func

# Patch huggingface
import huggingface_hub

from viz import plot_blobs, plot_canon_points, plot_heatmap, plot_heatmap_and_boxes, plot_heatmap_and_boxes_and_masks, show_anns, Demo, show_box, show_mask
huggingface_hub.cached_download = huggingface_hub.hf_hub_download

# Patch xformers
import diffusers
orig = diffusers.DiffusionPipeline.enable_xformers_memory_efficient_attention
def safe_xformers(self, *args, **kwargs):
    try: orig(self, *args, **kwargs)
    except: pass
diffusers.DiffusionPipeline.enable_xformers_memory_efficient_attention = safe_xformers

from dift import SDFeaturizer

DIFT_IMG_SIZE = 896

device = 'cuda' if torch.cuda.is_available() else 'cpu'

dir = "frames"

PIL_to_tensor = transforms.Compose([
    transforms.PILToTensor()
])

sam2_checkpoint = "./sam2_dir/checkpoints/sam2.1_hiera_large.pt"
model_cfg = "sam2.1/sam2.1_hiera_l.yaml"

GlobalHydra.instance().clear()
hydra.initialize(config_path="./sam2_dir/sam2/configs", version_base=None)

sam2 = build_sam2(model_cfg, sam2_checkpoint, device=device, apply_postprocessing=False)
dift = SDFeaturizer(sd_id='stabilityai/stable-diffusion-2-1')

with open("bass_annotations.json", 'r') as f:
    annotations = json.load(f)['annotations']

ground_truth_features = []
pos_point_coordinates = []
neg_point_coordinates = []
pos_source_vectors = []
neg_source_vectors = []
prompt = f'an image of black sea bass in the water surrounded by shrubbery, sand, and underwater plants'
for annotation in annotations:
    img = Image.open(annotation['frame_path'])
    img = img.convert('RGB')
    img = img.resize((DIFT_IMG_SIZE, DIFT_IMG_SIZE))

    pos_point_coordinates.append(torch.round(torch.as_tensor(annotation['positive_points'], device=device)).long())
    neg_point_coordinates.append(torch.round(torch.as_tensor(annotation['negative_points'], device=device)).long())

    # plot_canon_points(img, pos_point_coordinates[i])
    # plt.savefig(f"./pos_canon_labeled/{canonical_image}")
    # plt.close()

    img_tensor = PIL_to_tensor(img).float() / 255.0
    ground_truth_features.append(dift.forward(img_tensor, prompt=prompt, up_ft_index=1, ensemble_size=8))
    
    src_ft = nn.Upsample(size=(DIFT_IMG_SIZE, DIFT_IMG_SIZE), mode='bilinear')(ground_truth_features[-1])

    if len(pos_point_coordinates[-1]) > 0:
        pos_source_vectors.append(F.normalize(src_ft[0, :, pos_point_coordinates[-1][:, 1], pos_point_coordinates[-1][:, 0]].T, p=2, dim=1))
    else:
        pos_source_vectors.append([])

    if len(neg_point_coordinates[-1]) > 0:
        neg_source_vectors.append(F.normalize(src_ft[0, :, neg_point_coordinates[-1][:, 1], neg_point_coordinates[-1][:, 0]].T, p=2, dim=1))
    else:
        neg_source_vectors.append([])

    del src_ft
    torch.cuda.empty_cache()

print(pos_point_coordinates)
print(neg_point_coordinates)

mask_generator = SAM2AutomaticMaskGenerator(
    model=sam2,
    points_per_side=64,
    points_per_batch=128,
    pred_iou_thresh=0.7,
    stability_score_thresh=0.92,
    stability_score_offset=0.7,
    crop_n_layers=1,
    box_nms_thresh=0.7,
    crop_n_points_downscale_factor=2,
    min_mask_region_area=5.0,
    use_m2m=True,
)
predictor = SAM2ImagePredictor(sam2)

os.makedirs("dift_output", exist_ok=True)
os.makedirs("blob_output", exist_ok=True)
os.makedirs("sam2_output", exist_ok=True)

@profile
def get_heatmap(src_vecs, target_vec):
    with torch.no_grad():
        cos_maps = torch.matmul(src_vecs.unsqueeze(1), target_vec)
        heatmaps = cos_maps.view(-1, DIFT_IMG_SIZE, DIFT_IMG_SIZE)

        return heatmaps

files = os.listdir(dir)
RANDOM = True
NEG_WEIGHT = 0.4

if RANDOM:
    random.shuffle(files)
else:
    files = sorted(files)

for i, frame in enumerate(files, start=1):
    start = time.time()

    # First frame a fish appears is 188
    if i < 190:
        continue

    # Process every few frames for now
    if i % 10 != 0:
        continue

    # if i != 730:
    #     continue

    print(f"Processing frame {i}...")
    frame_path = os.path.join(dir, frame)
    print(frame_path)
    # DIFT
    img = Image.open(frame_path)
    img = img.convert('RGB')
    img = img.resize((DIFT_IMG_SIZE, DIFT_IMG_SIZE))
    img_tensor = PIL_to_tensor(img).float() / 255.0
    img_features = dift.forward(img_tensor, prompt=prompt, ensemble_size=8)
    img_features = nn.Upsample(size=(DIFT_IMG_SIZE, DIFT_IMG_SIZE), mode='bilinear')(img_features)
    C = img_features.shape[1]
    img_features = img_features.view(1, C, DIFT_IMG_SIZE ** 2)
    img_features = F.normalize(img_features, p=2, dim=1)

    heatmaps = []
    print(f"{time.time() - start} to prep img")

    for j, source_features in enumerate(ground_truth_features):
        if len(pos_source_vectors[j]) > 0:
            pos_heatmaps = get_heatmap(pos_source_vectors[j], img_features)
            
            heatmaps.extend(list(pos_heatmaps))

        if len(neg_source_vectors[j]) > 0:
            neg_heatmaps = get_heatmap(neg_source_vectors[j], img_features)
            
            weighted_neg_heatmaps = neg_heatmaps * -NEG_WEIGHT
            
            heatmaps.extend(list(weighted_neg_heatmaps))
    print(f"{time.time() - start} to get heatmaps")

    heatmap = torch.mean(torch.stack(heatmaps), axis=0).detach().cpu().numpy()

    heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap))  # Normalize to [0, 1]
    print(f"{time.time() - start} to normalize heatmaps")
    # plot_heatmap(img, heatmap, i)

    heatmap_8bit = (heatmap * 255).astype(np.uint8)

    threshold_value = 200
    _, binary_mask = cv2.threshold(heatmap_8bit, threshold_value, 255, cv2.THRESH_BINARY)

    kernel = np.ones((5,5),np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel) # Removes noise
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel) # Fills holes

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    xyxy_boxes = []
    box_centers = []
    min_contour_area = 100
    for cnt in contours:
        if cv2.contourArea(cnt) > min_contour_area:
            x, y, w, h = cv2.boundingRect(cnt)
            xyxy_boxes.append([x, y, x + w, y + h])
            box_centers.append([x + w/2, y + h/2])

    # plot_heatmap_and_boxes(img, heatmap, xyxy_boxes, i)

    # blobs = blob_log(heatmap, min_sigma=10, max_sigma=500, threshold=0.05)
    # blobs = blob_dog(heatmap, min_sigma=10, max_sigma=500, threshold=0.05)

    # plot_blobs(img, blobs, i)

    print(f"{time.time() - start} to get blobs")

    # xyxy_blobs = []
    # for blob in blobs:
    #     y, x, r = blob
    #     y, x, r = int(y), int(x), int(r)
    #     x1, y1 = x - r, y - r
    #     x2, y2 = x + r, y + r
    #
    #     xyxy_blobs.append([x1, y1, x2, y2])

    # SAM2
    img = Image.open(frame_path)
    img = img.resize((DIFT_IMG_SIZE, DIFT_IMG_SIZE))
    img = np.array(img.convert("RGB"))

    predictor.set_image(img)

    masks, scores, _ = predictor.predict(
        point_coords=np.round(box_centers).astype(np.uint16).reshape(len(xyxy_boxes), 1, 2),
        point_labels=np.ones(len(xyxy_boxes)).reshape(len(xyxy_boxes), 1),
        multimask_output=False,
    )

    plot_heatmap_and_boxes_and_masks(img, heatmap, xyxy_boxes, masks, i)
