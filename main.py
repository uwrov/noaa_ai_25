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
from scipy import ndimage
from skimage.segmentation import watershed
from skimage.morphology import local_maxima
from sklearn.cluster import DBSCAN, MeanShift
from scipy.ndimage import label, maximum_filter
from skimage.morphology import disk, opening, closing
from skimage.measure import regionprops
from sam2_dir.sam2.sam2_image_predictor import SAM2ImagePredictor
from skimage.feature import blob_log, blob_dog
import torch.nn as nn
import torch.nn.functional as F
import cv2
from scipy import ndimage
from skimage.segmentation import watershed
from skimage.morphology import local_maxima
from sklearn.cluster import DBSCAN, MeanShift
from scipy.ndimage import label, maximum_filter
from skimage.morphology import disk, opening, closing
from skimage.measure import regionprops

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
NEG_WEIGHT = 2

if RANDOM:
    random.shuffle(files)
else:
    files = sorted(files)

def masks_to_boxes(masks):
    masks = masks.squeeze(1)
    xyxy_boxes = []

    for mask in masks:
        xyxy_box = []
        mask_coords = np.where(mask == 1)
        xyxy_box.append(np.min(mask_coords[1]))
        xyxy_box.append(mask_coords[0][0])
        xyxy_box.append(np.max(mask_coords[1]))
        xyxy_box.append(mask_coords[0][-1])

        if xyxy_box[2] - xyxy_box[0] < 600:
            xyxy_boxes.append(xyxy_box)

    return xyxy_boxes

def postprocess_boxes(boxes, containment_threshold=0.8):
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1) * (y2 - y1)
    order = areas.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        intersection = w * h

        containment_metric = intersection / (areas[order[1:]] + 1e-5)

        inds = np.where(containment_metric <= containment_threshold)[0]

        order = order[inds + 1]

    return boxes[keep]

# ============= BLOB DETECTION ALGORITHMS SUITE =============

def watershed_peaks(heatmap, threshold=0.85):
    """Original watershed-based peak detection."""
    # smoothed = ndimage.gaussian_filter(heatmap, sigma=1.0)
    
    local_maxima_mask = local_maxima(heatmap)
    
    high_confidence_maxima = local_maxima_mask & (heatmap > threshold)
    
    markers, _ = ndimage.label(high_confidence_maxima)
    
    labels = watershed(-heatmap, markers, mask=heatmap > threshold * 0.5)
    
    centers = []
    boxes = []
    
    for label_id in range(1, np.max(labels) + 1):
        mask = labels == label_id
        # if np.sum(mask) < 10:  # Skip very small regions
        #     continue
            
        # Find centroid
        coords = np.where(mask)
        y_center = int(np.mean(coords[0]))
        x_center = int(np.mean(coords[1]))
        
        # Create bounding box
        y_min, y_max = np.min(coords[0]), np.max(coords[0])
        x_min, x_max = np.min(coords[1]), np.max(coords[1])
        
        # Add some padding
        padding = 10
        x1 = max(0, x_min - padding)
        y1 = max(0, y_min - padding)
        x2 = min(heatmap.shape[1], x_max + padding)
        y2 = min(heatmap.shape[0], y_max + padding)
        
        centers.append([x_center, y_center])
        boxes.append([x1, y1, x2, y2])
    
    return centers, boxes

def adaptive_threshold_blobs(heatmap, min_threshold=0.5, max_threshold=0.9, num_thresholds=5, min_area=50):
    """Multi-threshold connected components for multi-scale detection."""
    centers = []
    boxes = []
    used_pixels = np.zeros_like(heatmap, dtype=bool)
    
    thresholds = np.linspace(max_threshold, min_threshold, num_thresholds)
    
    for thresh in thresholds:
        binary = (heatmap > thresh) & ~used_pixels
        
        # Apply morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        
        labeled, num_features = label(binary)
        
        for i in range(1, num_features + 1):
            mask = labeled == i
            if np.sum(mask) < min_area:
                continue
                
            coords = np.where(mask)
            y_center = int(np.mean(coords[0]))
            x_center = int(np.mean(coords[1]))
            
            y_min, y_max = np.min(coords[0]), np.max(coords[0])
            x_min, x_max = np.min(coords[1]), np.max(coords[1])
            
            padding = 10
            x1 = max(0, x_min - padding)
            y1 = max(0, y_min - padding)
            x2 = min(heatmap.shape[1], x_max + padding)
            y2 = min(heatmap.shape[0], y_max + padding)
            
            centers.append([x_center, y_center])
            boxes.append([x1, y1, x2, y2])
            
            used_pixels |= mask
    
    return centers, boxes

def dbscan_clustering_blobs(heatmap, threshold=0.5, eps=20, min_samples=10):
    """DBSCAN clustering for handling clustered fish."""
    high_conf_pixels = np.where(heatmap > threshold)
    points = np.column_stack((high_conf_pixels[1], high_conf_pixels[0]))  # x, y format
    
    if len(points) == 0:
        return [], []
    
    # Weight by confidence
    weights = heatmap[high_conf_pixels]
    
    # Perform DBSCAN
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(points, sample_weight=weights)
    
    centers = []
    boxes = []
    
    unique_labels = set(clustering.labels_)
    unique_labels.discard(-1)  # Remove noise label
    
    for label_id in unique_labels:
        cluster_mask = clustering.labels_ == label_id
        cluster_points = points[cluster_mask]
        cluster_weights = weights[cluster_mask]
        
        # Weighted centroid
        x_center = int(np.average(cluster_points[:, 0], weights=cluster_weights))
        y_center = int(np.average(cluster_points[:, 1], weights=cluster_weights))
        
        # Bounding box
        x_min, y_min = np.min(cluster_points, axis=0)
        x_max, y_max = np.max(cluster_points, axis=0)
        
        padding = 15
        x1 = max(0, x_min - padding)
        y1 = max(0, y_min - padding)
        x2 = min(heatmap.shape[1], x_max + padding)
        y2 = min(heatmap.shape[0], y_max + padding)
        
        centers.append([x_center, y_center])
        boxes.append([x1, y1, x2, y2])
    
    return centers, boxes

def mean_shift_blobs(heatmap, threshold=0.6, bandwidth=30):
    """Mean shift clustering for smooth density-based detection."""
    high_conf_pixels = np.where(heatmap > threshold)
    points = np.column_stack((high_conf_pixels[1], high_conf_pixels[0]))
    
    if len(points) == 0:
        return [], []
    
    # Sample if too many points
    if len(points) > 5000:
        indices = np.random.choice(len(points), 5000, replace=False)
        points = points[indices]
    
    ms = MeanShift(bandwidth=bandwidth, bin_seeding=True)
    ms.fit(points)
    
    centers = []
    boxes = []
    
    unique_labels = set(ms.labels_)
    
    for label_id in unique_labels:
        cluster_mask = ms.labels_ == label_id
        cluster_points = points[cluster_mask]
        
        # Use mean shift center
        center = ms.cluster_centers_[label_id]
        x_center = int(center[0])
        y_center = int(center[1])
        
        # Bounding box
        x_min, y_min = np.min(cluster_points, axis=0)
        x_max, y_max = np.max(cluster_points, axis=0)
        
        padding = 12
        x1 = max(0, x_min - padding)
        y1 = max(0, y_min - padding)
        x2 = min(heatmap.shape[1], x_max + padding)
        y2 = min(heatmap.shape[0], y_max + padding)
        
        centers.append([x_center, y_center])
        boxes.append([x1, y1, x2, y2])
    
    return centers, boxes

def regional_maxima_nms(heatmap, min_distance=30, threshold=0.6):
    """Regional maxima with non-maximum suppression."""
    # Find local maxima
    neighborhood_size = min_distance
    local_max = maximum_filter(heatmap, size=neighborhood_size) == heatmap
    
    # Threshold
    peaks = local_max & (heatmap > threshold)
    
    # Get peak coordinates and values
    peak_coords = np.where(peaks)
    peak_values = heatmap[peak_coords]
    
    # Sort by confidence
    sorted_indices = np.argsort(peak_values)[::-1]
    
    centers = []
    boxes = []
    suppressed = np.zeros(len(sorted_indices), dtype=bool)
    
    for i in range(len(sorted_indices)):
        if suppressed[i]:
            continue
            
        idx = sorted_indices[i]
        y, x = peak_coords[0][idx], peak_coords[1][idx]
        
        # Suppress nearby peaks
        for j in range(i + 1, len(sorted_indices)):
            if suppressed[j]:
                continue
            idx2 = sorted_indices[j]
            y2, x2 = peak_coords[0][idx2], peak_coords[1][idx2]
            
            dist = np.sqrt((x - x2)**2 + (y - y2)**2)
            if dist < min_distance:
                suppressed[j] = True
        
        # Create box around peak
        box_size = min_distance // 2
        x1 = max(0, x - box_size)
        y1 = max(0, y - box_size)
        x2 = min(heatmap.shape[1], x + box_size)
        y2 = min(heatmap.shape[0], y + box_size)
        
        centers.append([x, y])
        boxes.append([x1, y1, x2, y2])
    
    return centers, boxes

def morphological_blobs(heatmap, threshold=0.5, min_size=30, max_size=500):
    """Morphological operations for robust blob detection."""
    # Threshold
    binary = (heatmap > threshold).astype(np.uint8)
    
    # Morphological operations
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    
    # Remove noise
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small)
    # Fill holes
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_large)
    
    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    centers = []
    boxes = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        
        if area < min_size or area > max_size * max_size:
            continue
        
        # Get moments for centroid
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            continue
        
        # Bounding box
        x, y, w, h = cv2.boundingRect(contour)
        
        padding = 8
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(heatmap.shape[1], x + w + padding)
        y2 = min(heatmap.shape[0], y + h + padding)
        
        centers.append([cx, cy])
        boxes.append([x1, y1, x2, y2])
    
    return centers, boxes

def hierarchical_detection(heatmap, scales=[10, 20, 40], threshold=0.5):
    """Multi-scale hierarchical blob detection for varying fish sizes."""
    all_centers = []
    all_boxes = []
    all_scores = []
    
    for scale in scales:
        # Smooth at this scale
        smoothed = ndimage.gaussian_filter(heatmap, sigma=scale/4)
        
        # Find blobs at this scale
        blobs = blob_log(smoothed, min_sigma=scale/2, max_sigma=scale*2, 
                        threshold=threshold, overlap=0.3)
        
        for blob in blobs:
            y, x, r = blob
            y, x, r = int(y), int(x), int(r)
            
            # Score based on peak value and scale
            score = smoothed[y, x] * (1.0 / (1.0 + np.abs(r - scale) / scale))
            
            padding = int(r * 0.3)
            x1 = max(0, x - r - padding)
            y1 = max(0, y - r - padding)
            x2 = min(heatmap.shape[1], x + r + padding)
            y2 = min(heatmap.shape[0], y + r + padding)
            
            all_centers.append([x, y])
            all_boxes.append([x1, y1, x2, y2])
            all_scores.append(score)
    
    # Non-maximum suppression
    if len(all_boxes) == 0:
        return [], []
    
    # Simple NMS
    boxes_array = np.array(all_boxes)
    scores_array = np.array(all_scores)
    
    # Sort by score
    order = scores_array.argsort()[::-1]
    
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        if order.size == 1:
            break
        
        # Calculate IoU
        xx1 = np.maximum(boxes_array[i, 0], boxes_array[order[1:], 0])
        yy1 = np.maximum(boxes_array[i, 1], boxes_array[order[1:], 1])
        xx2 = np.minimum(boxes_array[i, 2], boxes_array[order[1:], 2])
        yy2 = np.minimum(boxes_array[i, 3], boxes_array[order[1:], 3])
        
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        
        inter = w * h
        area_i = (boxes_array[i, 2] - boxes_array[i, 0]) * (boxes_array[i, 3] - boxes_array[i, 1])
        area_rest = (boxes_array[order[1:], 2] - boxes_array[order[1:], 0]) * \
                   (boxes_array[order[1:], 3] - boxes_array[order[1:], 1])
        
        iou = inter / (area_i + area_rest - inter)
        
        # Keep boxes with IoU less than threshold
        inds = np.where(iou <= 0.3)[0]
        order = order[inds + 1]
    
    final_centers = [all_centers[i] for i in keep]
    final_boxes = [all_boxes[i] for i in keep]
    
    return final_centers, final_boxes

def laplacian_of_gaussian_blobs(heatmap, sigma_range=(5, 50), num_sigma=10, threshold=0.3):
    """LoG blob detection with enhanced parameters for underwater scenes."""
    # Apply LoG at multiple scales
    sigma_list = np.linspace(sigma_range[0], sigma_range[1], num_sigma)
    
    # Create scale space
    scale_space = []
    for sigma in sigma_list:
        # Apply Gaussian
        gaussian = ndimage.gaussian_filter(heatmap, sigma)
        # Apply Laplacian
        laplacian = ndimage.gaussian_laplace(gaussian, sigma) * sigma ** 2
        scale_space.append(laplacian)
    
    scale_space = np.array(scale_space)
    
    # Find local maxima in scale space
    local_maxima_3d = (scale_space == maximum_filter(scale_space, size=(3, 5, 5)))
    
    # Threshold
    local_maxima_3d &= (scale_space > threshold)
    
    # Get blob locations
    blobs = np.where(local_maxima_3d)
    
    centers = []
    boxes = []
    
    for i in range(len(blobs[0])):
        scale_idx = blobs[0][i]
        y = blobs[1][i]
        x = blobs[2][i]
        
        sigma = sigma_list[scale_idx]
        r = int(sigma * np.sqrt(2))
        
        padding = int(r * 0.4)
        x1 = max(0, x - r - padding)
        y1 = max(0, y - r - padding)
        x2 = min(heatmap.shape[1], x + r + padding)
        y2 = min(heatmap.shape[0], y + r + padding)
        
        centers.append([x, y])
        boxes.append([x1, y1, x2, y2])
    
    return centers, boxes

# Dictionary of all detection methods for easy switching
DETECTION_METHODS = {
    'watershed': watershed_peaks,
    'adaptive_threshold': adaptive_threshold_blobs,
    'dbscan': dbscan_clustering_blobs,
    'mean_shift': mean_shift_blobs,
    'regional_maxima': regional_maxima_nms,
    'morphological': morphological_blobs,
    'hierarchical': hierarchical_detection,
    'log': laplacian_of_gaussian_blobs
}

# Select which method to use
DETECTION_METHOD = 'watershed'  # Change this to try different methods
AUTO_MASK = False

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
    if AUTO_MASK:
        img = Image.open(frame_path)
        img = np.array(img.convert("RGB"))
        masks = mask_generator.generate(img)
        plt.figure(figsize=(20, 20))
        plt.imshow(img)
        show_anns(masks)
        plt.axis('off')
        plt.savefig(f"./sam2_output/{i}.png")
    else:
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

        pos_heatmaps = []
        neg_heatmaps = []
        print(f"{time.time() - start} to prep img")

        for j, source_features in enumerate(ground_truth_features):
            if len(pos_source_vectors[j]) > 0:
                pos_heatmap = get_heatmap(pos_source_vectors[j], img_features)
                
                pos_heatmaps.extend(list(pos_heatmap))

            if len(neg_source_vectors[j]) > 0:
                neg_heatmap = get_heatmap(neg_source_vectors[j], img_features)
                
                neg_heatmaps.extend(list(neg_heatmap))
        print(f"{time.time() - start} to get heatmaps")

        pos_heatmaps = torch.mean(torch.stack(pos_heatmaps), axis=0)
        neg_heatmaps = torch.mean(torch.stack(neg_heatmaps), axis=0)
        
        heatmap = (pos_heatmaps + neg_heatmaps * -NEG_WEIGHT).detach().cpu().numpy()
        pos_heatmaps = pos_heatmaps.detach().cpu().numpy()
        neg_heatmaps = neg_heatmaps.detach().cpu().numpy()

        heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap))  # Normalize to [0, 1]
        print(f"{time.time() - start} to normalize heatmaps")
        
        # Use selected detection method
        detection_func = DETECTION_METHODS[DETECTION_METHOD]
        box_centers, xyxy_boxes = detection_func(heatmap)
        
        print(f"{time.time() - start} to get blobs using {DETECTION_METHOD}, found {len(box_centers)} bass")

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

        bad_boxes = masks_to_boxes(masks)
        good_boxes = postprocess_boxes(np.array(bad_boxes))

        plot_heatmap_and_boxes_and_masks(img, pos_heatmaps, neg_heatmaps, heatmap, xyxy_boxes, masks, good_boxes, i)
