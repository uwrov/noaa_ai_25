import os

import hydra
from hydra.core.global_hydra import GlobalHydra
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from sam2_dir.sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2_dir.sam2.build_sam import build_sam2

from skimage.feature import blob_log
import torch.nn as nn
import torch.nn.functional as F

# Patch huggingface
import huggingface_hub

from viz import plot_blobs, plot_canon_points, plot_heatmap, show_anns, Demo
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

ground_truth_features = []
point_coordinates = [
    [(600, 400), (200, 440), (840, 420), (620, 545)],
]
prompt = f'an image of a black sea bass'
canon_dir = "canonical_images"
for i, canonical_image in enumerate(sorted(os.listdir(canon_dir))):
    img_path = os.path.join(canon_dir, canonical_image)
    img = Image.open(img_path)
    img = img.convert('RGB')
    img = img.resize((DIFT_IMG_SIZE, DIFT_IMG_SIZE))

    plot_canon_points(img, point_coordinates[i])
    plt.savefig(f"canon_labeled/{canonical_image}")
    plt.close()

    img_tensor = PIL_to_tensor(img).float() / 255.0
    ground_truth_features.append(dift.forward(img_tensor, prompt=prompt, up_ft_index=1, ensemble_size=8))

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

os.makedirs("dift_output", exist_ok=True)
os.makedirs("blob_output", exist_ok=True)

def get_heatmap(x, y, source_features, target_features):
    with torch.no_grad():
        x, y = int(np.round(x)), int(np.round(y))
        src_ft = nn.Upsample(size=(DIFT_IMG_SIZE, DIFT_IMG_SIZE), mode='bilinear')(source_features)
        src_vec = src_ft[0, :, y, x].view(1, -1)  # 1, C
        del src_ft
        torch.cuda.empty_cache()
        
        trg_ft = nn.Upsample(size=(DIFT_IMG_SIZE, DIFT_IMG_SIZE), mode='bilinear')(target_features) # N, C, H, W
        trg_vec = trg_ft.view(1, -1, DIFT_IMG_SIZE * DIFT_IMG_SIZE) # N, C, HW
        del trg_ft
        torch.cuda.empty_cache()
        
        src_vec = F.normalize(src_vec) # 1, C
        trg_vec = F.normalize(trg_vec) # N, C, HW
        cos_map = torch.matmul(src_vec, trg_vec).view(1, DIFT_IMG_SIZE, DIFT_IMG_SIZE).cpu().numpy() # N, H, W
        
        heatmap = cos_map[0]
        
        return heatmap

for i, frame in enumerate(sorted(os.listdir(dir))):
    # First frame a fish appears is 188
    if i < 188:
        continue

    # Process every few frames for now
    if i % 10 != 0:
        continue

    print(f"Processing frame {i}...")
    frame_path = os.path.join(dir, frame)
    print(frame_path)

    # SAM2
    # img = Image.open(frame_path)
    # img = np.array(img.convert("RGB"))
    # masks = mask_generator.generate(img)
    # plt.figure(figsize=(20, 20))
    # plt.imshow(img)
    # show_anns(masks)
    # plt.axis('off')
    # plt.savefig("sam2.png")

    # DIFT
    img = Image.open(frame_path)
    img = img.convert('RGB')
    img = img.resize((DIFT_IMG_SIZE, DIFT_IMG_SIZE))
    img_tensor = PIL_to_tensor(img).float() / 255.0
    img_features = dift.forward(img_tensor, prompt=prompt, ensemble_size=2)

    heatmap = np.empty((DIFT_IMG_SIZE, DIFT_IMG_SIZE))
    for i, source_features in enumerate(ground_truth_features):
        for (x, y) in point_coordinates[i]:
            heatmap += get_heatmap(x, y, source_features, img_features)

    heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap))  # Normalize to [0, 1]
    blobs = blob_log(heatmap, min_sigma=10, max_sigma=60, threshold=0.15)

    plot_heatmap(img, heatmap)
    plt.savefig(f"dift_output/{i}.png")
    plt.close()
    plot_blobs(img, blobs)
    plt.savefig(f"blob_output/{i}.png")
    plt.close()
