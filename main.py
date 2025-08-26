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

# Patch huggingface
import huggingface_hub

from viz import show_anns, Demo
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

img_list = []
features = []
prompt = f'an image of a black sea bass'

img = Image.open("canonical_images/frame_002158.jpg")
img = img.convert('RGB')
img = img.resize((DIFT_IMG_SIZE, DIFT_IMG_SIZE))
ground_truth_image = img
img_tensor = PIL_to_tensor(img).float() / 255.0
ground_truth_features = dift.forward(img_tensor, prompt=prompt, up_ft_index=1, ensemble_size=8)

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
    img_features = dift.forward(img_tensor, prompt="test", ensemble_size=2)
    demo = Demo([ground_truth_image, img], torch.cat([ground_truth_features, img_features], axis=0), DIFT_IMG_SIZE)
    demo.plot_img_pairs()
    demo.simulate_click(600, 440)
    demo.fig.savefig(f"dift_output/dift_{i}.png")
    plt.close(demo.fig)
