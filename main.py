import os

import hydra
from hydra.core.global_hydra import GlobalHydra
from hydra.initialize import initialize_config_dir
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from sam2_dir.sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2_dir.sam2.build_sam import build_sam2

# Patch huggingface
import huggingface_hub
huggingface_hub.cached_download = huggingface_hub.hf_hub_download

# Patch xformers
import diffusers
orig = diffusers.DiffusionPipeline.enable_xformers_memory_efficient_attention
def safe_xformers(self, *args, **kwargs):
    try: orig(self, *args, **kwargs)
    except: pass
diffusers.DiffusionPipeline.enable_xformers_memory_efficient_attention = safe_xformers

from dift import SDFeaturizer

device = 'cuda' if torch.cuda.is_available() else 'cpu'

dir = "frames"

PIL_to_tensor = transforms.Compose([
    transforms.PILToTensor()
])

def show_anns(anns, borders=True):
    if len(anns) == 0:
        return
    sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
    ax = plt.gca()
    ax.set_autoscale_on(False)

    img = np.ones((sorted_anns[0]['segmentation'].shape[0], sorted_anns[0]['segmentation'].shape[1], 4))
    img[:, :, 3] = 0
    for ann in sorted_anns:
        m = ann['segmentation']
        color_mask = np.concatenate([np.random.random(3), [0.5]])
        img[m] = color_mask 
        if borders:
            import cv2
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE) 
            # Try to smooth contours
            contours = [cv2.approxPolyDP(contour, epsilon=0.01, closed=True) for contour in contours]
            cv2.drawContours(img, contours, -1, (0, 0, 1, 0.4), thickness=1) 

    ax.imshow(img)

sam2_checkpoint = "./sam2_dir/checkpoints/sam2.1_hiera_large.pt"
model_cfg = "sam2.1/sam2.1_hiera_l.yaml"

GlobalHydra.instance().clear()
hydra.initialize(config_path="./sam2_dir/sam2/configs", version_base=None)

sam2 = build_sam2(model_cfg, sam2_checkpoint, device=device, apply_postprocessing=False)
dift = SDFeaturizer(sd_id='stabilityai/stable-diffusion-2-1')

mask_generator = SAM2AutomaticMaskGenerator(sam2)

for i, frame in enumerate(os.listdir(dir)):
    print(f"Processing frame {i}...")
    frame_path = os.path.join(dir, frame)

    # SAM2
    img = Image.open(frame_path)
    img = np.array(img.convert("RGB"))
    masks = mask_generator.generate(img)

    # DIFT
    img_tensor = PIL_to_tensor(Image.open(frame_path)).float() / 255.0
    dift.forward(img_tensor, prompt="test", ensemble_size=2)
