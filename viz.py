import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
from math import sqrt

class Demo:
    def __init__(self, imgs, ft, img_size):
        self.ft = ft # N+1, C, H, W
        self.imgs = imgs
        self.num_imgs = len(imgs)
        self.img_size = img_size
        self.fig = None
        self.axes = None

    def get_heatmap(self, x, y):
        """Process a click at coordinates (x, y) on the source image"""
        with torch.no_grad():
            x, y = int(np.round(x)), int(np.round(y))
            src_ft = self.ft[0].unsqueeze(0)
            src_ft = nn.Upsample(size=(self.img_size, self.img_size), mode='bilinear')(src_ft)
            src_vec = src_ft[0, :, y, x].view(1, -1)  # 1, C
            del src_ft
            torch.cuda.empty_cache()
            
            trg_ft = nn.Upsample(size=(self.img_size, self.img_size), mode='bilinear')(self.ft[1:]) # N, C, H, W
            trg_vec = trg_ft.view(self.num_imgs - 1, -1, self.img_size * self.img_size) # N, C, HW
            del trg_ft
            torch.cuda.empty_cache()
            
            src_vec = F.normalize(src_vec) # 1, C
            trg_vec = F.normalize(trg_vec) # N, C, HW
            cos_map = torch.matmul(src_vec, trg_vec).view(self.num_imgs - 1, self.img_size, self.img_size).cpu().numpy() # N, H, W
            
            heatmap = cos_map[0]
            
            return heatmap
    
    def process_click(self, x, y, alpha=0.45, scatter_size=70):
        """Process a click at coordinates (x, y) on the source image"""
        if self.axes is None:
            print("Please call plot_img_pairs() first")
            return
            
        with torch.no_grad():
            x, y = int(np.round(x)), int(np.round(y))
            src_ft = self.ft[0].unsqueeze(0)
            src_ft = nn.Upsample(size=(self.img_size, self.img_size), mode='bilinear')(src_ft)
            src_vec = src_ft[0, :, y, x].view(1, -1)  # 1, C
            del src_ft
            torch.cuda.empty_cache()
            
            trg_ft = nn.Upsample(size=(self.img_size, self.img_size), mode='bilinear')(self.ft[1:]) # N, C, H, W
            trg_vec = trg_ft.view(self.num_imgs - 1, -1, self.img_size * self.img_size) # N, C, HW
            del trg_ft
            torch.cuda.empty_cache()
            
            src_vec = F.normalize(src_vec) # 1, C
            trg_vec = F.normalize(trg_vec) # N, C, HW
            cos_map = torch.matmul(src_vec, trg_vec).view(self.num_imgs - 1, self.img_size, self.img_size).cpu().numpy() # N, H, W
            
            self.axes[0].clear()
            self.axes[0].imshow(self.imgs[0])
            self.axes[0].axis('off')
            self.axes[0].scatter(x, y, c='r', s=scatter_size)
            self.axes[0].set_title('source image')
            
            for i in range(1, self.num_imgs):
                max_yx = np.unravel_index(cos_map[i-1].argmax(), cos_map[i-1].shape)
                self.axes[i].clear()
                heatmap = cos_map[i-1]
                heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap))  # Normalize to [0, 1]
                self.axes[i].imshow(self.imgs[i])
                self.axes[i].imshow(255 * heatmap, alpha=alpha, cmap='viridis')
                self.axes[i].axis('off')
                self.axes[i].scatter(max_yx[1].item(), max_yx[0].item(), c='r', s=scatter_size)
                self.axes[i].set_title('target image')
            
            del cos_map
            del heatmap
            
    def simulate_click(self, x, y, alpha=0.45, scatter_size=70):
        """Simulate a click at coordinates (x, y) on the source image"""
        self.process_click(x, y, alpha, scatter_size)
        
    def plot_img_pairs(self, fig_size=3, alpha=0.45, scatter_size=70):
        self.fig, self.axes = plt.subplots(1, self.num_imgs, figsize=(fig_size*self.num_imgs, fig_size))
        plt.tight_layout()
        
        for i in range(self.num_imgs):
            self.axes[i].imshow(self.imgs[i])
            self.axes[i].axis('off')
            if i == 0:
                self.axes[i].set_title('source image')
            else:
                self.axes[i].set_title('target image')
                
        def onclick(event):
            if event.inaxes == self.axes[0]:
                self.process_click(event.xdata, event.ydata, alpha, scatter_size)
                
        self.fig.canvas.mpl_connect('button_press_event', onclick)
        plt.show()
        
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

def plot_blobs(img, blobs, i):
    img_for_viz = np.array(img) 

    for blob in blobs:
        y, x, r = blob
        
        y, x, r = int(y), int(x), int(r)

        x1, y1 = x - r, y - r
        x2, y2 = x + r, y + r
        cv2.rectangle(img_for_viz, (x1, y1), (x2, y2), (255, 0, 0), 2)

    plt.figure(figsize=(12, 12))
    plt.imshow(img_for_viz)
    plt.axis('off')
    plt.tight_layout()

    plt.savefig(f"./blob_output/{i}.png")
    plt.close()

def plot_heatmap(img, heatmap, i):
    img_for_viz = np.array(img) 

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

    ax1.imshow(img_for_viz)
    ax1.set_title('Original Image')
    ax1.axis('off')

    ax2.imshow(img_for_viz)
    ax2.imshow(heatmap, cmap='jet', alpha=0.5)
    ax2.set_title('Image with Heatmap')
    ax2.axis('off')

    plt.tight_layout()
    plt.savefig(f"./dift_output/{i}.png")
    plt.close()

def plot_heatmap_and_boxes(img, heatmap, boxes, i):
    img_for_viz = np.array(img) 

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(30, 10))

    ax1.imshow(img_for_viz)
    ax1.set_title('Original Image')
    ax1.axis('off')

    ax2.imshow(img_for_viz)
    ax2.imshow(heatmap, cmap='jet', alpha=0.5)
    ax2.set_title('Image with Heatmap')
    ax2.axis('off')

    ax3.imshow(img_for_viz)
    for box in boxes:
        show_box(box, ax3)
    ax3.axis('off')

    plt.tight_layout()
    plt.savefig(f"./dift_output/{i}.png")
    plt.close()

def plot_heatmap_and_boxes_and_masks(img, pos_heatmap, neg_heatmap, heatmap, boxes, masks, final_boxes, i):
    img_for_viz = np.array(img) 

    fig, axes = plt.subplots(3, 3, figsize=(30, 30))
    ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8, ax9 = axes.flatten()

    ax1.imshow(img_for_viz)
    ax1.set_title('Original Image')
    ax1.axis('off')

    ax2.imshow(img_for_viz)
    ax2.imshow(pos_heatmap, cmap='jet', alpha=0.5)
    ax2.set_title('Image with Pos Heatmap')
    ax2.axis('off')

    ax3.imshow(img_for_viz)
    ax3.imshow(neg_heatmap, cmap='jet', alpha=0.5)
    ax3.set_title('Image with Neg Heatmap')
    ax3.axis('off')

    ax4.imshow(img_for_viz)
    ax4.imshow(heatmap, cmap='jet', alpha=0.5)
    ax4.set_title('Image with Heatmap')
    ax4.axis('off')

    ax5.imshow(img_for_viz)
    for box in boxes:
        show_box(box, ax5)
    ax5.axis('off')

    ax6.imshow(img_for_viz)
    for mask in masks:
        show_mask(mask[0], ax6, random_color=True)

    ax6.axis('off')

    ax7.imshow(img_for_viz)
    for box in final_boxes:
        show_box(box, ax7)
    ax7.axis('off')

    plt.tight_layout()
    plt.savefig(f"./sam2_output/{i}.png")
    plt.close()

def plot_image_for_labeling(img, pos=True):
    img_for_viz = np.array(img) 
    
    fig, ax = plt.subplots()
    ax.imshow(img_for_viz)
    ax.axis('off')

    if pos:
        title = "Click POSITIVE examples of bass. Hit q to finish. Hit backspace to remove the last annotation."
    else:
        title = "Click NEGATIVE examples of bass (shrubs, other plants). Hit q to finish. Hit backspace to remove the last annotation."

    ax.set_title(title, fontsize=14, fontweight='bold')
    
    clicked_points = []
    
    def on_click(event):
        if event.inaxes != ax:
            return
        
        x, y = event.xdata, event.ydata
        
        clicked_points.append((x, y))
        
        if pos:
            ax.plot(x, y, 'go', markersize=8)
        else:
            ax.plot(x, y, 'ro', markersize=8)
        
        plt.draw()
        
        print(f"Clicked at: ({x:.1f}, {y:.1f})")

    def on_key(event):
        if event.key == 'backspace' and clicked_points:
            removed_point = clicked_points.pop()
            print(f"Removed point: ({removed_point[0]:.1f}, {removed_point[1]:.1f})")
            
            ax.clear()
            ax.imshow(img_for_viz)
            ax.axis('off')
            ax.set_title(title, fontsize=14, fontweight='bold')
            
            for x, y in clicked_points:
                ax.plot(x, y, color, markersize=8)
            
            plt.draw()
    
    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('key_press_event', on_key)

    manager = plt.get_current_fig_manager()
    manager.full_screen_toggle()
    
    fig.clicked_points = clicked_points

    plt.show()
    
    return clicked_points

def plot_canon_points(img, points):
    img_for_viz = np.array(img) 

    plt.imshow(img_for_viz)
    plt.axis('off')
    for (x, y) in points:
        plt.scatter(x, y, c='r', s=70)

    return plt

def show_mask(mask, ax, random_color=False, borders = True):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6])
    h, w = mask.shape[-2:]
    mask = mask.astype(np.uint8)
    mask_image =  mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    if borders:
        import cv2
        contours, _ = cv2.findContours(mask,cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE) 
        # Try to smooth contours
        contours = [cv2.approxPolyDP(contour, epsilon=0.01, closed=True) for contour in contours]
        mask_image = cv2.drawContours(mask_image, contours, -1, (1, 1, 1, 0.5), thickness=2) 
    ax.imshow(mask_image)

def show_points(coords, labels, ax, marker_size=375):
    pos_points = coords[labels==1]
    neg_points = coords[labels==0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)   

def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='white', facecolor=(0, 0, 0, 0), lw=2))
