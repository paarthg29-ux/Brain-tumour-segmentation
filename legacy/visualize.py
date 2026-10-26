import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from dataset import BraTS2DSliceDataset
from model import UNet
from attention_unet import AttentionUNet

def compare_models(data_dir, baseline_path, attention_path, num_samples=3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load Baseline Model
    baseline_model = UNet(in_channels=2, out_channels=1).to(device)
    baseline_model.load_state_dict(torch.load(baseline_path, map_location=device))
    baseline_model.eval()

    # Load Attention Model
    attention_model = AttentionUNet(in_channels=2, out_channels=1).to(device)
    attention_model.load_state_dict(torch.load(attention_path, map_location=device))
    attention_model.eval()

    dataset = BraTS2DSliceDataset(data_dir=data_dir, min_tumor_pixels=50, max_cases=50)
    indices = np.random.choice(len(dataset), num_samples, replace=False)

    fig, axes = plt.subplots(num_samples, 5, figsize=(20, 4 * num_samples))

    with torch.no_grad():
        for i, idx in enumerate(indices):
            image, mask = dataset[idx]
            image_input = image.unsqueeze(0).to(device)
            
            # Get Predictions
            base_logits = baseline_model(image_input)
            base_pred = (torch.sigmoid(base_logits) > 0.5).float().cpu().squeeze().numpy()
            
            att_logits = attention_model(image_input)
            att_pred = (torch.sigmoid(att_logits) > 0.5).float().cpu().squeeze().numpy()
            
            flair = image[0].numpy()
            gt_mask = mask.squeeze().numpy()

            # Plotting
            axes[i, 0].imshow(flair, cmap='gray')
            axes[i, 0].set_title("Input: FLAIR")
            axes[i, 1].imshow(image[1].numpy(), cmap='gray')
            axes[i, 1].set_title("Input: T1ce")
            axes[i, 2].imshow(gt_mask, cmap='gray')
            axes[i, 2].set_title("Ground Truth Mask")
            axes[i, 3].imshow(base_pred, cmap='gray')
            axes[i, 3].set_title("Baseline Prediction")
            axes[i, 4].imshow(att_pred, cmap='gray')
            axes[i, 4].set_title("Attention Prediction")

            for ax in axes[i]:
                ax.axis('off')

    plt.tight_layout()
    plt.savefig("model_comparison.png")
    print("Saved comparison plot to model_comparison.png")

if __name__ == "__main__":
    compare_models("./archive", "brats_unet_baseline.pth", "brats_attention_unet.pth")