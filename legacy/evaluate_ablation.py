import torch
from torch.utils.data import DataLoader, random_split
from dataset import BraTS2DSliceDataset
from model import UNet
from attention_unet import AttentionUNet

def calculate_metrics(preds, targets):
    intersection = (preds * targets).sum()
    union = preds.sum() + targets.sum() - intersection
    
    dice = (2. * intersection + 1e-8) / (preds.sum() + targets.sum() + 1e-8)
    iou = (intersection + 1e-8) / (union + 1e-8)
    return dice.item(), iou.item()

def evaluate_ablation(data_dir, baseline_path, attention_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load Models
    base_model = UNet(in_channels=2, out_channels=1).to(device)
    base_model.load_state_dict(torch.load(baseline_path, map_location=device))
    base_model.eval()

    att_model = AttentionUNet(in_channels=2, out_channels=1).to(device)
    att_model.load_state_dict(torch.load(attention_path, map_location=device))
    att_model.eval()

    # Load Validation Data (Using manual_seed to ensure the same split as training)
    dataset = BraTS2DSliceDataset(data_dir=data_dir, min_tumor_pixels=50, max_cases=50)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    _, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    base_dice_total, base_iou_total = 0, 0
    att_dice_total, att_iou_total = 0, 0

    print("Evaluating models over validation set...")
    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(device), masks.to(device)
            
            # Baseline metrics
            b_preds = (torch.sigmoid(base_model(images)) > 0.5).float()
            b_dice, b_iou = calculate_metrics(b_preds, masks)
            base_dice_total += b_dice
            base_iou_total += b_iou
            
            # Attention metrics
            a_preds = (torch.sigmoid(att_model(images)) > 0.5).float()
            a_dice, a_iou = calculate_metrics(a_preds, masks)
            att_dice_total += a_dice
            att_iou_total += a_iou

    num_batches = len(val_loader)
    print("\n--- Ablation Results ---")
    print(f"Baseline UNet    -> Mean Dice: {base_dice_total/num_batches:.4f} | Mean IoU: {base_iou_total/num_batches:.4f}")
    print(f"Attention UNet   -> Mean Dice: {att_dice_total/num_batches:.4f} | Mean IoU: {att_iou_total/num_batches:.4f}")

if __name__ == "__main__":
    evaluate_ablation("./archive", "brats_unet_baseline.pth", "brats_attention_unet.pth")