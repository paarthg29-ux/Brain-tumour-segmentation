import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from dataset import BraTS2DSliceDataset
from model import UNet

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs = probs.view(-1)
        targets = targets.view(-1)
        intersection = (probs * targets).sum()
        dice = (2. * intersection + self.smooth) / (probs.sum() + targets.sum() + self.smooth)
        return 1. - dice

def train_baseline(data_dir, epochs=5, batch_size=8, lr=1e-4):
    # GPU Check & Setup
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"--- GPU DETECTED: {torch.cuda.get_device_name(0)} ---")
    else:
        device = torch.device("cpu")
        print("--- NO GPU DETECTED. Running on CPU ---")
        print("Note: If you have an NVIDIA GPU, verify PyTorch with CUDA is installed.")

    # Load dataset
    dataset = BraTS2DSliceDataset(data_dir=data_dir, min_tumor_pixels=50, max_cases=50)
    
    if len(dataset) == 0:
        print("ERROR: Dataset is empty! Please check your archive path.")
        sys.exit(1)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    # Windows multi-threading fix: num_workers=0
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available())
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

    # Model, Loss, Optimizer
    model = UNet(in_channels=2, out_channels=1).to(device)
    bce_fn = nn.BCEWithLogitsLoss()
    dice_fn = DiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Training Loop
    print("\nStarting Training...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            
            logits = model(images)
            loss = bce_fn(logits, masks) + dice_fn(logits, masks)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()

        # Validation Step
        model.eval()
        val_dice = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                logits = model(images)
                preds = (torch.sigmoid(logits) > 0.5).float()
                
                intersection = (preds * masks).sum()
                dice = (2. * intersection + 1e-8) / (preds.sum() + masks.sum() + 1e-8)
                val_dice += dice.item()

        print(f"Epoch [{epoch+1}/{epochs}] | "
              f"Train Loss: {train_loss/len(train_loader):.4f} | "
              f"Val Dice Score: {val_dice/len(val_loader):.4f}")

    torch.save(model.state_dict(), "brats_unet_baseline.pth")
    print("\nModel saved to brats_unet_baseline.pth")

if __name__ == "__main__":

    PATH_TO_BRATS = (
        "./archive/"
        "BraTS2020_TrainingData/"
        "MICCAI_BraTS2020_TrainingData"
    )

    train_baseline(
        data_dir=PATH_TO_BRATS
    )