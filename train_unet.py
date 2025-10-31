import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from train_model import SpineDataset
from unet_model import UNet

# Dataset Paths
image_dir = 'spine_stenosis_project/data/images'
mask_dir = 'spine_stenosis_project/data/masks'

# Load Dataset & DataLoader
dataset = SpineDataset(image_dir, mask_dir)
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

# Load U-Net Model
model = UNet()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# Loss and Optimizer
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training Loop
epochs = 5
for epoch in range(epochs):
    model.train()
    epoch_loss = 0.0
    for images, masks in dataloader:
        images, masks = images.to(device), masks.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
    
    print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(dataloader):.4f}")

# Save the trained model
torch.save(model.state_dict(), "spine_unet_model.pth")
print("Model saved successfully as 'spine_unet_model.pth'")
