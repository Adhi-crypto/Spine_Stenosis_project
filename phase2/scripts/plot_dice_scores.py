import os
import torch
import torch.nn as nn
import pandas as pd
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

# ------------------- U-Net Model ------------------- #
class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super(UNet, self).__init__()
        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.ReLU(inplace=True)
            )
        self.encoder1 = conv_block(in_channels,64)
        self.encoder2 = conv_block(64,128)
        self.encoder3 = conv_block(128,256)
        self.encoder4 = conv_block(256,512)
        self.pool = nn.MaxPool2d(2,2)
        self.bottleneck = conv_block(512,1024)
        self.upconv4 = nn.ConvTranspose2d(1024,512,2,2)
        self.decoder4 = conv_block(1024,512)
        self.upconv3 = nn.ConvTranspose2d(512,256,2,2)
        self.decoder3 = conv_block(512,256)
        self.upconv2 = nn.ConvTranspose2d(256,128,2,2)
        self.decoder2 = conv_block(256,128)
        self.upconv1 = nn.ConvTranspose2d(128,64,2,2)
        self.decoder1 = conv_block(128,64)
        self.final_conv = nn.Conv2d(64,out_channels,1)

    def forward(self,x):
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))
        e4 = self.encoder4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.upconv4(b)
        d4 = torch.cat((d4,e4),dim=1)
        d4 = self.decoder4(d4)
        d3 = self.upconv3(d4)
        d3 = torch.cat((d3,e3),dim=1)
        d3 = self.decoder3(d3)
        d2 = self.upconv2(d3)
        d2 = torch.cat((d2,e2),dim=1)
        d2 = self.decoder2(d2)
        d1 = self.upconv1(d2)
        d1 = torch.cat((d1,e1),dim=1)
        d1 = self.decoder1(d1)
        out = self.final_conv(d1)
        return out

# ------------------- Paths ------------------- #
test_images_dir = r"C:\Users\adith\spine_stenosis_project\phase2\dataset\images"
test_masks_dir = r"C:\Users\adith\spine_stenosis_project\phase2\dataset\masks"
model_path = r"C:\Users\adith\spine_stenosis_project\phase2\models\unet_phase2.pth"
results_csv = r"C:\Users\adith\spine_stenosis_project\phase2\results\dice_scores.csv"
figure_path = r"C:\Users\adith\spine_stenosis_project\phase2\results\dice_scores_plot.png"

# ------------------- Device & Model ------------------- #
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = UNet(in_channels=1,out_channels=1)
model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
model.to(device)
model.eval()

# ------------------- Dice Score Function ------------------- #
def dice_score(pred, target):
    smooth = 1e-6
    pred = pred.flatten()
    target = target.flatten()
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)

# ------------------- Transform ------------------- #
transform = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.ToTensor()
])

# ------------------- Compute Dice Scores ------------------- #
results = []
image_files = os.listdir(test_images_dir)
if not image_files:
    print("No images found in:", test_images_dir)
else:
    print(f"Found {len(image_files)} test images.")

for img_name in image_files:
    print("Processing:", img_name)
    img_path = os.path.join(test_images_dir,img_name)
    mask_path = os.path.join(test_masks_dir,img_name)
    
    image = transform(Image.open(img_path).convert('L')).unsqueeze(0).to(device)
    mask = transform(Image.open(mask_path).convert('L')).to(device)
    mask = (mask > 0.5).float()
    
    with torch.no_grad():
        pred = model(image)
        pred = torch.sigmoid(pred)
        pred = (pred > 0.5).float()
    
    score = dice_score(pred.cpu(), mask.cpu())
    results.append((img_name,float(score)))

# ------------------- Save CSV ------------------- #
os.makedirs(os.path.dirname(results_csv), exist_ok=True)
df = pd.DataFrame(results, columns=['Image_Name','Dice_Score'])
df.to_csv(results_csv,index=False)
print(f'Dice scores saved to {results_csv}')

# ------------------- Plot Dice Scores ------------------- #
df_sorted = df.sort_values(by='Dice_Score', ascending=False)
plt.figure(figsize=(12,6))
plt.bar(df_sorted['Image_Name'], df_sorted['Dice_Score'], color='skyblue')
plt.xticks(rotation=90)
plt.ylim(0,1)
plt.xlabel('Test Images')
plt.ylabel('Dice Score')
plt.title('Segmentation Performance on Test Images')
plt.tight_layout()
plt.savefig(figure_path)
plt.show()
print(f'Figure saved to {figure_path}')
