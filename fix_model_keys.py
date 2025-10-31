import torch

# Path to your original checkpoint
model_path = "spine_unet_model.pth"

# Load checkpoint
checkpoint = torch.load(model_path, map_location="cpu")

print("✅ Loaded model keys (last few):", list(checkpoint.keys())[-5:])

# Rename mismatched keys
if "final_conv.weight" in checkpoint:
    checkpoint["conv_final.weight"] = checkpoint.pop("final_conv.weight")
if "final_conv.bias" in checkpoint:
    checkpoint["conv_final.bias"] = checkpoint.pop("final_conv.bias")

print("✅ After renaming (last few):", list(checkpoint.keys())[-5:])

# Save fixed checkpoint
fixed_path = "spine_unet_model_fixed.pth"
torch.save(checkpoint, fixed_path)

print(f"🎉 Fixed model saved as {fixed_path}")
