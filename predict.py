import torch
import cv2
import matplotlib.pyplot as plt
import numpy as np
from model import UNet

# load model
model = UNet()
model.load_state_dict(torch.load("unet_brain_tumor.pth", map_location="cpu"))
model.eval()

# load test image
img = cv2.imread("test_image.png", 0)

# resize
img = cv2.resize(img, (256,256))

# normalize
img_norm = img / 255.0

# convert to tensor
img_tensor = torch.tensor(img_norm).unsqueeze(0).unsqueeze(0).float()

# prediction
with torch.no_grad():
    pred = model(img_tensor)

pred = pred.squeeze().numpy()

# threshold to create mask
pred_mask = (pred > 0.5).astype(np.uint8)

# plot results
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.title("MRI")
plt.imshow(img, cmap="gray")

plt.subplot(1,3,2)
plt.title("Predicted Mask")
plt.imshow(pred_mask, cmap="gray")

plt.subplot(1,3,3)
plt.title("Tumor Overlay")
plt.imshow(img, cmap="gray")
plt.imshow(pred_mask, cmap="jet", alpha=0.5)

plt.show()