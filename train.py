import torch
import cv2
import os
import numpy as np
from model import UNet

# device
device = "cuda" if torch.cuda.is_available() else "cpu"

# model
model = UNet().to(device)

# optimizer + loss
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
loss_fn = torch.nn.BCELoss()

# dataset folders
image_dir = "images"
mask_dir = "masks"

# get filenames
image_files = sorted(os.listdir(image_dir))
mask_files = sorted(os.listdir(mask_dir))

print("Images found:", len(image_files))

epochs = 20

for epoch in range(epochs):

    total_loss = 0

    for img_name, mask_name in zip(image_files, mask_files):

        img_path = os.path.join(image_dir, img_name)
        mask_path = os.path.join(mask_dir, mask_name)

        # read images
        img = cv2.imread(img_path, 0)
        mask = cv2.imread(mask_path, 0)

        if img is None or mask is None:
            continue

        # resize
        img = cv2.resize(img, (256,256))
        mask = cv2.resize(mask, (256,256))

        # normalize
        img = img / 255.0
        mask = mask / 255.0

        # convert to tensor
        img = torch.tensor(img).unsqueeze(0).unsqueeze(0).float().to(device)
        mask = torch.tensor(mask).unsqueeze(0).unsqueeze(0).float().to(device)

        # forward pass
        pred = model(img)

        # loss
        loss = loss_fn(pred, mask)

        # backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs}  Loss: {total_loss:.4f}")

# save model
torch.save(model.state_dict(), "unet_brain_tumor.pth")

print("Training complete")