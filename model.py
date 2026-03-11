import torch
import torch.nn as nn

class UNet(nn.Module):
    
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1,64,3,padding=1),
            nn.ReLU(),
            nn.Conv2d(64,64,3,padding=1),
            nn.ReLU()
        )

        self.pool = nn.MaxPool2d(2)

        self.decoder = nn.Sequential(
            nn.Conv2d(64,64,3,padding=1),
            nn.ReLU(),
            nn.Conv2d(64,1,1)
        )

    def forward(self,x):

        x1 = self.encoder(x)
        x2 = self.pool(x1)
        out = self.decoder(x1)

        return torch.sigmoid(out)