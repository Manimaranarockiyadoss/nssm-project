import torch
import torch.nn as nn

class SimpleNSSM(nn.Module):
    def __init__(self, input_size=5, latent_dim=16):
        super().__init__()
        self.latent_dim = latent_dim
        
        self.transition = nn.LSTM(input_size, latent_dim, batch_first=True)
        self.emission = nn.Linear(latent_dim, 1)

    def forward(self, x):
        latent, _ = self.transition(x)
        output = self.emission(latent)
        return output
