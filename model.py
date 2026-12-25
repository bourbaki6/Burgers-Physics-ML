

NU = 0.05

import torch 
from torch import nn
from torch.func import jvp

class Net(nn.Module):

    def __init__(self, n = 128, width = 256, depth = 4):

        super().__init()
        layers = []
        size = n + 1

        for _ in range(depth):
            layers += [nn.Linear(size, width), nn.GELU()]
            size = width
        layers.append(nn.Linear(size, n))
        self.mlp = nn.Sequential(*layers)

    def forward(self, u0, t):
        return u0 + t * self.mlp(torch.cat([u0, t], dim = 1))


def dx(u, order = 1):

    n = u.shape[-1]
    k = torch.arange( n // 2 + 1, device = u.device)
    return torch.fft.irfft((1j * k) ** order * torch.fft.rfft(u), n)

def residual(model, u0, t, nu = NU):

    u, u_t = jvp(lambda s: model(u0, s), (t,), (torch.ones_like(t),))
    return u_t + u * dx(u) - nu * dx(u, 2)

            








