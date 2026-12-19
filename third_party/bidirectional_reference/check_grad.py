"""A receiver-only loss cannot reach the other agent's private head except via DIAL."""
import random
import numpy as np
import torch
import config as c
from model import CRNN

seed = c.SEEDS[0]
torch.set_num_threads(c.THREADS)
for comm in c.CHANNELS:
    for sender in (0, 1):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        net = CRNN(comm)
        prev = torch.full((8, 2), c.MAX_PROD + 1)
        _, state = net(torch.rand(8, 2, 6), torch.zeros(8), prev)
        q, _ = net(torch.rand(8, 2, 6), torch.full((8,), c.MAX_PROD),
                   torch.zeros_like(prev), state)
        receiver = 1 - sender
        loss = (q[receiver][:, 0] - 1).square().mean()
        loss.backward()
        grad = net.sender[sender].weight.grad.norm().item()
        print(f"comm={comm} sender={sender} receiver={receiver} grad_norm={grad:.8g}")
        enabled = c.CHANNELS[comm][receiver]
        assert np.isfinite(grad) and (grad > 0 if enabled else grad == 0)
        assert net.sender[receiver].weight.grad.norm().item() == 0
print("Gate 3 passed")
