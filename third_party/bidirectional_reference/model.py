"""Shared recurrent Q network with a one-stage DIAL channel."""
import torch
from torch import nn
import config as c


class CRNN(nn.Module):
    def __init__(self, comm):
        super().__init__()
        self.register_buffer("channel", torch.tensor(c.CHANNELS[comm], dtype=torch.float32).view(1,2,1),
                             persistent=False)
        h = c.HIDDEN
        self.task = nn.Sequential(nn.Linear(6, h), nn.ReLU(), nn.Linear(h, h))
        self.inbox = nn.Linear(c.MESSAGE, h, bias=False)
        self.previous = nn.Embedding(c.MAX_PROD + 2, h)
        self.identity = nn.Embedding(2, h)
        nn.init.normal_(self.previous.weight, std=0.1)
        nn.init.normal_(self.identity.weight, std=0.1)
        self.first = nn.GRUCell(h, h)
        self.second = nn.GRUCell(h, h)
        self.q = nn.ModuleList([nn.Linear(h, c.MAX_PROD + 1), nn.Linear(h, len(c.CAPACITY))])
        self.sender = nn.ModuleList([nn.Linear(h, c.MESSAGE) for _ in range(2)])
        self.register_buffer("roles", torch.arange(2))
        self.register_buffer("amounts", torch.arange(c.MAX_PROD + 1))

    def forward(self, obs, limit, prev, state=None):
        # state holds both recurrent layers and messages already routed to recipients.
        x = self.task(obs) + self.previous(prev) + self.identity(self.roles)
        if state is None:
            h1 = h2 = None
        else:
            h1, h2, incoming = state
            x = x + self.inbox(incoming)
        h1 = self.first(x.flatten(0, 1), h1)
        h2 = self.second(h1, h2)
        v = h2.reshape(-1, 2, c.HIDDEN)
        prod = self.q[0](v[:, 0]).masked_fill(self.amounts > limit[:, None], -torch.inf)
        select = self.q[1](v[:, 1])
        logits = torch.stack([head(v[:, i]) for i, head in enumerate(self.sender)], 1)
        if self.training:
            logits = logits + c.NOISE * torch.randn_like(logits)
        incoming = torch.sigmoid(logits).flip(1) * self.channel
        return (prod, select), (h1, h2, incoming)
