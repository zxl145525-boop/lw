"""Batched epsilon-greedy rollout and full-episode recurrent Q learning."""
from collections import deque
from copy import deepcopy

import numpy as np
import torch

import config as c
from env import Market, welfare
from model import CRNN


def initial_action(n):
    return torch.full((n, 2), c.MAX_PROD + 1, dtype=torch.long)


@torch.no_grad()
def rollout(net, scene, n, market_rng, policy_rng=None, epsilon=0., days=None,
            recipient=None, shuffle_rng=None, direct=False, conditional=False):
    """direct freezes the clean state history, otherwise propagate any intervention."""
    days = c.DAYS if days is None else days
    market = Market(scene, n, market_rng, days)
    prev, state = initial_action(n), None
    trajectory, daily = [], []
    changes = np.zeros(n)
    for t in range(days):
        obs, limit = map(torch.from_numpy, market.observe())
        if t and recipient is not None:
            incoming = state[2].clone()
            # Extra diagnostic: permute only where the sender saw the news.
            idx = (np.flatnonzero(market.quotes[t-1, :, recipient] == .5)
                   if conditional else np.arange(n))
            incoming[idx, recipient] = state[2][shuffle_rng.permutation(idx), recipient]
            altered = (*state[:2], incoming)
            if direct:
                perturbed, _ = net(obs, limit, prev, altered)
            else:
                state = altered
        values, state = net(obs, limit, prev, state)
        action = torch.stack([q.argmax(1) for q in values], 1)
        if t and recipient is not None and direct:
            changes += (perturbed[recipient].argmax(1) != action[:, recipient]).numpy()
        if epsilon:
            explore = policy_rng.random((n, 2)) < epsilon
            random_act = np.column_stack([policy_rng.integers(limit.numpy() + 1),
                                          policy_rng.integers(len(c.CAPACITY), size=n)])
            action = torch.from_numpy(np.where(explore, random_act, action.numpy())).long()
        reward, info = market.step(action.numpy())
        trajectory.append((obs, limit, action, torch.as_tensor(reward, dtype=torch.float32)))
        daily.append(info)
        prev = action
    totals = {k: np.sum([day[k] for day in daily], axis=0) for k in daily[0]}
    totals["inventory"] = totals["inventory"].astype(float) / days
    totals["fill"] = totals["sold"] / totals["orders"]
    totals["price"] = totals["price"] / days
    batch = tuple(torch.stack(x) for x in zip(*trajectory))
    days2 = batch[2][:, :, 1].sum(0).numpy()
    counts = np.stack([days-days2, days2], axis=1)
    totals.update(days1=days-days2, days2=days2, **{
        key: welfare(counts, weights) for key, weights in c.WEIGHTS.items()})
    if direct:
        totals["changed"] = changes / (days-1)
    return batch, totals


class Learner:
    def __init__(self, comm):
        self.net = CRNN(comm)
        self.target = deepcopy(self.net).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=c.LR)
        self.buffer = deque(maxlen=c.REPLAY_BATCHES)

    def update(self, batch, rng, step):
        self.buffer.append(batch)
        # Replay complete sequences. Never store detached messages or hidden states.
        indices = torch.from_numpy(rng.integers(len(self.buffer) * c.BATCH, size=c.BATCH))
        obs, limit, act, reward = (torch.cat(field, dim=1).index_select(1, indices)
                                   for field in zip(*self.buffer))
        online_state = target_state = None
        prev = initial_action(c.BATCH)
        predictions, maxima = [], []
        for t in range(c.DAYS):
            q, online_state = self.net(obs[t], limit[t], prev, online_state)
            tq, target_state = self.target(obs[t], limit[t], prev, target_state)
            prev = act[t]
            predictions.append(torch.stack([v.gather(1, prev[:, i:i+1]).squeeze(1)
                                            for i, v in enumerate(q)], 1))
            maxima.append(torch.stack([v.amax(1) for v in tq], 1))
        target = reward / c.REWARD_SCALE
        target[:-1] += c.GAMMA * torch.stack(maxima[1:])
        loss = (torch.stack(predictions) - target).square().mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norms = [head.weight.grad.norm().item() for head in self.net.sender]
        total = torch.nn.utils.clip_grad_norm_(self.net.parameters(), c.CLIP, error_if_nonfinite=True)
        self.optimizer.step()
        if step % c.TARGET_INTERVAL == 0:
            self.target.load_state_dict(self.net.state_dict())
        return dict(loss=loss.item(), grad_prod=norms[0], grad_select=norms[1],
                    grad_total=total.item(), scaled_reward_rms=(reward/c.REWARD_SCALE).square().mean().sqrt().item())
