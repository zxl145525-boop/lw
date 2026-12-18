"""Record Lambda Q rankings on fixed evaluation streams."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from run_v23 import settings, r, DATA_SEED


def load(path):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    cfg = settings()
    for key, value in saved['config'].items():
        if hasattr(cfg, key):
            if key == 'per_distributor_costs' and isinstance(value, list):
                value = tuple(value)
            setattr(cfg, key, value)
    data = r.CustomerData(cfg, None, saved.get('data_seed', DATA_SEED))
    env = r.PaperEnv(cfg, data, saved['seed'] + 101, 'II')
    net = r.AgentNetworks(cfg, saved['communication'])
    net.load_state_dict(saved['model'])
    net.eval()
    return saved, cfg, env, net


def legacy_argmax_run(checkpoint, eval_seeds, episodes):
    saved, cfg, _, net = load(checkpoint)
    rows = []
    for eval_seed in eval_seeds:
        _, _, env, _ = load(checkpoint)
        env.rng = np.random.default_rng(eval_seed + 101)
        for episode in range(episodes):
            obs = torch.from_numpy(np.stack(r.agent_observations(env, env.reset()))).float().view(1, 2, -1)
            prev = torch.tensor([cfg.initial_actions()])
            received_g = torch.zeros(1, 1, cfg.message_dim)
            received_l = torch.zeros(1, 1, cfg.message_dim)
            hidden = None
            for day in range(cfg.days):
                with torch.no_grad():
                    (qg, _), hidden_g, sent_g = net(
                        obs[:, 0:1], received_g, prev[:, 0], torch.tensor([0]),
                        hidden[0] if hidden is not None else None)
                    (_, ql2), hidden_l, sent_l2 = net(
                        obs[:, 1:2], received_l, prev[:, 1], torch.tensor([1]),
                        hidden[1] if hidden is not None else None)
                q = ql2[0].numpy().tolist()
                chosen_g = int(qg.argmax())
                chosen_l = int(ql2.argmax())
                rows.append(dict(eval_seed=eval_seed, episode=episode, day=day,
                                 q_values=q, chosen=chosen_l,
                                 q_gap=float(max(q)-sorted(q)[-2])))
                nxt, _, done, _ = env.step(chosen_g, chosen_l)
                next_obs = torch.from_numpy(np.stack(r.agent_observations(env, nxt))).float().view(1, 2, -1)
                to_g, to_l = r.route_messages(sent_g.squeeze(0).squeeze(0).numpy(),
                                              sent_l2.squeeze(0).squeeze(0).numpy(),
                                              cfg, saved['communication'])
                received_g = torch.from_numpy(np.asarray(to_g)).float().view(1, 1, -1)
                received_l = torch.from_numpy(np.asarray(to_l)).float().view(1, 1, -1)
                obs = next_obs
                prev = torch.tensor([[chosen_g, chosen_l]])
                hidden = (hidden_g, hidden_l)
    q = np.asarray([row['q_values'] for row in rows])
    chosen = np.asarray([row['chosen'] for row in rows])
    result = dict(checkpoint=str(checkpoint), eval_seeds=eval_seeds, episodes=episodes,
                  q_mean=q.mean(0).tolist(), q_std=q.std(0).tolist(),
                  chosen_counts=np.bincount(chosen, minlength=3).tolist(),
                  argmax_counts=np.bincount(q.argmax(1), minlength=3).tolist(),
                  mean_q_gap=float(np.mean([row['q_gap'] for row in rows])), rows=rows)
    dest = Path(checkpoint).parent / 'q_diagnostic_v23.json'
    dest.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print({k:v for k,v in result.items() if k != 'rows'})


from q_diagnostic_verified import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--eval-seed', nargs='+', type=int, default=[101, 103, 107])
    parser.add_argument('--episodes', type=int, default=30)
    args = parser.parse_args()
    run(args.checkpoint, args.eval_seed, args.episodes)
