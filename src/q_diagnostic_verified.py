"""Observe the official evaluator without replacing its policy or RNG streams."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from evaluate_v23_fixed import load_checkpoint
from run_v11 import evaluate


def run(checkpoint, eval_seeds, episodes, market='II', output=None):
    if episodes < 1 or not eval_seeds or len(set(eval_seeds)) != len(eval_seeds):
        raise ValueError('Positive episodes and unique evaluation seeds required')
    torch.set_num_threads(1)
    saved, trainer = load_checkpoint(checkpoint)
    rows, runs, pending = [], [], {}
    original = trainer.act

    def observe(module, inputs, result):
        if int(inputs[3].item()) == 1:
            pending['q'] = result[0][1].detach().cpu().numpy().reshape(-1).copy()

    def act(obs, msg, prev, typ, eps, hidden=None, *args, **kwargs):
        result = original(obs, msg, prev, typ, eps, hidden, *args, **kwargs)
        if typ == 1:
            q = pending.pop('q')
            candidates = np.flatnonzero(q >= q.max()-float(trainer.cfg.q_tie_threshold))
            position = len(rows) % (episodes * trainer.cfg.days)
            rows.append(dict(eval_seed=pending['seed'], episode=position // trainer.cfg.days,
                             day=position % trainer.cfg.days, q_values=q.tolist(),
                             chosen=int(result[0]), greedy=int(q.argmax()),
                             candidate_count=len(candidates), candidates=candidates.tolist(),
                             chosen_q_regret=float(q.max()-q[result[0]]),
                             q_gap=float(np.sort(q)[-1]-np.sort(q)[-2])))
        return result

    handle = trainer.net.register_forward_hook(observe)
    trainer.act = act
    try:
        for seed in eval_seeds:
            pending['seed'] = seed
            metrics = evaluate(trainer, seed, market, episodes)
            observed = [x['chosen'] for x in rows if x['eval_seed'] == seed]
            expected = np.asarray(metrics['actions'])[:, :, 1].reshape(-1).tolist()
            if observed != expected:
                raise AssertionError('Diagnostics diverged from evaluated actions')
            runs.append(dict(eval_seed=seed, metrics=metrics))
    finally:
        handle.remove()
        trainer.act = original
    q = np.asarray([x['q_values'] for x in rows])
    chosen = np.asarray([x['chosen'] for x in rows])
    result = dict(checkpoint=str(checkpoint), market=market, eval_seeds=eval_seeds,
                  episodes=episodes, q_tie_threshold=trainer.cfg.q_tie_threshold,
                  q_mean=q.mean(0).tolist(), q_std=q.std(0).tolist(),
                  chosen_counts=np.bincount(chosen, minlength=3).tolist(),
                  argmax_counts=np.bincount(q.argmax(1), minlength=3).tolist(),
                  all_three_candidates_fraction=float(np.mean([x['candidate_count']==3 for x in rows])),
                  nongreedy_fraction=float(np.mean(q[np.arange(len(q)), chosen] < q.max(1))),
                  mean_q_gap=float(np.mean([x['q_gap'] for x in rows])),
                  action_trace_verified=True, runs=runs, rows=rows)
    dest = Path(output) if output else Path(checkpoint).parent / 'q_diagnostic_verified.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print({k:v for k,v in result.items() if k not in ('rows','runs')}, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--eval-seed', nargs='+', type=int, default=[101,103,107])
    parser.add_argument('--episodes', type=int, default=30)
    parser.add_argument('--market', choices=['train','I','II'], default='II')
    parser.add_argument('--output')
    args = vars(parser.parse_args())
    args['eval_seeds'] = args.pop('eval_seed')
    run(**args)
