"""Synthetic V22 controlled repair: reconstruct recurrent replay from episode start.

No fairness reward, forced coverage, checkpoint selection or environment changes.
Stored observations/actions are replayed; online and target use their own weights.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sys
import numpy as np
import torch
from run_v19 import settings, r, DATA_SEED, forward, init_state, targets
from run_v11 import evaluate


def update_ema(destination, source, decay):
    for key, value in source.items():
        if isinstance(value, dict):
            update_ema(destination[key], value, decay)
        else:
            destination[key].mul_(decay).add_(value.detach(), alpha=1.0-decay)


def forward_with_messages(net, state, obs, prev):
    """Joint recurrent pass that exposes both emitted messages for the aux loss."""
    batch = len(obs)

    def side(role):
        x = state[:, role]
        hidden = (x[None, :, :128].contiguous(), x[None, :, 128:192].contiguous())
        ids = torch.full((batch,), role, dtype=torch.long)
        q, (h1, h2), sent = net._pick(role)(
            obs[:, role, None, :], x[:, None, 192:], prev[:, role], ids, hidden
        )
        return q[role], torch.cat((h1[0], h2[0]), dim=1), sent

    qg, hg, sent_g = side(0)
    ql, hl, sent_l = side(1)
    next_state = torch.stack((
        torch.cat((hg, sent_l), dim=1),
        torch.cat((hl, sent_g), dim=1),
    ), dim=1)
    return (qg, ql), next_state, sent_g, sent_l


def context(net, observations, previous, valid, cfg, window=7):
    state = init_state(cfg)[None].repeat(len(observations), 1, 1)
    # Right-aligned prefixes: final window-1 positions retain communication BPTT.
    split = max(0, valid.shape[1] - (window - 1))
    with torch.no_grad():
        for i in range(split):
            _, state = forward(net, state, observations[:, i], previous[:, i])
            state = state.masked_fill(~valid[:, i, None, None], 0.)
    for i in range(split, valid.shape[1]):
        _, state = forward(net, state, observations[:, i], previous[:, i])
        state = state.masked_fill(~valid[:, i, None, None], 0.)
    return state


def prefix(history, cfg):
    n = cfg.days - 1
    obs = torch.zeros(n, 2, 3)
    prev = torch.full((n, 2), -1, dtype=torch.long)
    valid = torch.zeros(n, dtype=torch.bool)
    if history:
        obs[-len(history):] = torch.stack([x[0] for x in history])
        prev[-len(history):] = torch.stack([x[1] for x in history])
        valid[-len(history):] = True
    return obs, prev, valid


def update(t, rows, window, entropy_bonus=0.0):
    old_obs, old_prev, valid, obs, prev, chosen, reward, terminal, nxt, counterfactual = map(torch.stack, zip(*rows))
    h = context(t.net, old_obs, old_prev, valid, t.cfg, window)
    qs, _, sent_g, sent_l = forward_with_messages(t.net, h, obs, prev)
    with torch.no_grad():
        h = context(t.target, old_obs, old_prev, valid, t.cfg, window)
        _, h = forward(t.target, h, obs, prev)
        future, _ = forward(t.target, h, nxt, chosen)
        if bool(getattr(t.cfg, 'double_q', False)):
            online_future, _ = forward(t.net, h, nxt, chosen)
            future = tuple(target.gather(1, online.argmax(1, keepdim=True))
                           for target, online in zip(future, online_future))
        y = targets(reward * t.cfg.reward_scale, terminal, future, t.cfg.gamma)
    actual = torch.stack([q.gather(1, chosen[:, i:i+1]).flatten() for i, q in enumerate(qs)], 1)
    if str(getattr(t.cfg, 'td_loss', 'mse')) == 'smooth_l1':
        td_loss = torch.nn.functional.smooth_l1_loss(actual, y, beta=1.0)
    else:
        td_loss = (actual - y).square().mean()
    counterfactual_weight = float(getattr(t.cfg, 'counterfactual_loss_weight', 0.0))
    if counterfactual_weight > 0.0:
        cf_target = counterfactual * float(t.cfg.reward_scale)
        cf_loss_fn = (torch.nn.functional.smooth_l1_loss
                      if str(getattr(t.cfg, 'td_loss', 'mse')) == 'smooth_l1'
                      else torch.nn.functional.mse_loss)
        # Match action ordering while preserving the TD estimate's common
        # value. Centering removes the production/revenue level that is shared
        # by all three distributor branches and leaves the distributor signal.
        cf_advantage = cf_target - cf_target.mean(dim=1, keepdim=True)
        q_advantage = qs[1] - qs[1].mean(dim=1, keepdim=True)
        cf_loss = cf_loss_fn(q_advantage, cf_advantage)
        td_loss = td_loss + counterfactual_weight * cf_loss
    message_weight = float(getattr(t.cfg, 'message_aux_weight', 0.0))
    if message_weight > 0.0 and t.communication and hasattr(t, 'message_decoder_g'):
        target_for_lambda = obs[:, 1, :]
        target_for_gamma = obs[:, 0, :]
        message_loss = (
            torch.nn.functional.mse_loss(t.message_decoder_g(sent_g), target_for_lambda)
            + torch.nn.functional.mse_loss(t.message_decoder_l(sent_l), target_for_gamma)
        )
        td_loss = td_loss + message_weight * message_loss
    # Training-only stabilizer for the Lambda action head. It discourages a
    # small accidental Q gap from becoming a permanent single-action policy.
    # The environment reward and reported metrics are unchanged.
    if entropy_bonus > 0.0:
        probabilities = torch.softmax(qs[1], dim=1)
        entropy = -(probabilities * torch.log(torch.clamp(probabilities, min=1e-12))).sum(dim=1).mean()
        loss = td_loss - entropy_bonus * entropy
    else:
        loss = td_loss
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite TD loss')
    t.opt.zero_grad(set_to_none=True)
    loss.backward()
    networks = [t.net.net] if t.net.shared else [t.net.net_g, t.net.net_l]
    for net in networks:
        torch.nn.utils.clip_grad_norm_(net.parameters(), t.cfg.gradient_clip, error_if_nonfinite=True)
    grad = t.net.msg_head.weight.grad
    norm = 0. if grad is None else float(grad.norm())
    t.opt.step()
    if hasattr(t, 'ema_state'):
        decay = float(getattr(t.cfg, 'ema_decay', 0.995))
        with torch.no_grad():
            update_ema(t.ema_state, t.net.state_dict(), decay)
    return float(td_loss.detach()), norm


def balanced_sample(memory, sampler, count):
    """Sample all available distributor strata evenly.

    When all three strata exist, every batch contains all three.  Falling back
    to two strata is allowed only during the initial warm-up, when a third
    action has not yet been observed; this is reported by the diagnostics.
    """
    if count <= 0 or not memory:
        return []
    groups = {0: [], 1: [], 2: []}
    for row in memory:
        groups[int(row[5][1])].append(row)
    available = [groups[i] for i in range(3) if groups[i]]
    if len(available) < 3:
        return sampler.sample(memory, min(count, len(memory)))
    sampled = []
    # Start one sample from each stratum, then cycle through the strata.  This
    # avoids the previous behaviour where the presence of only two actions
    # silently became the long-run sampling distribution.
    order = [0, 1, 2]
    for index in range(count):
        group = groups[order[index % 3]]
        sampled.append(group[sampler.randrange(len(group))])
    sampler.shuffle(sampled)
    return sampled


def episode(t, eps, memory, sampler, window=7, refresh=False, balanced=False,
            entropy_bonus=0.0, episode_index=0):
    obs = torch.from_numpy(np.stack(r.agent_observations(t.env, t.env.reset())))
    prev = torch.tensor(t.cfg.initial_actions())
    state = init_state(t.cfg)[None]
    history, stats = [], []
    total, counts = 0., [0, 0, 0]
    for day in range(t.cfg.days):
        packed = prefix(history, t.cfg)
        with torch.no_grad():
            if refresh:
                state = context(t.net, *(x[None] for x in packed), t.cfg, window)
            qs, h, _, _ = forward_with_messages(t.net, state, obs[None], prev[None])
        choices = []
        if episode_index < int(getattr(t.cfg, 'action_warmup', 0)):
            role_eps = (1.0, 1.0)
        elif episode_index % 2 == 0:
            role_eps = (eps, 0.35 * eps)
        else:
            role_eps = (0.35 * eps, eps)
        for role, q in enumerate(qs):
            choices.append(r.select_q_action(
                q.detach().cpu().numpy(), t.rng, role_eps[role],
                float(t.cfg.q_tie_threshold) if role == 1 else 0.0,
                float(getattr(t.cfg, 'exploration_temperature', 0.0))))
        chosen = torch.tensor(choices)
        # Evaluate all distributor actions on cloned states using the same
        # state, demand stream and lower-layer randomness. Only the selected
        # action advances the live environment.
        counterfactual = []
        for distributor in range(3):
            branch = deepcopy(t.env)
            _, _, _, branch_info = branch.step(int(choices[0]), distributor)
            counterfactual.append(float(branch_info['global_reward']))
        x, _, done, info = t.env.step(*choices)
        nxt = torch.from_numpy(np.stack(r.agent_observations(t.env, x)))
        reward = float(info['global_reward'])
        row = (*packed, obs, prev, chosen, torch.tensor(reward), torch.tensor(done),
               nxt, torch.tensor(counterfactual, dtype=torch.float32))
        sample_count = min(t.cfg.batch_size-1, len(memory))
        use_balanced = balanced or bool(getattr(t.cfg, 'balanced_distributor_replay', False))
        replay = balanced_sample(memory, sampler, sample_count) if use_balanced else sampler.sample(memory, sample_count)
        batch = [row] + replay
        stats.append(update(t, batch, window, entropy_bonus))
        memory.append(row)
        if len(memory) > t.cfg.replay_size:
            memory.pop(0)
        history.append((obs, prev))
        state, obs, prev = h, nxt, chosen
        total += reward
        counts[choices[1]] += 1
    loss, grad = np.mean(stats, axis=0)
    return dict(reward=total, counts=counts, epsilon=eps, loss=float(loss), message_grad=float(grad))


def welfare_audit(metrics):
    actions = np.asarray(metrics['actions'])[:, :, 1]
    counts = np.array([np.bincount(x, minlength=3) for x in actions])
    weights = np.asarray(r.SCENARIO_WEIGHTS)
    # Exact zero for zero selection; no pseudocounts. rho_hat is an assumption.
    raw = ((counts[:, None, :] / (actions.shape[1]/3)) ** weights[None]).prod(2)
    old = np.minimum(raw, 1.).mean(0)
    np.testing.assert_allclose(old, metrics['welfare'], atol=1e-8)
    metrics['welfare_audit'] = dict(
        rho_hat=actions.shape[1]/3, rho_hat_source='assumed equal days, not author verified',
        aggregation='compute per episode, then average',
        unbounded=raw.mean(0).tolist(), legacy_clipped=old.tolist(),
        episode_counts=counts.tolist(), zero_selection=(counts == 0).tolist(),
        all_one_distributor_episodes=int((counts.max(1) == actions.shape[1]).sum()))
    return metrics


def run(seed, model, episodes=100, evaluations=30, window=7, refresh=False,
        balanced_replay=False, action_warmup=0, entropy_bonus=0.0,
        q_tie_threshold=0.0, output='outputs/v23', calibration_config=None):
    torch.set_num_threads(1)
    r.seed_all(seed)
    cfg = settings()
    cfg.smooth_demand_input = True
    cfg.reward_scale, cfg.scale_reward_only = .01, True
    cfg.action_warmup = int(action_warmup)
    cfg.q_tie_threshold = float(q_tie_threshold)
    if calibration_config:
        overrides = json.loads(Path(calibration_config).read_text(encoding='utf-8'))
        allowed = {'lr', 'epsilon', 'epsilon_decay', 'reward_scale', 'batch_size',
                   'target_update', 'gradient_clip', 'td_loss', 'double_q',
                   'counterfactual_loss_weight',
                   'message_aux_weight',
                   'balanced_distributor_replay',
                   'ga_pop_size', 'ga_generations',
                   'ga_mutation_rate', 'ga_elite_size', 'aco_alpha', 'aco_beta',
                   'ts_tabu_size', 'private_obs_noise', 'synthetic_customer_cv',
                   'synthetic_zero_demand_rate', 'synthetic_travel_minutes',
                   'environment_mode', 'service_noise', 'distributor_kappa',
                   'market_ii_smooth', 'market_ii_amplitude', 'market_ii_noise',
                   'private_obs_mode', 'message_direction', 'dial_sequence_len',
                   'dial_burn_in', 'dial_replay_enabled', 'independent_idqn',
                   'shared_network', 'ema_decay', 'q_tie_threshold',
                   'entropy_bonus'}
        if set(overrides) - allowed:
            raise ValueError(f'Unapproved calibration keys: {set(overrides)-allowed}')
        for key, value in overrides.items():
            setattr(cfg, key, tuple(value) if key == 'private_obs_noise' else value)
        cfg.run_mode = 'calibrated'
        # This legacy flag controls literal environment equations/capability,
        # not whether hyperparameters were calibrated. Keep the mechanism fixed.
        cfg.strict_paper = True
    variant = 'refresh' if refresh else 'replay'
    out = Path(output)/variant/str(seed)/model
    if (out/'policy.pt').exists():
        raise FileExistsError(f'Refusing to overwrite completed run: {out}')
    out.mkdir(parents=True, exist_ok=True)
    t = r.Trainer(r.PaperEnv(cfg, r.CustomerData(cfg, None, DATA_SEED), seed+50000), cfg, model == 'dial', seed)
    t.message_decoder_g = torch.nn.Sequential(
        torch.nn.Linear(cfg.message_dim, 32), torch.nn.ReLU(), torch.nn.Linear(32, 3)
    )
    t.message_decoder_l = torch.nn.Sequential(
        torch.nn.Linear(cfg.message_dim, 32), torch.nn.ReLU(), torch.nn.Linear(32, 3)
    )
    t.opt.add_param_group({'params': list(t.message_decoder_g.parameters()) +
                           list(t.message_decoder_l.parameters())})
    t.ema_state = deepcopy(t.net.state_dict())
    sampler = random.Random(seed+20000)
    memory, log = [], []
    for ep in range(episodes):
        epsilon = 1.0 if ep < action_warmup else cfg.epsilon*cfg.epsilon_decay**(ep-action_warmup)
        log.append(episode(t, epsilon, memory, sampler,
                           window, refresh, balanced_replay,
                           float(getattr(cfg, 'entropy_bonus', entropy_bonus)), ep))
        if (ep+1) % cfg.target_update == 0:
            t.target.load_state_dict(t.net.state_dict())
        (out/'training.json').write_text(json.dumps(log, allow_nan=False))
        if (ep+1) % 10 == 0:
            print(seed, model, ep+1, round(log[-1]['reward'], 2), flush=True)
    steps = int(t.opt.state[t.net._pick(0).q_gamma.weight]['step'])
    assert steps == cfg.days*episodes
    meta = dict(seed=seed, data_seed=DATA_SEED, communication=t.communication, config=vars(cfg),
                method='V23 synthetic recurrent replay repair; final checkpoint', epoch=episodes,
                window=window, updates=steps, refresh_online=refresh,
                balanced_replay=balanced_replay,
                action_warmup=action_warmup,
                entropy_bonus=entropy_bonus,
                q_tie_threshold=q_tie_threshold,
                calibration_config=calibration_config,
                provenance='synthetic calibrated V7 data; not author data or verified strict reproduction',
                versions=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__),
                source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                               [Path(__file__), Path('src/run_v19.py'), Path('src/reproduce_deng2025.py'), Path('outputs/v7/calibration.json')]})
    final_state = deepcopy(t.net.state_dict())
    decoder_state = dict(
        gamma=t.message_decoder_g.state_dict(),
        lambda_=t.message_decoder_l.state_dict(),
    )
    torch.save(dict(**meta, model=final_state, message_decoders=decoder_state), out/'policy_final.pt')
    t.net.load_state_dict(t.ema_state)
    torch.save(dict(**meta, model=t.net.state_dict(), message_decoders=decoder_state,
                    checkpoint_kind='ema'), out/'policy.pt')
    markets = {k:welfare_audit(evaluate(t, seed, k, evaluations)) for k in ('train', 'I', 'II')}
    (out/'evaluation.json').write_text(json.dumps(dict(**meta, markets=markets), allow_nan=False))
    if t.communication:
        muted = {k:welfare_audit(evaluate(t, seed, k, evaluations, 'zero')) for k in ('I', 'II')}
        (out/'muted.json').write_text(json.dumps(muted, allow_nan=False))
    print('DONE', seed, model, {k:(round(v['mean_global_reward'], 2), v['selection_counts']) for k,v in markets.items()}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, nargs='+', default=[7,13])
    p.add_argument('--model', nargs='+', choices=['dial','idqn'], default=['dial','idqn'])
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--evaluations', type=int, default=30)
    p.add_argument('--window', type=int, choices=[2,7], default=7)
    p.add_argument('--refresh', action='store_true')
    p.add_argument('--balanced-replay', action='store_true')
    p.add_argument('--action-warmup', type=int, default=0)
    p.add_argument('--entropy-bonus', type=float, default=0.0)
    p.add_argument('--q-tie-threshold', type=float, default=0.0)
    p.add_argument('--output', default='outputs/v23')
    p.add_argument('--calibration-config')
    args = vars(p.parse_args())
    seeds, models = args.pop('seed'), args.pop('model')
    if args['episodes'] < 1 or args['evaluations'] < 1:
        p.error('episodes and evaluations must be positive')
    for seed in seeds:
        for model in models:
            run(seed, model, **args)
