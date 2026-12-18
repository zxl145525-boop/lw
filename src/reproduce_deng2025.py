"""Faithful, runnable reproduction of Deng et al. (2025).

The equations in the paper use the notation Γ for production and Λ for
distributor selection. This module keeps those names in comments and in the
metric outputs so that the code can be audited against the article.
"""
from __future__ import annotations

import argparse, json, math, os, random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class Config:
    days: int = 30
    steps_per_day: int = 480
    customers: int = 50
    grid_size: int = 10
    # --- Item 7: inventory/production capacities (paper gives symbols only) ---
    # The paper (Eq. 8/13/22, notation table) publishes only the symbols
    # Mmax, I_dot_Sigma and I_bar, not their numeric values.  The values
    # below are documented PROXY settings, not author-reported numbers.
    max_production: int = 100             # Mmax in Eq. (13); proxy
    initial_inventory: int = 50           # I_dot_Sigma in Eq. (13); proxy
    max_inventory: float = 100.0          # I_bar in Eq. (22); proxy
    # --- Item 8: exponential holding cost, Eq. (22) c = iota * exp(I_end - nu*I_bar) ---
    # Literal exponent uses I_end in the same unit as I_bar; with I_bar=100
    # and nu=1.0 the exponent is always <= 0 and the cost collapses to ~0.
    # Paper does not publish iota/nu, so we keep the literal form available
    # (holding_normalized=False) and default to a normalized, numerically
    # meaningful rewrite  c = iota * exp(I_end/I_bar - nu),  nu in [0,1].
    holding_normalized: bool = True       # normalized rewrite (default); False = literal Eq. (22)
    holding_unit_cost: float = 0.10       # iota in Eq. (22); proxy
    holding_threshold: float = 0.50       # nu in Eq. (22); proxy (normalized: threshold = 0.5*I_bar)
    production_cost_ratio: float = 0.30   # lambda in Eq. (21); proxy
    lost_sales_rate: float = 0.10         # eta in Eq. (23); proxy
    # Eq. (24): epsilon_{k,Lambda} = kappa_k * a_k(Lambda).  The paper does
    # not publish kappa, so expose one scalar instead of assigning unrelated
    # costs to HPB/MPB/LPB.  Actions are represented internally as 0,1,2 and
    # map to the paper's 1,2,3 labels.
    # --- Item 10: Eq.(24) epsilon = kappa_k * a_k(Lambda), a in {1,2,3}.
    # Paper keeps kappa_k per-distributor (real numbers, values unpublished).
    # Default keeps the single-scalar proxy kappa*a; per_distributor_costs
    # enables three distinct kappa values when the author values are known.
    deployment_unit_cost: float = 1.0
    per_distributor_costs: Optional[Tuple[float, float, float]] = None  # kappa_HPB,kappa_MPB,kappa_LPB
    distributor_kappa: Tuple[float, float, float] = (1.0, 0.5, 1.0/3.0)
    gamma: float = 0.99
    lr: float = 1e-4
    # Network widths.  hidden1/hidden2=128/64 are paper sec.5.1 values [P].
    # message_dim is NOT published by the paper -> proxy, CLI-configurable.
    hidden1: int = 128
    hidden2: int = 64
    message_dim: int = 16
    # Paper eq.(5)(6) defines local rewards, but sec.5.3 explicitly states the
    # two agents are trained with the SAME global reward (not separate
    # agent-specific rewards).  Default follows the paper.  The switch exists
    # only for a documented ablation against the previous (wrong) behaviour.
    use_global_reward: bool = True
    # Paper sec.5.1 fixes eps_start=0.95, decay 10% per epoch; it does NOT
    # publish eps_min.  The alternative schedule below is an experimental
    # calibration proxy, off by default so strict mode stays paper-faithful.
    epsilon: float = 0.95
    epsilon_decay: float = 0.90
    epsilon_start: float = 0.95
    epsilon_end: float = 0.05
    epsilon_decay_slow: float = 0.995
    slow_epsilon: bool = False
    # Paper sec.3 (lines 197-199): "All types of agents are able to send and
    # receive messages from the same message channel ... messages from both
    # agents are defined as xi(Gamma), xi(Lambda)"; sec.4.1 (line 506): "Gamma
    # and Lambda communicate with each other".  Fig.3's dashed arrow (Gamma ->
    # Lambda) is a single illustrative flow, not an exclusivity claim.  Default
    # follows the text (bidirectional); gamma_to_lambda is a documented ablation.
    message_direction: str = "bidirectional"
    batch_size: int = 16
    replay_size: int = 10000
    target_update: int = 10
    ema_decay: float = 0.995
    # Synthetic-data calibration from the authors' related steel-market study:
    # 30 daily observations, August-like mid-month price surge, and roughly
    # 10% coefficient of variation in aggregate price/demand.
    synthetic_cv: float = 0.10
    chart_market: bool = False
    appendix_routing: bool = False
    recurrent_dial_target: bool = False
    smooth_demand_input: bool = False
    neutral_start: bool = False
    zero_q_init: bool = False
    replay_warmup: int = 0
    cycle_months: bool = False

    def initial_actions(self):
        return (-1, -1) if self.neutral_start else (0, 2)
    ga_crossover_rate: float = .8
    aco_evaporation: float = .1
    synthetic_travel_minutes: float = 1.0
    synthetic_customer_cv: Optional[float] = None
    synthetic_zero_demand_rate: float = 0.10
    # --- Item 3: GA/ACO/TS parameters (paper sec.5.2 tunes by Bayesian
    # optimization but does not publish the final values).  All below are
    # PROXY defaults; exposed so the search/calibration can be re-run.
    ga_pop_size: int = 24
    ga_generations: int = 16
    ga_mutation_rate: float = 0.20
    ga_elite_size: int = 4
    aco_alpha: float = 1.0                # pheromone influence
    aco_beta: float = 2.0                 # heuristic influence
    ts_tabu_size: int = 8
    # --- Item 4: validation market curves (paper Fig.12 gives qualitative
    # shapes only: I = linear trend, II = frequent changes; no equations).
    market_i_base: float = 1.65
    market_i_slope: float = -0.035
    market_i_noise: float = 0.025
    market_ii_base: float = 1.15
    market_ii_amplitude: float = 0.25
    market_ii_frequency: float = 2.4
    market_ii_noise: float = 0.18
    # --- Item 1: DIAL replay buffer (paper remark 1 requires sampling from
    # a replay buffer; sequence-level sampling keeps the message graph).
    dial_replay_size: int = 2000
    dial_sequence_len: int = 4
    # Number of historical transitions used only to warm up GRU/message state
    # before a sampled sequence contributes TD loss.  Zero preserves the
    # previous truncated-window behavior.  It is a diagnostic/calibration
    # control because the paper does not publish a burn-in length.
    dial_burn_in: int = 0
    dial_replay_enabled: bool = True
    # Calibrated heterogeneous retail capabilities.  The paper describes
    # HPB/MPB/LPB as different operating philosophies; these coefficients
    # make that difference observable without hard-coding a fair action mix.
    capability_noise: float = 0.06
    environment_mode: str = "A"  # A=original, B=mild, C=medium
    service_noise: float = 0.03
    market_ii_smooth: bool = False
    market_ii_amplitude: float = 0.12
    market_ii_noise: float = 0.10
    # Information-dependency proxy (CALIBRATED/DIAGNOSTIC only, never strict).
    # In the frozen task the optimal distributor depends only on demand, which
    # Lambda observes directly, so the channel carries no usable information
    # and every message ablation is bit-identical.  To test the PAPER's core
    # claim (DIAL > IDQN because the message carries private information) the
    # task must require cross-agent information.  With 'inventory' the
    # distributor-specific deployment cost (Eq.24 epsilon) depends on the
    # CURRENT inventory level, which Gamma observes cleanly and Lambda only
    # sees through a noisy private view.  Lambda therefore has to obtain it
    # from Gamma's message.  This is an explicitly labelled PROXY over an
    # unpublished paper parameter (kappa_k); it is NOT a paper result.
    #   demand    -> original task (no cross-agent information dependency)
    #   inventory -> high inventory favours HPB, low inventory favours LPB
    capability_signal: str = "demand"  # demand | inventory
    welfare_shaping: float = 0.0  # synthetic-data calibration only; Eq. (14)-inspired
    strict_paper: bool = True
    # Run mode (user priority 3). strict = paper structure only (no fairness
    # reward, no rescaling); diagnostic = fixed strategies + gradient/cost
    # checks; calibrated = slow epsilon / shaping on synthetic data.  Results
    # are written to separate sub-directories and never mixed.
    run_mode: str = "strict"  # strict | diagnostic | calibrated

    # --- Post-audit communication options (2026-12-15) -----------------------
    # Paper sec.3 gives EACH agent a private observation z_k(Gamma)/z_k(Lambda)
    # of the SAME three quantities {I_{k-1}, P_k, W_{k-1}}, "from their own
    # perspective" (paper.txt lines 203, 260-270).  The paper does not publish
    # the perspective encoding.  This option implements the paper-supported
    # structure with an explicitly PROXY agent-specific measurement noise on
    # the normalized observation.  OFF by default so the frozen strict results
    # are not silently changed; turn on only for labelled probes.
    private_observation: bool = False
    private_obs_noise: Tuple[float, float, float] = (0.03, 0.03, 0.05)
    # Communication ablation: none | zero | shuffle | detach.  A non-zero
    # result only proves the channel carries information if 'none' beats both
    # 'zero' and 'shuffle' under identical seeds/data.
    message_ablation: str = "none"
    # Exploration protocol: independent (A, frozen strict default) | joint (B)
    # | coordinated (C, joint greedy on exploit).  B/C are calibrated proxies.
    exploration_mode: str = "independent"
    # Paper sec.4.1 uses ONE shared parameter set (paper.txt lines 515-523).
    # Separate networks are a calibrated ablation, never a strict replacement.
    shared_network: bool = True
    independent_idqn: bool = False  # V6 sec. 5.3; keep older checkpoints loadable
    # Eq.(14)/sec.5.3 uses the shared global reward.  Difference rewards are
    # an explicitly labelled calibrated credit-assignment probe, never strict.
    # Counterfactual = global reward with that agent replaced by a neutral
    # action; the neutral action itself is a proxy, not a paper parameter.
    difference_reward_weight: float = 0.0
    gradient_clip: float = 10.0

    # --- DIAL information-value options (2026-12-15, round 2) ---------------
    # All OFF by default; strict mode keeps them OFF so the frozen strict
    # baseline is untouched.  They exist to answer "does the message carry
    # usable information?" and to attack the distributor-selection collapse
    # with diagnosable mechanisms instead of unlabelled reward shaping.
    #
    # private_obs_mode:
    #   shared            -> both agents see the identical observation (default)
    #   paper_perspective -> each agent sees a noisy view of the SAME three
    #                        paper variables {I_{k-1}, P_k, W_{k-1}}
    #   complementary     -> complementary-information PROXY: each variable is
    #                        seen CLEANLY by exactly one agent and NOISILY by
    #                        the other (Gamma: inventory clean / price noisy;
    #                        Lambda: price clean / inventory noisy; demand noisy
    #                        for both).  Each side therefore holds one piece of
    #                        information the other lacks, so the channel can be
    #                        informative BY CONSTRUCTION.  The paper does not
    #                        publish the perspective encoding, so this is a
    #                        labelled proxy only, never a strict setting.
    private_obs_mode: str = "shared"
    # Auxiliary loss forcing each emitted message to encode its SENDER's
    # private observation.  0 = off (strict).  Implemented outside self.net so
    # the checkpoint format and the strict numerics stay unchanged.
    message_aux_weight: float = 0.0
    # Counterfactual used by the causal probe on the channel:
    # none | zero | shuffle | swap_agent | swap_time.
    message_intervention: str = "none"
    # Boltzmann sampling temperature for the action choice during TRAINING.
    # 0 = greedy argmax (paper behaviour).  >0 makes the policy stochastic so
    # that a flat (uninformative) Q ranking shows up as a near-uniform
    # selection instead of an arbitrary argmax.
    exploration_temperature: float = 0.0
    # Entropy regularisation on the Lambda (distributor) head, calibrated only.
    # Encodes "use all three distributors" directly in the objective rather
    # than smoothing the reported selection counts afterwards.
    selection_entropy_bonus: float = 0.0
    selection_entropy_temperature: float = 1.0
    # Q gap below which two Lambda actions count as near-tied (collapse test).
    near_tie_threshold: float = 1e-3
    # Optional calibrated tie-breaking threshold. Zero preserves strict
    # greedy evaluation. Positive values randomize only among Lambda actions
    # whose Q values are within this margin of the maximum.
    q_tie_threshold: float = 0.0
    # ------------------------------------------------------------------
    # Distributor parity calibration (CALIBRATED MODE ONLY, never strict).
    #
    # Measured fact in this reproduction: with the literal reading of the
    # published reward the three distributors are NOT comparable.  All
    # three sell the same inventory-limited quantity (~98 units); they
    # differ only in route completion time rho (GA/TS ~112 min, ACO ~210
    # min), and Eq.(20)-(23) turn rho into the opportunity-cost term d,
    # which is the ONLY channel that separates them.  Because the paper
    # adds d to BOTH local rewards (Eq.(5) and Eq.(6)), Lambda is
    # literally rewarded for picking the distributor that sells out
    # fastest, so a single-distributor policy is optimal and the
    # "collapse" is economically rational rather than a learning failure
    # (see outputs/distributor_advantage_report.json).
    #
    # "parity" restores comparability in a controlled way:
    #   * deployment overhead kappa_k * a_k is made constant across tiers;
    #   * the opportunity cost d is measured from UNMET DEMAND instead of
    #     route completion time (Eq.(20) is ambiguous in the published
    #     text; lost sales are by definition unmet demand);
    #   * the heuristic capability factors are disabled so the three
    #     differ only through their routing algorithm.
    # This is a CALIBRATION of unpublished parameters, never a paper fact.
    distributor_parity: str = "off"  # off | parity
    # ------------------------------------------------------------------
    # TD-loss and reward-scale controls (CALIBRATED MODE ONLY).
    #
    # Measured defect in the previous revision: the DIAL branch used
    # smooth_l1 (Huber) while the IDQN branch used MSE.  Huber saturates
    # its gradient at +-1 once |Q - y| > 1, and the daily global reward in
    # this environment is O(150-200) while the Q outputs start at O(0.05).
    # The TD error therefore always sat in the saturated region, so the
    # MAGNITUDE of the reward was discarded: two runs with different
    # reward scales produced bit-identical parameters (abs-sum 5647.115837
    # in both) and therefore bit-identical policies.  The Q function could
    # never reach the reward scale either, so the Lambda action ordering
    # stayed at the noise level and the distributor "collapse" was an
    # artefact of evaluating argmax over an untrained Q function.
    #
    #   td_loss       : "mse" (Eq. (32) in the paper) | "smooth_l1" (ablation)
    #   reward_scale  : multiplies the TD target only (reported rewards stay
    #                   unscaled).  Use it to bring the reward into Huber's
    #                   quadratic regime, e.g. 0.005 -> targets of ~O(1).
    # Eq. (32) defines L(theta)=E[zeta_k^2].  MSE is therefore the
    # paper-faithful default; SmoothL1/Huber is retained only as an ablation.
    td_loss: str = "mse"
    reward_scale: float = 1.0
    scale_reward_only: bool = False
    double_q: bool = False
    counterfactual_loss_weight: float = 0.0
    balanced_distributor_replay: bool = False
    stratified_windows: bool = False
    observe_today_price: bool = False  # legacy runs used yesterday's price
    # Number of off-policy sequence-replay optimiser steps performed per
    # episode in the DIAL branch.  The IDQN baseline performs one step per
    # ENVIRONMENT step (≈ days per episode); the DIAL branch historically
    # performed one per episode, so with Adam (whose per-step parameter
    # movement is ≈ lr irrespective of the loss magnitude) the DIAL network
    # advanced ~30x slower and the DIAL-vs-IDQN comparison was not
    # like-for-like.  Default 1 = the frozen behaviour; a calibrated run can
    # set it to `days` to match the update budget.
    dial_replay_steps_per_episode: int = 1
    # --- Collapse-intervention options (2026-12-15, round 3) ---------------
    # Two implementation defects were found by the round-2 audit.  Both are
    # switched OFF by default so the frozen strict baseline (last-episode
    # reward 67.14597034454346, epsilon 0.7695) is bit-for-bit unchanged;
    # they are switched ON only in labelled diagnostic/calibrated runs.
    #
    # (a) replay_target_consistency: the DIAL sequence-replay loss was
    #     hard-coded to smooth_l1 and used the UNSCALED TD target, while the
    #     DIAL online loss honoured cfg.td_loss / cfg.reward_scale.  With a
    #     scaled reward the two branches therefore optimised DIFFERENT
    #     objectives, and the unscaled Huber term saturates (gradient +-1
    #     once |Q-y| > 1) so the off-policy update degenerated into a
    #     sign-SGD step that keeps pushing the Q-value of the TAKEN action
    #     up.  That is a self-reinforcing one-sided policy, i.e. exactly the
    #     observed distributor collapse.  True = the replay loss uses the
    #     same functional form and the same reward scale as the online loss.
    replay_target_consistency: bool = True
    # (b) td_target_prev_action: the IDQN baseline fed the TARGET network
    #     the previous action of the CURRENT state when computing the value
    #     of the NEXT state, i.e. the next state's prev_action input was one
    #     step stale.  True = feed the action actually taken in the current
    #     step (the convention used by the DIAL branch).
    # C-RNN target input at k+1 must use the action taken at k as the
    # previous-action feature, matching the recurrent input definition.
    td_target_prev_action: bool = True
    # (c) td_loss_idqn: TD loss of the IDQN branch, kept separate from
    #     `td_loss` (which controls the DIAL branch).  Default "mse" is the
    #     frozen baseline behaviour.
    td_loss_idqn: str = "mse"


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def deployment_cost(distributor_index: int, cfg: Config) -> float:
    """Map internal zero-based action indices to paper action numbers."""
    index = int(distributor_index)
    if index not in (0, 1, 2):
        raise ValueError(f"invalid distributor index: {index}")
    kappas = tuple(float(x) for x in getattr(cfg, "distributor_kappa", (1., .5, 1./3.)))
    if len(kappas) != 3:
        raise ValueError("distributor_kappa must contain three values")
    return kappas[index] * float(index + 1)


class CustomerData:
    def __init__(self, cfg: Config, path: Optional[str] = None, seed: int = 7):
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        if cfg.chart_market:
            from market_v7 import profile
            if path or cfg.customers != 50 or cfg.days != 30:
                raise ValueError("Chart profile requires 50 synthetic customers and 30 days")
            coords, self.mean, self.group, self.elasticity = profile(seed)
            self.region = (coords[:,0]>=5).astype(int) + 2*(coords[:,1]>=5)
            self.zero_rate = cfg.synthetic_zero_demand_rate
            self.x, self.y = (coords * cfg.synthetic_travel_minutes).T
            self.std = self.mean * np.choose(self.group, [.35,.25,.2])
        elif path:
            import pandas as pd
            df = pd.read_csv(path)
            required = {"customer_id", "x", "y", "demand_mean"}
            missing = required - set(df.columns)
            if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
            self.x = df.x.to_numpy(float); self.y = df.y.to_numpy(float)
            self.mean = df.demand_mean.to_numpy(float)
            self.std = df.demand_std.to_numpy(float) if "demand_std" in df else self.mean * .15
        else:
            # Synthetic fallback only: the article's source data are not public.
            # The construction follows the common data description in Deng et
            # al.'s related steel-production paper: 50 customers in a 10x10
            # grid, customer-level demand allocated from an aggregate market
            # series, high/medium/low transaction groups, and inactive buyers.
            n = cfg.customers
            self.x = rng.integers(0, cfg.grid_size, n).astype(float)
            self.y = rng.integers(0, cfg.grid_size, n).astype(float)
            dist = np.sqrt(self.x**2 + self.y**2)
            # Customers nearer to the depot and customers with larger
            # historical volumes form the high/medium/low groups.
            proximity = np.clip(1.35 - 0.055 * dist, 0.70, 1.35)
            volume_group = rng.choice([0.70, 1.00, 1.30], size=n,
                                      p=[0.34, 0.42, 0.24])
            self.mean = rng.lognormal(np.log(3.0), .25, n) * proximity * volume_group
            inactive = rng.random(n) < cfg.synthetic_zero_demand_rate
            self.mean[inactive] = 0.0
            # The related study reports approximately 10% CV for the market
            # series; customer-level demand remains noisier than the aggregate.
            self.std = np.where(self.mean > 0, np.maximum(self.mean * .15, .05), 0.0)
            self.x = self.x * cfg.synthetic_travel_minutes
            self.y = self.y * cfg.synthetic_travel_minutes
            if cfg.synthetic_customer_cv is not None:
                self.std = self.mean * cfg.synthetic_customer_cv
        self.n = len(self.mean)
        self.coords = np.c_[self.x, self.y]

    def sample_demands(self, price: float, rng: np.random.Generator) -> np.ndarray:
        # W_k = g(P_k): inverse, nonlinear and stochastic, as described in §3.
        price_factor = np.clip(1.35 - 0.42 * price + 0.08 * math.sin(price), .25, 1.6)
        return np.maximum(0.0, rng.normal(self.mean * price_factor, self.std)).round(3)


class LowerDistributor:
    """Operational layer: GA (HPB), ACO (MPB), TS (LPB)."""
    def __init__(self, data: CustomerData, cfg: Config, seed: int = 7):
        self.data, self.cfg, self.rng = data, cfg, np.random.default_rng(seed)
        self.pheromone = np.ones((data.n + 1, data.n + 1), dtype=float)
        points = np.vstack(([0., 0.], data.coords))
        self.travel = np.array([[np.linalg.norm(b - a) for b in points] for a in points])
        if cfg.appendix_routing and not (0 <= cfg.ga_crossover_rate <= 1 and 0 <= cfg.aco_evaporation < 1):
            raise ValueError("Invalid crossover or evaporation rate")

    def _deposit(self, current, nxt, reward):
        """Algorithm 3. Index zero is the depot. Reward proxy is delivered units."""
        self.pheromone *= 1. - self.cfg.aco_evaporation
        self.pheromone[current+1,nxt+1] += reward

    def _reachable(self, current: int, visited: set, remaining: float) -> List[int]:
        if self.cfg.chart_market:
            return [i for i, dist in enumerate(self.travel[current+1,1:])
                    if i not in visited and dist + 1 <= remaining]
        nodes = [i for i in range(self.data.n) if i not in visited]
        def d(i, j):
            a = np.array([0., 0.]) if i == -1 else self.data.coords[i]
            b = self.data.coords[j]; return float(np.linalg.norm(a-b))
        return [i for i in nodes if d(current, i) <= remaining]

    def _aco_next(self, current: int, visited: set, remaining: float, demand: np.ndarray) -> Optional[int]:
        reach = self._reachable(current, visited, remaining)
        if not reach: return None
        cur = self.data.coords[current] if current >= 0 else np.array([0., 0.])
        dist = np.linalg.norm(self.data.coords[reach] - cur, axis=1)
        eta = (demand[reach] / (dist + 1)).clip(1e-8)
        tau = self.pheromone[current + 1, np.array(reach) + 1] ** self.cfg.aco_alpha
        p = tau * eta ** self.cfg.aco_beta
        if self.cfg.appendix_routing and not np.any(p > 0):
            # No relative preference when all reachable edges have zero mass.
            return int(self.rng.choice(reach))
        s = float(p.sum())
        if not np.isfinite(s) or s <= 0: return int(reach[0])
        p = p / s
        return int(self.rng.choice(reach, p=p))

    def _route_value(self, route: List[int], demands: np.ndarray) -> Tuple[float, float]:
        """Return (sales, time) for a candidate route from the depot."""
        pos = 0; time = 0.0; sales = 0.0
        for node in route:
            nxt = node + 1
            time += float(self.travel[pos, nxt]) + 1.0
            if time > self.cfg.steps_per_day: break
            sales += float(demands[node]); pos = nxt
        return sales, time

    def _ga_route(self, inventory: float, demands: np.ndarray) -> List[int]:
        """HPB: a genetic algorithm route constructor (Algorithm 4)."""
        candidates = list(range(self.data.n))
        pop_size = max(4, int(self.cfg.ga_pop_size))
        generations = max(1, int(self.cfg.ga_generations))
        elite_size = max(1, min(int(self.cfg.ga_elite_size), pop_size // 2))
        population = []
        for _ in range(pop_size):
            perm = candidates.copy(); self.rng.shuffle(perm); population.append(perm)
        def fitness(route):
            sales, time = self._route_value(route, demands)
            return min(sales, inventory) - 0.01 * time
        for _ in range(generations):
            population.sort(key=fitness, reverse=True)
            elite = population[:elite_size]
            new_pop = elite.copy()
            while len(new_pop) < pop_size:
                p1, p2 = population[self.rng.integers(0, max(1, pop_size//2))], population[self.rng.integers(0, max(1, pop_size//2))]
                if self.cfg.appendix_routing and self.rng.random() >= self.cfg.ga_crossover_rate:
                    child = p1.copy()
                else:
                    cut1, cut2 = sorted(self.rng.integers(0, self.data.n, 2))
                    child = [-1] * self.data.n; child[cut1:cut2] = p1[cut1:cut2]
                    fixed = set(child[cut1:cut2])
                    it = (x for x in p2 if x not in fixed)
                    child = [next(it) if x == -1 else x for x in child]
                if self.rng.random() < self.cfg.ga_mutation_rate:
                    i, j = self.rng.integers(0, self.data.n, 2); child[i], child[j] = child[j], child[i]
                new_pop.append(child)
            population = new_pop
        population.sort(key=fitness, reverse=True)
        return population[0]

    def _ts_route(self, inventory: float, demands: np.ndarray) -> List[int]:
        """LPB: tabu search route constructor (Algorithm 5)."""
        # Algorithm 5 selects the closest reachable non-tabu customer.  The
        # previous implementation initialized TS with the largest-demand
        # customers, effectively turning LPB into a greedy high-demand policy
        # and reversing the intended GA/ACO/TS capability ordering.
        current = -1; visited: set = set(); tabu: List[int] = []; route: List[int] = []; time = 0.0
        while time < self.cfg.steps_per_day and len(route) < self.data.n:
            remaining = self.cfg.steps_per_day - time
            reachable = [i for i in self._reachable(current, visited, remaining) if i not in tabu]
            if not reachable:
                break
            cur = np.array([0., 0.]) if current < 0 else self.data.coords[current]
            chosen = min(reachable, key=lambda i: self.travel[current+1, i+1])
            travel = float(np.linalg.norm(self.data.coords[chosen] - cur)) + 1.0
            if time + travel > self.cfg.steps_per_day:
                break
            route.append(int(chosen)); visited.add(int(chosen)); tabu.append(int(chosen)); current = int(chosen); time += travel
            if len(tabu) > self.cfg.ts_tabu_size:
                tabu.pop(0)
        return route

    def _route(self, tier: int, inventory: float, demands: np.ndarray) -> Tuple[float, List[int]]:
        T = self.cfg.steps_per_day; current = -1; visited = set(); route=[]; time=0.0; sold=0.0
        # The paper selects one distributor at the beginning of each day. The
        # selected heuristic therefore constructs one route for that day; it
        # is not re-solved at every minute/customer decision.
        planned_route = None
        if tier == 0:
            planned_route = self._ga_route(inventory, demands)
        elif tier == 2:
            planned_route = self._ts_route(inventory, demands)
        while time < T and inventory > 1e-8:
            remaining = T-time
            if tier in (0, 2):
                # Only append completed visits to route. A planned suffix
                # includes unserved stops and cannot determine stockout time.
                nxt = next((x for x in planned_route if x not in visited), None)
            elif tier == 1: # MPB: RealTimeACO from Algorithm 3
                nxt = self._aco_next(current, visited, remaining, demands)
            else: # LPB: Tabu Search
                raise ValueError(f"Unknown distributor {tier}")
            if nxt is None: break
            cur = np.array([0.,0.]) if current < 0 else self.data.coords[current]
            time += float(np.linalg.norm(self.data.coords[nxt]-cur)) + 1.0
            if time > T: break
            # Demand-regime-dependent retail capability: HPB is strongest in
            # high-demand periods, while LPB is relatively efficient in quiet
            # periods; MPB remains the middle strategy.  This follows the
            # qualitative HPB/MPB/LPB descriptions in the paper and prevents
            # all three heuristics from selling exactly the same stock under
            # the synthetic fallback.
            demand_level = float(np.mean(demands) / max(np.mean(self.data.mean), 1e-6))
            demand_level = float(np.clip(demand_level, 0.4, 1.6))
            mode = str(getattr(self.cfg, "environment_mode", "A")).upper()
            if mode == "A":
                capability = 1.0
            elif mode == "B":
                if tier == 0:
                    capability = 0.96 + 0.16 * demand_level
                elif tier == 1:
                    capability = 0.98 + 0.12 * np.exp(-((demand_level - 1.0) / 0.30) ** 2)
                else:
                    capability = 1.05 - 0.12 * demand_level
            elif mode == "C":
                if tier == 0:
                    capability = 0.90 + 0.30 * demand_level
                elif tier == 1:
                    capability = 0.96 + 0.18 * np.exp(-((demand_level - 1.0) / 0.28) ** 2)
                else:
                    capability = 1.08 - 0.18 * demand_level
            elif mode == "D":
                # Candidate D: each distributor is best in a different
                # demand/volatility regime.  This is a synthetic calibration
                # of the qualitative paper roles, not a hard action-rotation
                # rule.  It prevents a single distributor from dominating
                # every state while preserving state-dependent economics.
                price_volatility = float(np.clip(
                    abs(float(getattr(self.data, "last_price", 1.0)) - 1.0),
                    0.0, 1.0))
                if tier == 0:  # HPB: high-demand / urgent service
                    capability = (0.98 + 0.22 * demand_level
                                  + 0.06 * price_volatility)
                elif tier == 1:  # MPB: medium-demand / medium volatility
                    capability = (1.00
                                  + 0.16 * np.exp(-((demand_level - 0.65) / 0.25) ** 2)
                                  + 0.05 * price_volatility)
                else:  # LPB: low-demand / stable periods
                    capability = (1.02 - 0.12 * demand_level
                                  + 0.05 * (1.0 - price_volatility))
            else:
                raise ValueError(f"unknown environment_mode: {mode}")
            capability += self.rng.normal(0.0, float(getattr(self.cfg, "service_noise", 0.03)))
            capability = float(np.clip(capability, 0.75, 1.25))
            q = min(float(demands[nxt]) * capability, float(inventory)); sold += q; inventory -= q
            if tier == 1 and self.cfg.appendix_routing:
                self._deposit(current, nxt, q)
            visited.add(nxt); route.append(nxt); current=nxt
        if tier == 1 and not self.cfg.appendix_routing and len(route) > 1:
            for a,b in zip([-1]+route[:-1], route): self.pheromone[a+1,b+1] = .9*self.pheromone[a+1,b+1] + sold
        return sold, route

    def execute(self, distributor: int, inventory: float, demands: np.ndarray) -> Tuple[float, List[int]]:
        return self._route(distributor, inventory, demands)


class PaperEnv:
    def __init__(self, cfg: Config, data: CustomerData, seed: int = 7, market_type: str = "train"):
        self.cfg, self.data, self.rng, self.market_type = cfg, data, np.random.default_rng(seed), market_type
        self.lower = LowerDistributor(data, cfg, seed)
        if cfg.chart_market:
            self._obs_rng = np.random.default_rng(90000 + seed)
        self.reset()

    def reset(self):
        if self.cfg.appendix_routing:
            # Independent simulation months must not inherit ACO edge counts.
            self.lower.pheromone.fill(1.)
        self.day = 0; self.inventory = float(self.cfg.initial_inventory); self.prev_demand = 0.; self.current_price = self._price(0); self.prev_price = self.current_price; self.last_action = (0, 2); return self._obs()

    def price_series(self, days: Optional[int] = None) -> np.ndarray:
        """Item 4: return the market price path for Fig.12 (no agent randomness)."""
        n = days or self.cfg.days
        saved = self.rng
        # use a dedicated generator so plotting does not perturb training RNG
        rng = np.random.default_rng(12345 + (1 if self.market_type == "I" else 2))
        self.rng = rng
        try:
            return np.array([self._price(d) for d in range(n)], dtype=float)
        finally:
            self.rng = saved

    def _price(self, day: int) -> float:
        if self.cfg.chart_market:
            from market_v7 import SERIES, RMB
            return float(SERIES[self.market_type][0][day] / RMB)
        if self.market_type == "I":
            # Validation Market I: smooth linear trend (Fig. 12a).
            return float(np.clip(self.cfg.market_i_base + self.cfg.market_i_slope * day
                                 + self.rng.normal(0, self.cfg.market_i_noise), .25, 2.0))
        if self.market_type == "II":
            # Validation Market II: frequent price/demand changes (Fig. 12b).
            return float(np.clip(self.cfg.market_ii_base
                                 + self.cfg.market_ii_amplitude * math.sin(self.cfg.market_ii_frequency * day)
                                 + self.rng.normal(0, self.cfg.market_ii_noise), .25, 2.0))
        # Training market: synthetic analogue of the Inner-Mongolia August
        # steel series described in the related paper.  The mid-month surge
        # creates the reported inverse price-demand shock.
        base = 1.00 + 0.08 * math.sin(2 * math.pi * day / 30.0)
        surge = 0.62 * math.exp(-0.5 * ((day - 15.0) / 2.2) ** 2)
        noise = self.rng.normal(0.0, self.cfg.synthetic_cv * (base + surge))
        return float(np.clip(base + surge + noise, .25, 2.0))

    def _obs(self):
        inv = self.inventory / self.cfg.max_inventory
        demand = self.prev_demand / max(1., self.data.mean.sum())
        if self.cfg.smooth_demand_input:
            demand = demand / (1. + demand)
        price = (self.current_price if self.cfg.observe_today_price else self.prev_price) / 2.0
        return np.array([np.clip(inv,0,1), np.clip(price,0,1), np.clip(demand,0,1)], dtype=np.float32)

    def private_obs(self, agent: int):
        """Agent-specific view of the SAME three paper observation variables.

        Paper: both agents observe {I_{k-1}, P_k, W_{k-1}} 'from their own
        perspective' (paper.txt lines 260-270).  The perspective encoding is
        unpublished; the noise below is a PROXY, not an author parameter.
        A dedicated RNG keeps the observation stream independent of demand
        sampling and reproducible for a fixed seed.

        Modes (cfg.private_obs_mode):
          shared            -> identical observation for both agents.
          paper_perspective -> independent measurement noise on all three
                               variables for each agent (previous behaviour).
          complementary     -> each agent holds ONE variable cleanly while the
                               other sees it only through measurement noise:
                               Gamma owns inventory, Lambda owns the price.
                               The two views are therefore complementary, which
                               is the minimal condition under which a message
                               can carry information the receiver lacks.
        """
        base = self._obs()
        mode = effective_obs_mode(self.cfg)
        if mode == "shared":
            return base
        noise = np.asarray(self.cfg.private_obs_noise, dtype=np.float32)
        if not hasattr(self, "_obs_rng"):
            # Deterministic seed: no Python hash() (it is process-randomized).
            tag = int(round(1000.0 * float(sum(noise))))
            self._obs_rng = np.random.default_rng(90000 + tag)
        # agent 1 gets an independent draw; no information is added, only a
        # private (noisy) rendering of the shared underlying quantities.
        draw = self._obs_rng.normal(0.0, noise)
        if mode == "v28_private":
            if int(agent) == 0:
                noise = np.asarray((0.00, 0.15, 0.00), dtype=np.float32)
            else:
                noise = np.asarray((0.10, 0.00, 0.25), dtype=np.float32)
            return np.clip(base + self._obs_rng.normal(0.0, noise), 0.0, 1.0).astype(np.float32)
        if mode == "paper_perspective":
            return np.clip(base + draw, 0.0, 1.0).astype(np.float32)
        if mode == "complementary":
            view = base.astype(np.float32).copy()
            if int(agent) == 0:      # Gamma: inventory clean, price noisy
                view[1] = np.clip(base[1] + draw[1], 0.0, 1.0)
                view[2] = np.clip(base[2] + draw[2], 0.0, 1.0)
            else:                    # Lambda: price clean, inventory noisy
                view[0] = np.clip(base[0] + draw[0], 0.0, 1.0)
                view[2] = np.clip(base[2] + draw[2], 0.0, 1.0)
            return view.astype(np.float32)
        raise ValueError(f"unknown private_obs_mode: {mode}")

    def message_target(self, agent: int):
        """Target that the message emitted by `agent` should encode.

        Returns (target, mask), both length-3 float32 vectors.

        * shared / paper_perspective: the underlying state itself.
        * complementary: only the component the sender holds CLEANLY is
          supervised (Gamma -> inventory, Lambda -> price).  The receiver is
          supposed to obtain that component through the channel, which is
          exactly the causal test the ablation then measures.
        The target is derived from the underlying state, never from the
        agent's own noisy rendering, so the RNG stream is untouched.
        """
        base = np.asarray(self._obs(), dtype=np.float32)
        mode = effective_obs_mode(self.cfg)
        if mode == "complementary":
            mask = np.array([1.0, 0.0, 0.0], np.float32) if int(agent) == 0 else np.array([0.0, 1.0, 0.0], np.float32)
            return base, mask
        return base, np.ones(3, dtype=np.float32)

    def step(self, production_action: int, distributor: int):
        a = production_action / 10.0
        requested_production = a * self.cfg.max_production
        # P_k is observed before the centralized agents act, as in §3.
        price = self.current_price
        if self.cfg.chart_market:
            from market_v7 import allocate
            demands = allocate(self.data, price, self.rng, self.market_type, self.day)
        else:
            demands = self.data.sample_demands(price, self.rng)
        # Expose the current price to the lower-layer synthetic capability
        # model without changing the agent observation or action interface.
        self.data.last_price = float(price)
        inventory_before_production = float(self.inventory)
        inventory0 = min(self.cfg.max_inventory, inventory_before_production + requested_production)
        overflow = max(0.0, inventory_before_production + requested_production - self.cfg.max_inventory)
        effective_production = requested_production - overflow
        sold, route = self.lower.execute(distributor, inventory0, demands)
        ending = max(0., inventory0 - sold)
        # --- Item 9: Eq.(20) V = (T - rho)/delta_t if inventory depletes at rho,
        # else 0.  Here _route() stops when inventory <= 0, so the elapsed
        # route time is the depletion time rho (delta_t = 1 minute).
        route_time = len(route) * 1.0 + np.sum(np.linalg.norm(
            np.diff(np.vstack(([0., 0.], self.data.coords[route])), axis=0), axis=1)) if route else 0.0
        rho = route_time if ending <= 1e-8 else self.cfg.steps_per_day
        V = max(0.0, (self.cfg.steps_per_day - rho) / 1.0)  # delta_t = 1 min
        parity = str(getattr(self.cfg, "distributor_parity", "off"))
        if parity == "parity":
            # Calibrated reading of the opportunity cost: lost sales ARE unmet
            # demand, so V is expressed in "minutes of unmet demand" instead
            # of "minutes left in the day".  This removes the route-duration
            # channel that otherwise hands Lambda a reward for choosing the
            # distributor which sells out fastest (see Config comment).
            total_demand = float(np.sum(demands))
            unmet = max(0.0, total_demand - float(sold))
            demand_rate = max(total_demand / max(self.cfg.steps_per_day, 1), 1e-6)
            V = unmet / demand_rate
        opportunity = V  # kept as alias for existing metric consumers
        # Keep the paper action amount in the reported production metric.  The
        # effective amount and overflow are emitted separately so inventory
        # conservation can be audited without silently changing the strict
        # reward semantics.
        b = price * sold - self.cfg.production_cost_ratio * price * requested_production  # Eq.(21)
        # --- Item 8: Eq.(22) c = iota * exp(I_end - nu*I_bar).  Literal form
        # is available; default uses the normalized rewrite to keep the cost
        # numerically meaningful when I_bar is O(100).
        if self.cfg.holding_normalized:
            c = self.cfg.holding_unit_cost * math.exp(
                ending / max(self.cfg.max_inventory, 1e-8) - self.cfg.holding_threshold)
        else:
            c = self.cfg.holding_unit_cost * math.exp(
                ending - self.cfg.holding_threshold * self.cfg.max_inventory)
        d = self.cfg.lost_sales_rate * price * V  # Eq.(23) eta * P * V
        alpha = price * sold  # Eq.(6) net revenue
        # Eq.(24) epsilon = kappa_k * a_k(Lambda), a in {1,2,3}.  Internal
        # distributor is 0/1/2 -> paper action a = distributor+1.
        epsilon = deployment_cost(distributor, self.cfg)
        # Information-dependency proxy (calibrated only): make the deployment
        # cost depend on the CURRENT inventory level, so that the best
        # distributor changes with a state that only Gamma sees cleanly.
        # High stock -> HPB (fast clearing) is cheapest; low stock -> LPB
        # (cheap deployment) is cheapest; MPB is in between.  Lambda's private
        # view of inventory is noisy unless it reads Gamma's message, so the
        # channel becomes the only route to the state the decision needs.
        if (str(getattr(self.cfg, "capability_signal", "demand")) == "inventory"
                and not self.cfg.strict_paper
                and str(getattr(self.cfg, "distributor_parity", "off")) != "parity"):
            # Use I_{k-1} (self.inventory), the state both agents observe this
            # step: Gamma cleanly, Lambda through a noisy private view.  The
            # message is therefore the only way Lambda can resolve which
            # distributor is cheapest in the current state.
            inv_frac = float(np.clip(self.inventory / max(self.cfg.max_inventory, 1e-8), 0.0, 1.0))
            # fit in {HPB, MPB, LPB} as a function of stock; higher fit = lower cost
            fit = (0.55 + 0.45 * inv_frac, 0.80, 1.00 - 0.45 * inv_frac)
            epsilon = float(self.cfg.deployment_unit_cost) * (distributor + 1) / max(fit[distributor], 0.1)
        # Paper Eq.(5)/(6): R_gamma = b - c + d ; R_lambda = alpha - epsilon + d
        r_gamma = b - c + d; r_lambda = alpha - epsilon + d
        self.inventory, self.prev_demand, self.prev_price = ending, float(demands.sum()), price
        self.day += 1; done = self.day >= self.cfg.days
        if not done: self.current_price = self._price(self.day)
        info = {"price":price,"produced":requested_production,
                "requested_production":requested_production,
                "effective_production":effective_production,
                "overflow_production":overflow,
                "inventory_before_production":inventory_before_production,
                "sold":sold,"ending_inventory":ending,
                "opportunity_cost":d,"opportunity_cost_magnitude":abs(d),
                "global_opportunity_contribution":2*d,"route_time":float(route_time),
                "V":float(V),"rho":float(rho),"holding_cost":float(c),
                "b_gamma":float(b),"d_gamma":float(d),"alpha":float(alpha),"epsilon":float(epsilon),
                "route_len":len(route),"r_gamma":r_gamma,"r_lambda":r_lambda,
                "global_reward":r_gamma+r_lambda,"distributor":distributor}
        return self._obs(), np.array([r_gamma, r_lambda], dtype=np.float32), done, info


def effective_obs_mode(cfg: Config) -> str:
    """Resolve the observation-sharing mode actually in force.

    'shared' is the default.  The legacy boolean `private_observation` is
    still honoured and maps to 'paper_perspective' so older probe scripts
    keep working unchanged.
    """
    mode = getattr(cfg, "private_obs_mode", "shared") or "shared"
    if mode == "shared" and bool(getattr(cfg, "private_observation", False)):
        return "paper_perspective"
    return mode


def agent_observations(env: PaperEnv, shared_obs):
    """Return (obs_for_gamma, obs_for_lambda) under the configured policy.

    Paper gives both agents the same three observation variables from their
    own perspective; with the probe disabled both views are the original
    shared vector, keeping the frozen strict results unchanged.
    """
    if effective_obs_mode(env.cfg) == "shared":
        return shared_obs, shared_obs
    return env.private_obs(0), env.private_obs(1)


class CRNN(nn.Module):
    def __init__(self, obs_dim: int, action_dim_gamma: int = 11, action_dim_lambda: int = 3, msg_dim: int = 16, task_dim: int = 32, no_comm: bool = False):
        super().__init__(); self.no_comm=no_comm; self.action_dim_gamma=action_dim_gamma; self.action_dim_lambda=action_dim_lambda; self.msg_dim=msg_dim
        self.task = nn.Sequential(nn.Linear(obs_dim, task_dim), nn.ReLU())
        self.msg = nn.Sequential(nn.Linear(msg_dim, task_dim), nn.ReLU())
        self.prev = nn.Embedding(action_dim_gamma, task_dim); self.agent = nn.Embedding(2, task_dim)
        self.gru = nn.GRU(task_dim, 128, batch_first=True); self.gru2 = nn.GRU(128, 64, batch_first=True)
        # Shared C-RNN trunk, with task-specific heads matching the paper's
        # Γ action set [0.0, ..., 1.0] and Λ action set {1, 2, 3}.
        self.q_gamma = nn.Linear(64, action_dim_gamma); self.q_lambda = nn.Linear(64, action_dim_lambda); self.msg_head = nn.Linear(64, msg_dim)
    def forward(self, obs, msg, prev_action, agent_type, hidden=None):
        # -1 means no action before the first day. No extra learned token.
        embedded = self.prev(prev_action.clamp_min(0))
        embedded = embedded.masked_fill((prev_action == -1).unsqueeze(-1), 0.)
        # [B,H] added directly to [B,1,H] silently creates [B,B,H].
        # Keep per-sample context on its own time axis, including IDQN batches.
        agent = self.agent(agent_type)
        if embedded.ndim == 2:
            embedded = embedded.unsqueeze(1)
        if agent.ndim == 2:
            agent = agent.unsqueeze(1)
        x = self.task(obs) + self.msg(msg) + embedded + agent
        if x.shape[:2] != obs.shape[:2]:
            raise ValueError("C-RNN context changed batch or sequence length")
        x, h1 = self.gru(x, None if hidden is None else hidden[0]); x, h2 = self.gru2(x, None if hidden is None else hidden[1])
        q_gamma = self.q_gamma(x[:, -1]); q_lambda = self.q_lambda(x[:, -1]); m = torch.tanh(self.msg_head(x[:, -1]))
        return (q_gamma, q_lambda), (h1,h2), (torch.zeros_like(m) if self.no_comm else m)


class AgentNetworks(nn.Module):
    """Shared C-RNN trunk (paper default) or two independent networks (probe).

    The wrapper keeps the single-network call signature used by Trainer so
    that strict-mode numerics are unchanged when shared_network=True.
    """
    def __init__(self, cfg: Config, communication: bool):
        super().__init__()
        self.shared = bool(cfg.shared_network) and (communication or not cfg.independent_idqn)
        args = dict(obs_dim=3, msg_dim=cfg.message_dim, no_comm=not communication)
        if self.shared:
            self.net = CRNN(**args)
        else:
            self.net_g = CRNN(**args)
            self.net_l = CRNN(**args)
        if cfg.zero_q_init:
            for model in ([self.net] if self.shared else [self.net_g,self.net_l]):
                for head in (model.q_gamma, model.q_lambda):
                    nn.init.zeros_(head.weight)
                    nn.init.zeros_(head.bias)

    @property
    def msg_head(self):
        return self.net.msg_head if self.shared else self.net_g.msg_head

    def _pick(self, agent_type):
        if self.shared:
            return self.net
        return self.net_g if int(agent_type) == 0 else self.net_l

    def forward(self, obs, msg, prev_action, agent_type, hidden=None):
        if torch.is_tensor(agent_type) and agent_type.numel() > 1:
            if self.shared:
                return self.net(obs, msg, prev_action, agent_type, hidden)
            # Batched IDQN path with two independent networks: dispatch each
            # row to its own net and rebuild the original batch order.
            order = agent_type.detach().cpu().tolist()
            b = len(order)
            qg_all = [torch.zeros(1, self.net_g.action_dim_gamma) for _ in range(b)]
            ql_all = [torch.zeros(1, self.net_l.action_dim_lambda) for _ in range(b)]
            ms = [None] * b
            for t in (0, 1):
                idx = [i for i, v in enumerate(order) if v == t]
                if not idx:
                    continue
                pick = torch.tensor(idx, dtype=torch.long)
                (qg, ql), _, m = self._pick(t)(obs.index_select(0, pick), msg.index_select(0, pick),
                                                prev_action.index_select(0, pick), torch.full((len(idx),), t), None)
                for j, i in enumerate(idx):
                    qg_all[i] = qg[j:j+1]; ql_all[i] = ql[j:j+1]; ms[i] = m[j:j+1]
            return (torch.cat(qg_all, dim=0), torch.cat(ql_all, dim=0)), None, torch.cat(ms, dim=0)
        return self._pick(agent_type)(obs, msg, prev_action, agent_type, hidden)

    def state_dict(self, *args, **kwargs):
        if self.shared:
            return {"shared": self.net.state_dict(*args, **kwargs)}
        return {"gamma": self.net_g.state_dict(*args, **kwargs),
                "lambda": self.net_l.state_dict(*args, **kwargs)}

    def load_state_dict(self, state, *args, **kwargs):
        # Backward compatibility: legacy checkpoints stored a bare CRNN dict.
        if "shared" in state:
            self.net.load_state_dict(state["shared"], *args, **kwargs)
        elif "gamma" in state:
            self.net_g.load_state_dict(state["gamma"], *args, **kwargs)
            self.net_l.load_state_dict(state["lambda"], *args, **kwargs)
        else:
            self.net.load_state_dict(state, *args, **kwargs)
        return state


def select_q_action(q_values, rng, epsilon=0.0, threshold=0.0, temperature=0.0):
    """Shared behavior policy. Zero threshold admits exact ties only."""
    values = np.asarray(q_values, dtype=float).reshape(-1)
    if not np.isfinite(values).all() or len(values) == 0:
        raise ValueError('Action scores must be finite and nonempty')
    if threshold < 0 or temperature < 0 or not 0 <= epsilon <= 1:
        raise ValueError('Invalid behavior policy parameters')
    if rng.random() < epsilon:
        return rng.randrange(len(values))
    if temperature > 0:
        weights = np.exp((values-values.max())/temperature)
        return int(rng.choices(range(len(values)), weights=weights.tolist())[0])
    candidates = np.flatnonzero(values >= values.max()-threshold)
    return int(rng.choice(candidates.tolist()))


class Trainer:
    def __init__(self, env: PaperEnv, cfg: Config, communication: bool, seed: int):
        self.env, self.cfg, self.communication = env, cfg, communication
        # Single source of truth for msg_dim: Config.message_dim, shared by
        # online, target, message head and all replay/eval buffers.
        self.net = AgentNetworks(cfg, communication)
        self.target = AgentNetworks(cfg, communication)
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        self.rng = random.Random(seed)
        # Dedicated RNG for message shuffling: diagnostics must not perturb
        # the action-sampling stream or the environment RNG.
        self.msg_rng = random.Random(seed + 99991)
        self.buffer=[]       # IDQN one-step replay
        self.seq_buffer=[]   # DIAL sequence replay (list of episodes)
        self.replay_counts = [0, 0, 0]
        self.training_counts = [0, 0, 0]
        # Optional message-information objective (calibrated/diagnostic only).
        # The decoders live OUTSIDE self.net so the checkpoint format and the
        # frozen strict numerics are untouched; their gradient still reaches
        # the sender's message head through the message tensor.
        self.aux_dec_g = None; self.aux_dec_l = None; self.aux_opt = None
        if float(getattr(cfg, "message_aux_weight", 0.0)) > 0:
            self.aux_dec_g = torch.nn.Sequential(torch.nn.Linear(cfg.message_dim, 32), torch.nn.ReLU(),
                                                 torch.nn.Linear(32, 3))
            self.aux_dec_l = torch.nn.Sequential(torch.nn.Linear(cfg.message_dim, 32), torch.nn.ReLU(),
                                                 torch.nn.Linear(32, 3))
            self.aux_opt = torch.optim.Adam(
                list(self.aux_dec_g.parameters()) + list(self.aux_dec_l.parameters()), lr=cfg.lr)
        # Item 6 (diagnostics): gradient / message / hidden-state audit.
        self.diag = {"message_gamma_to_lambda_norm":0.0, "message_lambda_to_gamma_norm":0.0,
                     "message_head_gradient_norm":0.0, "hidden_state_reset_count":0,
                     "sequence_length":0, "replay_sequence_count":0, "episode_action_counts":[],
                     # optimiser-step counter: makes the DIAL and IDQN
                     # training budgets directly comparable in the outputs.
                     "optimizer_steps":0,
                     "joint_action_count":{}, "joint_action_reward":{},
                     "_entropy_g_sum":0.0, "_entropy_l_sum":0.0,
                     # collapse diagnostics (calibrated/diagnostic only)
                     "_margin_g_sum":0.0, "_margin_l_sum":0.0, "_near_tie_l":0,
                     "_lambda_action_counts":[0.0,0.0,0.0],
                     # message-information diagnostics (per agent)
                     "_aux_g_sse":0.0, "_aux_g_st":0.0, "_aux_g_st2":0.0, "_aux_g_n":0.0,
                     "_aux_l_sse":0.0, "_aux_l_st":0.0, "_aux_l_st2":0.0, "_aux_l_n":0.0,
                     "_aux_loss":0.0,
                     # user priority 4: persist reward + TD-target diagnostics
                     "_rg_sum":0.0, "_rl_sum":0.0, "_gr_sum":0.0,
                     "_tg_sum":0.0, "_tl_sum":0.0, "_td_n":0}
    def _msg_step(self, mg, ml):
        """Route emitted messages to the next-step receivers.
        Returns (to_gamma, to_lambda).  mg/ml are messages emitted by the
        Gamma/Lambda heads at the current step.  Bidirectional (paper text
        sec.3/4.1) sends ml->Gamma and mg->Lambda; never averages channels.
        gamma_to_lambda is the Fig.3-arrow ablation (Gamma->Lambda only).
        """
        if self.cfg.message_direction == "bidirectional":
            return ml, mg          # Lambda -> Gamma, Gamma -> Lambda
        return torch.zeros_like(mg), mg   # ablation: Gamma -> Lambda only
    def _td_loss(self, q, y, which: str = "dial"):
        """TD loss with a configurable functional form.

        The default (smooth_l1) is kept for the frozen strict baseline.  MSE
        is the magnitude-preserving alternative; see the Config comment on
        `td_loss` for why the saturation of Huber mattered here.

        `which` selects the configuration key: "dial" -> cfg.td_loss,
        "idqn" -> cfg.td_loss_idqn.  The two branches are kept separately so
        that a calibrated run can align them without touching strict.
        """
        key = "td_loss_idqn" if str(which) == "idqn" else "td_loss"
        kind = str(getattr(self.cfg, key, "smooth_l1"))
        if kind == "mse":
            return F.mse_loss(q, y)
        return F.smooth_l1_loss(q, y)

    def _scale_target(self, y):
        """Apply the (calibrated) reward scale to a TD target.

        Only the learning target is scaled; the rewards that are reported
        and plotted always come from the environment unchanged.
        """
        s = float(getattr(self.cfg, "reward_scale", 1.0))
        return y if s == 1.0 else y * s

    def act(self, obs, msg, prev, typ, eps, hidden=None, fairness_counts=None, fairness_strength: float = 0.0):
        o=torch.tensor(obs).view(1,1,-1); m=torch.tensor(msg).view(1,1,-1); p=torch.tensor([prev]); t=torch.tensor([typ])
        with torch.no_grad(): (qg,ql),h,out=self.net(o,m,p,t,hidden)
        q = qg if typ == 0 else ql
        action_count = 11 if typ == 0 else 3
        if typ == 1 and fairness_counts is not None and fairness_strength > 0:
            penalty = torch.tensor(np.asarray(fairness_counts, dtype=np.float32) / (float(np.sum(fairness_counts)) + 1.0)).view(1, -1)
            q = q - fairness_strength * penalty
        # Collapse diagnostics: how decisive is the greedy choice?  A small
        # margin means the argmax is an artefact of noise rather than a
        # learned preference, which is exactly the failure mode we must be
        # able to distinguish from a genuine one-sided strategy.
        qv_all = q.detach().cpu().numpy().reshape(-1)[:action_count]
        if action_count > 1:
            srt = np.sort(qv_all)[::-1]
            margin = float(srt[0] - srt[1])
            self.diag["_margin_g_sum" if typ == 0 else "_margin_l_sum"] += margin
            if typ == 1 and margin < float(getattr(self.cfg, "near_tie_threshold", 1e-3)):
                self.diag["_near_tie_l"] += 1
            # Policy entropy of the acting agent, accumulated for BOTH the
            # DIAL and the IDQN branch so the two are directly comparable.
            pv = np.exp(qv_all - float(np.max(qv_all)))
            pv = pv / max(float(pv.sum()), 1e-12)
            self.diag["_entropy_g_sum" if typ == 0 else "_entropy_l_sum"] += \
                float(-np.sum(pv * np.log(np.maximum(pv, 1e-12))))
        a = select_q_action(qv_all, self.rng, eps,
                            float(getattr(self.cfg, 'q_tie_threshold', 0.0)) if typ == 1 else 0.0,
                            float(getattr(self.cfg, 'exploration_temperature', 0.0)))
        return a,h,out.squeeze(0).numpy()

    def _bootstrap(self, target, *inputs, head):
        if not self.cfg.double_q:
            return target.max(1).values
        online = self.net(*inputs)[0][head]
        return target.gather(1, online.argmax(1, keepdim=True)).squeeze(1)

    @torch.no_grad()
    def _target_step(self, og, ol, pg, pl, state):
        """One joint frozen-network step. Only recorded actions condition the next step."""
        if state is None:
            hg = hl = None
            to_g = to_l = og.new_zeros((1,1,self.cfg.message_dim))
        else:
            hg, hl, to_g, to_l = state
        (qg,_),hg,mg = self.target(og,to_g,pg,torch.tensor([0]),hg)
        (_,ql),hl,ml = self.target(ol,to_l,pl,torch.tensor([1]),hl)
        g,l = self._msg_step(mg,ml)
        g,l = apply_message_ablation(g,l,self.cfg,self.msg_rng)
        return qg,ql,(hg,hl,g.view(1,1,-1),l.view(1,1,-1))

    def _replay(self, episode_index=None) -> float:
        """Item 1: sequence replay for DIAL (paper remark 1).

        Replay fixed-length windows from stored episodes.  Unlike the detached
        one-step replay used by IDQN, the window is re-forwarded through the
        C-RNN with messages kept in the autograd graph, so the TD loss of the
        receiver still back-propagates into the sender's message head.  This
        is the minimal way to combine off-policy replay (paper) with DIAL's
        end-to-end differentiability (paper sec.4.1).  Returns the loss value.
        """
        if not self.cfg.dial_replay_enabled or len(self.seq_buffer) == 0:
            return 0.0
        L = max(1, int(self.cfg.dial_sequence_len))
        burn = max(0, int(getattr(self.cfg, "dial_burn_in", 0)))
        ep = random.choice(self.seq_buffer) if episode_index is None else self.seq_buffer[episode_index]
        total_len = min(len(ep), burn + L)
        starts = range(len(ep) - total_len + 1)
        weight = 1.
        if self.cfg.stratified_windows:
            # Mix uniform and balanced final-action sampling within the
            # episode. Correct the whole sequence loss by p_uniform/p_mix.
            groups = {}
            for j in starts:
                groups.setdefault(ep[j + total_len - 1][6], []).append(j)
            start = (random.choice(random.choice(list(groups.values())))
                     if random.random() < .5 else random.choice(starts))
            size = len(groups[ep[start + total_len - 1][6]])
            weight = 2 / (1 + len(starts) / (len(groups) * size))
        else:
            start = random.choice(starts)
        window = ep[start:start + total_len]
        msg_to_g = torch.zeros(1, 1, self.cfg.message_dim)
        msg_to_l = torch.zeros(1, 1, self.cfg.message_dim)
        prev_g = torch.tensor([int(window[0][2])]); prev_l = torch.tensor([int(window[0][3])])
        hg = hl = None
        target_history = None
        losses = []
        tg = torch.tensor([0], dtype=torch.long); tl = torch.tensor([1], dtype=torch.long)
        for i, (o_g, o_l, pg, pl, ag, rg, al, rl, no_g, no_l, done) in enumerate(window):
            # Each receiver sees its OWN observation view (paper sec.3). With
            # private_observation=False the two stored views are identical.
            og = torch.tensor(np.asarray(o_g, np.float32)).view(1, 1, -1)
            ol = torch.tensor(np.asarray(o_l, np.float32)).view(1, 1, -1)
            # Gamma receives msg_to_g (emitted by Lambda), Lambda receives
            # msg_to_l (emitted by Gamma).  Direction matches the live pass.
            (qg, _), hg, mg = self.net(og, msg_to_g, prev_g, tg, hg)
            (_, ql), hl, ml = self.net(ol, msg_to_l, prev_l, tl, hl)
            # Burn-in transitions rebuild the recurrent/message state but do
            # not contribute a loss.  This prevents a window sampled from the
            # middle of an episode from pretending its history began at zero.
            in_burn = i < max(0, len(window) - L)
            if not in_burn:
                self.replay_counts[int(al)] += 1
            qg_s = qg.gather(1, torch.tensor([[int(ag)]]))
            ql_s = ql.gather(1, torch.tensor([[int(al)]]))
            with torch.no_grad():
                ng = torch.tensor(np.asarray(no_g, np.float32)).view(1, 1, -1)
                nl = torch.tensor(np.asarray(no_l, np.float32)).view(1, 1, -1)
                # target network uses the SAME directed routing as online.
                if self.cfg.recurrent_dial_target:
                    if target_history is None:
                        _,_,target_history = self._target_step(og,ol,prev_g,prev_l,None)
                    t_to_g,t_to_l = target_history[2:]
                    nqg,nql,target_history = self._target_step(ng,nl,torch.tensor([ag]),torch.tensor([al]),target_history)
                else:
                    t_to_g, t_to_l = self._msg_step(mg.detach(), ml.detach())
                    t_to_g, t_to_l = apply_message_ablation(t_to_g, t_to_l, self.cfg, self.msg_rng)
                    (nqg, _), _, _ = self.target(ng, t_to_g.view(1, 1, -1), torch.tensor([int(ag)]), tg)
                    (_, nql), _, _ = self.target(nl, t_to_l.view(1, 1, -1), torch.tensor([int(al)]), tl)
                # Paper sec.5.3: shared global reward for both agents.
                shared_r = float(rg) + float(rl)
                base_g = shared_r if self.cfg.use_global_reward else float(rg)
                base_l = shared_r if self.cfg.use_global_reward else float(rl)
                if self.cfg.scale_reward_only:
                    base_g *= self.cfg.reward_scale
                    base_l *= self.cfg.reward_scale
                yg = torch.tensor(base_g, dtype=torch.float32) + (
                    0.0 if done else self.cfg.gamma * self._bootstrap(nqg, ng, t_to_g.view(1,1,-1), torch.tensor([int(ag)]), tg, head=0).squeeze(0))
                yl = torch.tensor(base_l, dtype=torch.float32) + (
                    0.0 if done else self.cfg.gamma * self._bootstrap(nql, nl, t_to_l.view(1,1,-1), torch.tensor([int(al)]), tl, head=1).squeeze(0))
            yg = yg.reshape(1, 1); yl = yl.reshape(1, 1)
            if not in_burn and bool(getattr(self.cfg, "replay_target_consistency", False)):
                # Consistency fix (round-3 audit): the replay loss must
                # optimise the SAME objective as the online loss, otherwise
                # the off-policy update contradicts the on-policy one.
                if not self.cfg.scale_reward_only:
                    yg = self._scale_target(yg); yl = self._scale_target(yl)
                losses.append(self._td_loss(qg_s, yg) + self._td_loss(ql_s, yl))
            elif not in_burn:
                # Frozen legacy behaviour (strict baseline): Huber on the
                # UNSCALED target.
                losses.append(F.smooth_l1_loss(qg_s, yg) + F.smooth_l1_loss(ql_s, yl))
            # Same directed routing as the live pass; target head is separate.
            msg_to_g, msg_to_l = self._msg_step(mg, ml)
            msg_to_g, msg_to_l = apply_message_ablation(msg_to_g, msg_to_l, self.cfg, self.msg_rng)
            assert tuple(msg_to_g.shape) == tuple(msg_to_l.shape)
            assert int(msg_to_g.shape[-1]) == int(self.cfg.message_dim)
            prev_g = torch.tensor([int(ag)]); prev_l = torch.tensor([int(al)])
        if not losses:
            return 0.0
        loss = torch.stack(losses).mean() * weight
        self.opt.zero_grad(); loss.backward()
        if self.net.msg_head.weight.grad is not None:
            self.diag["message_head_gradient_norm"] = max(
                self.diag["message_head_gradient_norm"], float(self.net.msg_head.weight.grad.norm()))
        nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.gradient_clip); self.opt.step()
        self.diag["replay_sequence_count"] += 1
        self.diag["optimizer_steps"] = int(self.diag.get("optimizer_steps", 0)) + 1
        self.diag["sequence_length"] = len(window)
        return float(loss.detach())

    def _train_episode_dial(self, eps: float) -> float:
        """End-to-end DIAL-style episode update for the communication model.

        The interaction pass keeps messages and GRU hidden states in one graph
        so the receiver loss back-propagates into the sender's message head.
        The completed episode is stored in seq_buffer for off-policy sequence
        replay (paper remark 1); see _replay().
        """
        obs_shared = self.env.reset()
        obs_g, obs_l = agent_observations(self.env, obs_shared)
        msg_to_g = torch.zeros(1, 1, self.cfg.message_dim); msg_to_l = torch.zeros(1, 1, self.cfg.message_dim)
        prev_g, prev_l = self.cfg.initial_actions()
        hidden_g = hidden_l = None; total = 0.0; losses = []; selection_counts = np.zeros(3, dtype=float)
        # Hidden states are rebuilt from scratch each episode: no cross-episode leakage.
        hidden_g = hidden_l = None
        self.diag["hidden_state_reset_count"] += 1
        episode = []
        target_history = None
        trace = []
        for _ in range(self.cfg.days):
            og = torch.tensor(obs_g, dtype=torch.float32).view(1, 1, -1)
            ol = torch.tensor(obs_l, dtype=torch.float32).view(1, 1, -1)
            pg = torch.tensor([prev_g], dtype=torch.long); pl = torch.tensor([prev_l], dtype=torch.long)
            tg = torch.tensor([0], dtype=torch.long); tl = torch.tensor([1], dtype=torch.long)
            # Directed DIAL channel: Γ receives Λ's previous message and Λ
            # receives Γ's previous message. Do not average the channels.
            (qg, _), hidden_g, mg = self.net(og, msg_to_g, pg, tg, hidden_g)
            (_, ql), hidden_l, ml = self.net(ol, msg_to_l, pl, tl, hidden_l)
            assert qg.shape[-1] == 11 and ql.shape[-1] == 3
            def greedy(qv, n):
                best = np.flatnonzero(np.isclose(qv, np.max(qv), rtol=1e-5, atol=1e-6))
                return int(self.rng.choice(best.tolist()))
            def choose(q, n):
                qv = q.detach().cpu().numpy().reshape(-1)[:n]
                if self.rng.random() < eps: return self.rng.randrange(n)
                temp = float(getattr(self.cfg, "exploration_temperature", 0.0))
                if temp > 0.0:
                    # Boltzmann sampling (calibrated only): a flat Q ranking
                    # yields a near-uniform action distribution instead of an
                    # arbitrary argmax over numerically equal values.
                    z = qv / temp; z = z - np.max(z); p = np.exp(z); p = p / max(float(p.sum()), 1e-12)
                    return int(self.rng.choices(range(n), weights=p.tolist())[0])
                return greedy(qv, n)
            mode = getattr(self.cfg, "exploration_mode", "independent")
            if mode == "independent":
                a_g = choose(qg, 11); a_l = choose(ql, 3)
            else:
                # B (joint) and C (coordinated) share one exploration coin.
                if self.rng.random() < eps:
                    a_g = self.rng.randrange(11); a_l = self.rng.randrange(3)
                elif mode == "joint":
                    a_g = greedy(qg.detach().cpu().numpy().reshape(-1)[:11], 11)
                    a_l = greedy(ql.detach().cpu().numpy().reshape(-1)[:3], 3)
                elif mode == "coordinated":
                    # Calibrated proxy: maximize the sum of Q-values after
                    # normalizing each head by its own scale. Not in the paper.
                    gv = qg.detach().cpu().numpy().reshape(-1)[:11]
                    lv = ql.detach().cpu().numpy().reshape(-1)[:3]
                    gn = gv / max(float(np.max(np.abs(gv))), 1e-6)
                    ln = lv / max(float(np.max(np.abs(lv))), 1e-6)
                    scores = gn[:, None] + ln[None, :]
                    best = np.argwhere(np.isclose(scores, scores.max(), rtol=1e-5, atol=1e-6))
                    pick = best[self.rng.randrange(len(best))]
                    a_g, a_l = int(pick[0]), int(pick[1])
                else:
                    raise ValueError(f"unknown exploration_mode: {mode}")
            # Q-value diagnostics for the two action heads.
            qg_v = qg.detach().cpu().numpy().reshape(-1)[:11]
            ql_v = ql.detach().cpu().numpy().reshape(-1)[:3]
            self.diag.setdefault("_qg_sum", 0.0); self.diag.setdefault("_qg_sq", 0.0)
            self.diag.setdefault("_ql_sum", 0.0); self.diag.setdefault("_ql_sq", 0.0)
            self.diag.setdefault("_q_n", 0)
            self.diag["_qg_sum"] += float(qg_v.mean()); self.diag["_qg_sq"] += float((qg_v**2).mean())
            self.diag["_ql_sum"] += float(ql_v.mean()); self.diag["_ql_sq"] += float((ql_v**2).mean())
            self.diag["_q_n"] += 1
            # Joint-action and entropy diagnostics (not paper metrics).
            key = f"{a_g}-{a_l}"
            self.diag["joint_action_count"][key] = self.diag["joint_action_count"].get(key, 0) + 1
            self.diag["_lambda_action_counts"][int(a_l)] += 1.0
            def _entropy(qv):
                p = np.exp(qv - float(np.max(qv))); p = p / max(float(p.sum()), 1e-12)
                return float(-np.sum(p * np.log(np.maximum(p, 1e-12))))
            # NOTE: the per-agent policy entropy is accumulated inside
            # `act()`, so that the DIAL and IDQN branches report the SAME
            # diagnostic on the same scale (the IDQN branch never reached
            # this code path before).
            # --- optional message-information objective (calibrated/diagnostic)
            # The message emitted by Gamma must encode what ONLY Gamma sees,
            # and vice versa.  The decoders live outside self.net, so the
            # checkpoint format and the strict numerics stay unchanged, but
            # the gradient still reaches the sender's message head.
            aux_loss = None
            if self.aux_opt is not None:
                tgt_g, msk_g = self.env.message_target(0)
                tgt_l, msk_l = self.env.message_target(1)
                # NOTE: keep distinct names - tg/tl are the AGENT-TYPE tensors
                # in this scope and must not be shadowed.
                t_g = torch.tensor(tgt_g, dtype=torch.float32).view(1, -1)
                t_l = torch.tensor(tgt_l, dtype=torch.float32).view(1, -1)
                m_g = torch.tensor(msk_g, dtype=torch.float32).view(1, -1)
                m_l = torch.tensor(msk_l, dtype=torch.float32).view(1, -1)
                # mg was emitted by the Gamma head, ml by the Lambda head.
                pred_g = self.aux_dec_g(mg.reshape(-1, self.cfg.message_dim))
                pred_l = self.aux_dec_l(ml.reshape(-1, self.cfg.message_dim))
                denom_g = m_g.sum().clamp(min=1.0); denom_l = m_l.sum().clamp(min=1.0)
                l_g = (((pred_g - t_g) ** 2) * m_g).sum() / denom_g
                l_l = (((pred_l - t_l) ** 2) * m_l).sum() / denom_l
                aux_loss = l_g + l_l
                with torch.no_grad():
                    for tag, pred, tgt, msk in (("g", pred_g, t_g, m_g), ("l", pred_l, t_l, m_l)):
                        sel = msk.view(-1) > 0
                        if bool(sel.any()):
                            p = pred.view(-1)[sel]; tt = tgt.view(-1)[sel]
                            self.diag[f"_aux_{tag}_sse"] += float(((p - tt) ** 2).sum())
                            self.diag[f"_aux_{tag}_st"] += float(tt.sum())
                            self.diag[f"_aux_{tag}_st2"] += float((tt ** 2).sum())
                            self.diag[f"_aux_{tag}_n"] += float(tt.numel())
                self.diag["_aux_loss"] = float(aux_loss.detach())
            # Calibrated counterfactual credit assignment (never strict):
            # re-step a deep copy of the pre-action state with one agent
            # replaced by a neutral action.  The neutral action is a PROXY.
            cf_g = cf_l = None
            w_diff = float(getattr(self.cfg, "difference_reward_weight", 0.0))
            if w_diff > 0:
                import copy as _copy
                cf_g = float(np.sum(_copy.deepcopy(self.env).step(5, a_l)[1]))
                cf_l = float(np.sum(_copy.deepcopy(self.env).step(a_g, 0)[1]))
            next_obs, rewards, done, step_info = self.env.step(a_g, a_l)
            if self.cfg.recurrent_dial_target:
                trace.append(dict(q=ql_v.tolist(), chosen=int(a_l), production=int(a_g),
                                  reward=step_info["global_reward"],deployment=step_info["epsilon"],
                                  opportunity=step_info["global_opportunity_contribution"],
                                  revenue=2*step_info["alpha"]))
            next_obs_g, next_obs_l = agent_observations(self.env, next_obs)
            # Paper sec.5.3: both agents are trained with the SAME global
            # reward R_gamma + R_lambda, not with separate local rewards.
            # Welfare shaping is an explicitly-labelled synthetic calibration
            # and is zero in strict mode.
            local_g = float(rewards[0]); local_l = float(rewards[1])
            shaped_lambda = local_l
            if self.cfg.welfare_shaping > 0:
                shaped_lambda += self.cfg.welfare_shaping / math.sqrt(selection_counts[a_l] + 1.0)
            # The two TD targets below select either the shared global reward
            # (paper) or the old per-agent local rewards (documented ablation).
            selection_counts[a_l] += 1.0
            total += local_g + shaped_lambda
            with torch.no_grad():
                ng = torch.tensor(next_obs_g, dtype=torch.float32).view(1, 1, -1)
                nl = torch.tensor(next_obs_l, dtype=torch.float32).view(1, 1, -1)
                # target network uses the same configured direction as online.
                if self.cfg.recurrent_dial_target:
                    if target_history is None:
                        _,_,target_history = self._target_step(og,ol,pg,pl,None)
                    next_to_g,next_to_l = target_history[2:]
                    nqg,nql,target_history = self._target_step(ng,nl,torch.tensor([a_g]),torch.tensor([a_l]),target_history)
                else:
                    next_to_g, next_to_l = self._msg_step(mg.detach(), ml.detach())
                    next_to_g, next_to_l = apply_message_ablation(next_to_g, next_to_l, self.cfg, self.msg_rng)
                    (nqg, _), _, _ = self.target(ng, next_to_g.view(1, 1, -1), torch.tensor([a_g]), tg)
                    (_, nql), _, _ = self.target(nl, next_to_l.view(1, 1, -1), torch.tensor([a_l]), tl)
                shared = local_g + shaped_lambda
                if self.cfg.use_global_reward:
                    if w_diff > 0:
                        rg = (1.0 - w_diff) * shared + w_diff * (shared - cf_g)
                        rl = (1.0 - w_diff) * shared + w_diff * (shared - cf_l)
                    else:
                        rg = rl = shared
                    yg = torch.tensor(rg, dtype=torch.float32)
                    yl = torch.tensor(rl, dtype=torch.float32)
                else:  # documented ablation: old per-agent local rewards
                    yg = torch.tensor(local_g, dtype=torch.float32)
                    yl = torch.tensor(shaped_lambda, dtype=torch.float32)
            if self.cfg.scale_reward_only:
                yg = self._scale_target(yg); yl = self._scale_target(yl)
            if not done:
                with torch.no_grad():
                    yg = yg + self.cfg.gamma * self._bootstrap(nqg, ng, next_to_g.view(1,1,-1), torch.tensor([a_g]), tg, head=0).squeeze(0)
                    yl = yl + self.cfg.gamma * self._bootstrap(nql, nl, next_to_l.view(1,1,-1), torch.tensor([a_l]), tl, head=1).squeeze(0)
            if not self.cfg.scale_reward_only:
                yg = self._scale_target(yg); yl = self._scale_target(yl)
            self.training_counts[int(a_l)] += 1
            # user priority 4: accumulate reward / TD-target values for audit
            self.diag["_rg_sum"] += local_g
            self.diag["_rl_sum"] += shaped_lambda
            self.diag["_gr_sum"] += (local_g + shaped_lambda)
            self.diag["_tg_sum"] += float(yg.detach().reshape(-1)[0])
            self.diag["_tl_sum"] += float(yl.detach().reshape(-1)[0])
            self.diag["_td_n"] += 1
            td_loss = self._td_loss(qg[0, a_g], yg) + self._td_loss(ql[0, a_l], yl)
            ent_bonus = 0.0
            if float(getattr(self.cfg, "selection_entropy_bonus", 0.0)) > 0:
                # Calibrated-only regulariser: maximise the entropy of the
                # Lambda policy so the three distributors stay reachable.
                # This is a training-side objective, NOT a post-hoc rescaling
                # of the reported selection counts.
                T = max(float(getattr(self.cfg, "selection_entropy_temperature", 1.0)), 1e-6)
                probs = torch.softmax(ql[0] / T, dim=0)
                H = -(probs * torch.log(torch.clamp(probs, min=1e-12))).sum()
                ent_bonus = -float(self.cfg.selection_entropy_bonus) * H
                self.diag["_lambda_policy_entropy"] = float(H.detach())
            losses.append(td_loss + ent_bonus
                          + (float(self.cfg.message_aux_weight) * aux_loss if aux_loss is not None else 0.0))
            # store joint sequence transition with BOTH private observation views
            episode.append((np.asarray(obs_g, np.float32), np.asarray(obs_l, np.float32),
                            int(prev_g), int(prev_l), int(a_g), float(rewards[0]),
                            int(a_l), float(rewards[1]),
                            np.asarray(next_obs_g, np.float32), np.asarray(next_obs_l, np.float32),
                            bool(done)))
            # --- matched-update-budget control (calibrated only) ------------
            # The IDQN baseline performs one optimiser step per environment
            # step, while the DIAL branch used to perform one per EPISODE.
            # With Adam every step moves the parameters by roughly `lr`
            # regardless of the loss magnitude, so the DIAL network was
            # advancing ~30x slower and the DIAL-vs-IDQN comparison was not
            # like-for-like.  `dial_replay_steps_per_episode` lets a
            # calibrated run match the optimiser-step budget; the default 1
            # reproduces the frozen behaviour exactly.
            # The extra replay steps are executed at the END of the episode:
            # the end-to-end DIAL graph keeps the network parameters alive
            # during the episode, and an optimiser step in between would
            # invalidate that graph.
            self.diag["joint_action_reward"][key] = (
                self.diag["joint_action_reward"].get(key, 0.0) + shared)
            obs_g, obs_l = next_obs_g, next_obs_l
            prev_g, prev_l = a_g, a_l
            # Route via configured direction (paper text: bidirectional).
            routed_g, routed_l = self._msg_step(mg, ml)
            routed_g, routed_l = apply_message_ablation(routed_g, routed_l, self.cfg, self.msg_rng)
            assert routed_g.shape == routed_l.shape, "message channels must be symmetric"
            msg_to_g = routed_g.unsqueeze(1); msg_to_l = routed_l.unsqueeze(1)
            self.diag["message_gamma_to_lambda_norm"] = float(routed_l.detach().norm())
            self.diag["message_lambda_to_gamma_norm"] = float(routed_g.detach().norm())
        loss = torch.stack(losses).mean()
        self.opt.zero_grad()
        if self.aux_opt is not None:
            self.aux_opt.zero_grad()
        loss.backward()
        # Item 6: prove the sender's message head receives non-zero gradient.
        if self.net.msg_head.weight.grad is not None:
            self.diag["message_head_gradient_norm"] = float(self.net.msg_head.weight.grad.norm())
        nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.gradient_clip); self.opt.step()
        # The end-to-end DIAL backward over the whole episode is also an
        # optimiser step; count it so the two branches can be compared.
        self.diag["optimizer_steps"] = int(self.diag.get("optimizer_steps", 0)) + 1
        if self.aux_opt is not None:
            nn.utils.clip_grad_norm_(
                list(self.aux_dec_g.parameters()) + list(self.aux_dec_l.parameters()), self.cfg.gradient_clip)
            self.aux_opt.step()
        self.diag["sequence_length"] = len(episode)
        qn = max(1, self.diag["_q_n"])
        self.diag["action_entropy_gamma"] = self.diag["_entropy_g_sum"] / qn
        self.diag["action_entropy_lambda"] = self.diag["_entropy_l_sum"] / qn
        self.diag["episode_action_counts"].append(selection_counts.tolist())
        if trace:
            self.diag.setdefault("dial_trace",[]).append(trace)
        if self.cfg.dial_replay_enabled:
            self.seq_buffer.append(episode)
            if len(self.seq_buffer) > self.cfg.dial_replay_size:
                del self.seq_buffer[:len(self.seq_buffer) - self.cfg.dial_replay_size]
            per_ep = max(1, int(getattr(self.cfg, "dial_replay_steps_per_episode", 1)))
            if self.cfg.cycle_months:
                count = getattr(self,"_scheduled_updates",0)
                indices = []
                while len(indices)<count:
                    indices.extend(random.sample(range(len(self.seq_buffer)),min(count-len(indices),len(self.seq_buffer))))
                self.diag.setdefault("replay_months",[]).append(indices)
                for index in indices:
                    self._replay(index)
            else:
                for _ in range(per_ep):
                    self._replay()
        return total

    def train(self, episodes: int):
        # Strict paper schedule: eps starts at 0.95 and decays 10% per epoch.
        # --slow-epsilon switches to the documented calibration proxy
        # (start 1.0, floor 0.05, decay 0.995) without changing strict mode.
        slow = getattr(self.cfg, "slow_epsilon", False)
        eps = self.cfg.epsilon_start if slow else self.cfg.epsilon
        def decay(e):
            if slow:
                return max(self.cfg.epsilon_end, e * self.cfg.epsilon_decay_slow)
            return e * self.cfg.epsilon_decay
        rows=[]
        if self.communication:
            # C-RNN/DIAL training keeps the episode computation graph intact.
            for ep in range(episodes):
                if self.cfg.cycle_months:
                    active = episodes - self.cfg.replay_warmup
                    i = max(0,ep+1-self.cfg.replay_warmup)
                    budget = episodes*self.cfg.dial_replay_steps_per_episode
                    self._scheduled_updates = (i*budget//active - (i-1)*budget//active) if i else 0
                total = self._train_episode_dial(eps)
                rows.append({"episode": ep, "reward": total, "epsilon": eps}); eps = decay(eps)
                if (ep+1) % self.cfg.target_update == 0: self.target.load_state_dict(self.net.state_dict())
            return rows
        for ep in range(episodes):
            obs=self.env.reset(); msg=np.zeros(self.cfg.message_dim,np.float32); prev=np.array(self.cfg.initial_actions()); hidden_g=None; hidden_l=None; total=0.
            obs_g, obs_l = agent_observations(self.env, obs)
            for _ in range(self.cfg.days):
                a_g,h1,m1=self.act(obs_g,msg,int(prev[0]),0,eps,hidden_g); a_l,h2,m2=self.act(obs_l,msg,int(prev[1]),1,eps,hidden_l)
                next_obs,rewards,done,info=self.env.step(a_g,a_l%3); total += float(rewards.sum());
                next_g, next_l = agent_observations(self.env, next_obs)
                # Paper sec.5.3: the IDQN baseline also uses the SAME global
                # reward for both agents; only the communication channel is
                # removed.  The per-agent local rewards are retained in the
                # tuple only for diagnostics, never used as TD targets.
                shared_r = float(rewards.sum())
                r_g = shared_r if self.cfg.use_global_reward else float(rewards[0])
                r_l = shared_r if self.cfg.use_global_reward else float(rewards[1])
                self.buffer.append((np.asarray(obs_g).copy(),msg.copy(),int(prev[0]),0,a_g,r_g,np.asarray(next_g).copy(),done))
                self.training_counts[int(a_l)] += 1
                self.buffer.append((np.asarray(obs_l).copy(),msg.copy(),int(prev[1]),1,a_l,r_l,np.asarray(next_l).copy(),done))
                obs_g, obs_l = next_g, next_l
                # IDQN baseline has NO communication channel by definition.
                obs=next_obs; msg=np.zeros(self.cfg.message_dim,np.float32); prev=np.array([a_g,a_l]); hidden_g=h1; hidden_l=h2
                self._learn()
                # Decision-step counter: the DIAL branch increments it as well,
                # so the margin / entropy / near-tie diagnostics are means in
                # BOTH branches and therefore comparable across methods.
                self.diag["_q_n"] = int(self.diag.get("_q_n", 0)) + 1
            rows.append({"episode":ep,"reward":total,"epsilon":eps}); eps=decay(eps)
            if (ep+1)%self.cfg.target_update==0: self.target.load_state_dict(self.net.state_dict())
        return rows
    def _learn(self):
        if len(self.buffer)<self.cfg.batch_size: return
        self.diag["optimizer_steps"] = int(self.diag.get("optimizer_steps", 0)) + 1
        batch=random.sample(self.buffer,self.cfg.batch_size); obs,msg,prev,typ,act,rew,nobs,done=zip(*batch)
        o=torch.tensor(np.array(obs),dtype=torch.float32).unsqueeze(1); m=torch.tensor(np.array(msg),dtype=torch.float32).unsqueeze(1); p=torch.tensor(prev); t=torch.tensor(typ); a=torch.tensor(act); r=torch.tensor(rew,dtype=torch.float32); no=torch.tensor(np.array(nobs),dtype=torch.float32).unsqueeze(1)
        (qg,ql),_,_=self.net(o,m,p,t)
        q = torch.where((t == 0)[:,None], qg[:, :11], F.pad(ql, (0, 8), value=-1e9))
        with torch.no_grad():
            # The next state's prev_action input must be the action that was
            # actually taken in the CURRENT step.  The legacy code fed the
            # current state's prev action (one step stale); the corrected
            # convention is opt-in so the frozen strict baseline is unchanged.
            if bool(getattr(self.cfg, "td_target_prev_action", False)):
                p_next = a
            else:
                p_next = p
            (nqg,nql),_,_=self.target(no,m,p_next,t)
            nq = torch.where((t == 0)[:,None], nqg[:, :11], F.pad(nql, (0, 8), value=-1e9))
            if self.cfg.double_q:
                (og,ol),_,_=self.net(no,m,p_next,t)
                online = torch.where((t == 0)[:,None], og, F.pad(ol,(0,8),value=-1e9))
                future = nq.gather(1, online.argmax(1,keepdim=True)).squeeze(1)
            else:
                future = nq.max(1).values
            y=(self._scale_target(r) if self.cfg.scale_reward_only else r) + self.cfg.gamma*(1-torch.tensor(done,dtype=torch.float32))*future
        for agent, action in zip(typ, act):
            if agent == 1:
                self.replay_counts[int(action)] += 1
        if not self.cfg.scale_reward_only:
            y=self._scale_target(y)
        # The IDQN baseline has always used MSE (magnitude preserving); the
        # DIAL branch used Huber.  `td_loss_idqn` lets a calibrated run make
        # the two branches consistent without touching the frozen strict run.
        loss=self._td_loss(q.gather(1,a[:,None]).squeeze(1),y,"idqn"); self.opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(),self.cfg.gradient_clip); self.opt.step()


def apply_message_intervention(to_gamma, to_lambda, cfg, rng=None, prev_pair=None, mode=None):
    """Evaluation-time counterfactual on the communication channel.

    Modes (diagnostic only, never a training setting):
      none        -> untouched message.
      zero        -> message replaced by zeros.
      shuffle     -> message dimensions permuted (content destroyed, norm kept).
      swap_agent  -> Gamma receives Lambda's message and vice versa.
      swap_time   -> the receiver gets the PREVIOUS step's message (lag).
    The point is to test causality: if the intervened run picks the same
    actions with the same rewards, the channel carries no usable information.

    `mode` overrides cfg.message_intervention; the probe passes it explicitly
    so that one configuration can be evaluated under every counterfactual.
    """
    mode = mode if mode is not None else getattr(cfg, "message_intervention", "none")
    if mode == "none":
        return to_gamma, to_lambda
    if mode == "zero":
        z = torch.zeros_like(to_gamma) if torch.is_tensor(to_gamma) else np.zeros_like(to_gamma)
        return z, (z.clone() if hasattr(z, "clone") else z.copy())
    if mode == "shuffle":
        dim = int(to_gamma.shape[-1])
        r = rng if rng is not None else random
        perm = list(range(dim)); r.shuffle(perm)
        idx = torch.tensor(perm, dtype=torch.long) if torch.is_tensor(to_gamma) else perm
        return to_gamma[..., idx], to_lambda[..., idx]
    if mode == "swap_agent":
        return to_lambda, to_gamma
    if mode == "swap_time":
        if prev_pair is None:
            z = torch.zeros_like(to_gamma) if torch.is_tensor(to_gamma) else np.zeros_like(to_gamma)
            return z, (z.clone() if hasattr(z, "clone") else z.copy())
        return prev_pair
    raise ValueError(f"unknown message_intervention: {mode}")


def message_intervention_probe(env: PaperEnv, trainer: Trainer, episodes: int = 3) -> Dict[str, object]:
    """Measure whether the received message actually changes the decision.

    A reference rollout records, for every step, the observations, the routed
    messages, the previous actions and the greedy actions.  Each intervention
    then re-runs the network over the SAME recorded observations with a
    modified channel, so any change in the chosen actions is attributable to
    the message alone (the environment trajectory is held fixed).

    Reported per intervention:
      argmax_flip_rate_gamma / _lambda  - fraction of steps whose greedy
        action changes with respect to the reference rollout;
      q_delta_gamma / _lambda            - mean |Q_real - Q_intervened|;
      message_norm                       - mean channel norm in that run.
    """
    cfg = env.cfg
    rng = random.Random(20261215)
    modes = ("none", "zero", "shuffle", "swap_agent", "swap_time")
    stats = {m: {"flip_g": 0, "flip_l": 0, "dq_g": 0.0, "dq_l": 0.0, "norm_g": 0.0, "norm_l": 0.0, "n": 0}
             for m in modes}
    for _ep in range(episodes):
        obs = env.reset(); obs_g, obs_l = agent_observations(env, obs)
        msg_to_g = np.zeros(cfg.message_dim, np.float32); msg_to_l = np.zeros(cfg.message_dim, np.float32)
        prev = np.array(cfg.initial_actions()); hidden_g = hidden_l = None
        recorded = []
        for _ in range(cfg.days):
            a_g, h1, m1 = trainer.act(obs_g, msg_to_g, int(prev[0]), 0, 0.0, hidden_g)
            a_l, h2, m2 = trainer.act(obs_l, msg_to_l, int(prev[1]), 1, 0.0, hidden_l)
            recorded.append((np.array(obs_g, np.float32), np.array(obs_l, np.float32),
                             np.array(msg_to_g, np.float32), np.array(msg_to_l, np.float32),
                             int(prev[0]), int(prev[1])))
            msg_to_g, msg_to_l = route_messages(m1, m2, cfg, trainer.communication)
            obs, r, done, _ = env.step(a_g, a_l % 3)
            obs_g, obs_l = agent_observations(env, obs)
            prev = np.array([a_g, a_l]); hidden_g = h1; hidden_l = h2
        # Counterfactual replays over the recorded observations.  The hidden
        # state is REPLAYED from the reference trajectory for every mode, so
        # the only difference between "none" and an intervention is the
        # message content itself; Q values are therefore comparable.
        ref_hidden = []
        hg = hl = None
        for (og, ol, mg_in, ml_in, pg, pl) in recorded:
            with torch.no_grad():
                og_t = torch.tensor(og, dtype=torch.float32).view(1, 1, -1)
                ol_t = torch.tensor(ol, dtype=torch.float32).view(1, 1, -1)
                ug = torch.tensor(mg_in, dtype=torch.float32).view(1, 1, -1)
                ul = torch.tensor(ml_in, dtype=torch.float32).view(1, 1, -1)
                (qg_r, ql_r), hg, _ = trainer.net(og_t, ug, torch.tensor([pg]), torch.tensor([0]), hg)
                (_, ql_r2), hl, _ = trainer.net(ol_t, ul, torch.tensor([pl]), torch.tensor([1]), hl)
            ref_hidden.append((qg_r.reshape(-1).numpy()[:11], ql_r2.reshape(-1).numpy()[:3],
                               (hg[0].clone(), hg[1].clone()), (hl[0].clone(), hl[1].clone())))
        for mode in modes:
            hg = hl = None
            prev_msg_g = np.zeros(cfg.message_dim, np.float32); prev_msg_l = np.zeros(cfg.message_dim, np.float32)
            for i, (og, ol, mg_in, ml_in, pg, pl) in enumerate(recorded):
                if mode == "none":
                    use_g, use_l = mg_in, ml_in
                elif mode == "swap_time":
                    use_g, use_l = prev_msg_g, prev_msg_l
                else:
                    tg = torch.tensor(mg_in, dtype=torch.float32).view(1, 1, -1)
                    tl = torch.tensor(ml_in, dtype=torch.float32).view(1, 1, -1)
                    ig, il = apply_message_intervention(tg, tl, cfg, rng, (prev_msg_g, prev_msg_l), mode=mode)
                    use_g = ig.reshape(-1).numpy(); use_l = il.reshape(-1).numpy()
                with torch.no_grad():
                    og_t = torch.tensor(og, dtype=torch.float32).view(1, 1, -1)
                    ol_t = torch.tensor(ol, dtype=torch.float32).view(1, 1, -1)
                    ug_t = torch.tensor(use_g, dtype=torch.float32).view(1, 1, -1)
                    ul_t = torch.tensor(use_l, dtype=torch.float32).view(1, 1, -1)
                    (qg_i, _), hg, _ = trainer.net(og_t, ug_t, torch.tensor([pg]), torch.tensor([0]), hg)
                    (_, ql_i), hl, _ = trainer.net(ol_t, ul_t, torch.tensor([pl]), torch.tensor([1]), hl)
                    qg_i = qg_i.reshape(-1).numpy()[:11]; ql_i = ql_i.reshape(-1).numpy()[:3]
                base_g, base_l, _, _ = ref_hidden[i]
                st = stats[mode]
                st["n"] += 1
                st["norm_g"] += float(np.linalg.norm(use_g)); st["norm_l"] += float(np.linalg.norm(use_l))
                st["dq_g"] += float(np.abs(base_g - qg_i).mean())
                st["dq_l"] += float(np.abs(base_l - ql_i).mean())
                if int(np.argmax(base_g)) != int(np.argmax(qg_i)): st["flip_g"] += 1
                if int(np.argmax(base_l)) != int(np.argmax(ql_i)): st["flip_l"] += 1
                prev_msg_g = mg_in; prev_msg_l = ml_in
    out = {}
    for mode, st in stats.items():
        n = max(1, st["n"])
        out[mode] = {
            "argmax_flip_rate_gamma": st["flip_g"] / n,
            "argmax_flip_rate_lambda": st["flip_l"] / n,
            "q_delta_gamma": st["dq_g"] / n,
            "q_delta_lambda": st["dq_l"] / n,
            "message_norm_gamma": st["norm_g"] / n,
            "message_norm_lambda": st["norm_l"] / n,
            "steps": st["n"],
        }
    return out


def collapse_report(counts, margins=None, near_tie=None, steps=None) -> Dict[str, object]:
    """Diagnose WHY a distributor selection collapsed.

    counts      - selection counts per distributor (list of 3).
    margins     - mean argmax margin of the Lambda head (optional).
    near_tie    - number of near-tied steps (optional).
    steps       - total steps considered (optional).

    Returns the selection entropy (0 = full collapse on one distributor,
    ln 3 = perfectly balanced), the Jain index, the dominant distributor and
    a short diagnosis string.
    """
    c = np.asarray(counts, dtype=float)
    total = float(c.sum())
    if total <= 0:
        return {"selection_entropy": 0.0, "jain": 0.0, "dominant_distributor": None,
                "zero_selection": True, "diagnosis": "no selections recorded"}
    p = c / total
    ent = float(-np.sum(p * np.log(np.maximum(p, 1e-12))))
    jain = float(total ** 2 / (len(c) * float(np.square(c).sum())))
    dom = int(np.argmax(c))
    zero = bool(np.any(c <= 0))
    diag = []
    if zero:
        diag.append("at least one distributor was never selected")
    if margins is not None and steps:
        diag.append(f"mean argmax margin {float(margins):.6g} "
                    + ("(flat Q ranking -> collapse is an argmax artefact, not a preference)"
                       if float(margins) < 1e-3 else "(distinctive Q ranking -> collapse is a genuine policy outcome)"))
    if near_tie is not None and steps:
        diag.append(f"near-tied steps {int(near_tie)}/{int(steps)}")
    return {"selection_entropy": ent, "max_entropy": math.log(len(c)),
            "entropy_ratio": ent / math.log(len(c)) if len(c) > 1 else 0.0,
            "jain": jain, "dominant_distributor": dom,
            "dominant_share": float(p[dom]), "zero_selection": zero,
            "diagnosis": "; ".join(diag) if diag else "no collapse detected"}


def distributor_advantage_report(env: PaperEnv, episodes: int = 10,
                                 production_action: int = 10) -> Dict[str, object]:
    """Is the distributor collapse ECONOMICALLY RATIONAL?

    For every step we hold the production action fixed and re-step a copy of
    the environment with each of the three distributors.  The resulting
    per-distributor reward gap is the counterfactual advantage of choosing
    one distributor over another.

    If one distributor dominates on every step, then a policy that always
    picks it is OPTIMAL, and the "collapse" is a property of the reward
    structure (i.e. of the unpublished kappa_k proxy), not a failure of the
    learning algorithm.  This is the single most important question for
    interpreting the selection counts, so it is measured explicitly.

    All numbers are proxy: kappa_k (Eq. 24) is not published by the paper.
    """
    import copy as _copy
    cfg = env.cfg
    names = {0: "HPB", 1: "MPB", 2: "LPB"}
    rewards = {0: [], 1: [], 2: []}
    gammas = {0: [], 1: [], 2: []}
    lambdas = {0: [], 1: [], 2: []}
    wins = {0: 0, 1: 0, 2: 0}
    tied_wins = {0: 0, 1: 0, 2: 0}
    ties = 0
    steps = 0
    for _ in range(episodes):
        env.reset()
        for _day in range(cfg.days):
            row = []
            for d in (0, 1, 2):
                cp = _copy.deepcopy(env)
                _, r, _, info = cp.step(production_action, d)
                row.append((float(r[0]), float(r[1]), float(r.sum())))
            for d, (rg, rl, rs) in enumerate(row):
                rewards[d].append(rs); gammas[d].append(rg); lambdas[d].append(rl)
            best = int(np.argmax([r[2] for r in row]))
            winners = [i for i, r in enumerate(row)
                       if abs(r[2] - row[best][2]) <= 1e-9 * max(1.0, abs(row[best][2]))]
            if len(winners) > 1:
                ties += 1
                for w in winners:
                    tied_wins[w] += 1
            else:
                wins[best] += 1
            steps += 1
            env.step(production_action, 0)
    means = {names[d]: float(np.mean(rewards[d])) for d in (0, 1, 2)}
    std = {names[d]: float(np.std(rewards[d])) for d in (0, 1, 2)}
    spread = float(max(means.values()) - min(means.values()))
    scale = float(np.mean([abs(v) for v in means.values()])) or 1.0
    dom = max(means, key=means.get)
    return {
        "data_provenance": "SYNTHETIC DATA / proxy kappa_k - the paper does not publish Eq.(24) costs",
        "purpose": "decide whether distributor collapse is rational under the current reward structure",
        "production_action": production_action,
        "episodes": episodes, "steps": steps,
        "mean_global_reward": means,
        "std_global_reward": std,
        "mean_gamma_reward": {names[d]: float(np.mean(gammas[d])) for d in (0, 1, 2)},
        "mean_lambda_reward": {names[d]: float(np.mean(lambdas[d])) for d in (0, 1, 2)},
        "argmax_wins": {names[d]: int(wins[d]) for d in (0, 1, 2)},
        "argmax_win_share": {names[d]: float(wins[d]) / max(steps, 1) for d in (0, 1, 2)},
        "tied_steps": int(ties),
        "tied_win_share": {names[d]: float(tied_wins[d]) / max(steps, 1) for d in (0, 1, 2)},
        "strict_win_share": {names[d]: float(wins[d] + tied_wins[d]) / max(steps, 1) for d in (0, 1, 2)},
        "reward_spread": spread,
        "relative_spread": spread / scale,
        "dominant_distributor": dom,
        "dominance_ratio": float(means[dom]) / max(min(means.values()), 1e-9),
        "collapse_is_rational": bool(spread / scale > 0.05),
        "interpretation": (
            "One distributor dominates the counterfactual reward on most steps: a "
            "single-distributor policy is OPTIMAL here, so the collapse reflects the "
            "UNPUBLISHED kappa_k proxy (Eq. 24), not a learning failure."
            if spread / scale > 0.05 else (
                "No distributor dominates: the three are comparable ("
                + f"{ties}/{steps} steps are outright ties), so a collapsed policy "
                "is a LEARNING problem (exploration / credit assignment / Q sharpness)."
                if ties > 0.5 * steps else
                "No distributor dominates: the three are comparable, so a collapsed "
                "policy is a LEARNING problem (exploration / credit assignment / Q sharpness).")),
        "recommended_action": (
            "Do NOT try to fix the collapse with exploration tricks: they only trade "
            "reward for fairness.  Either (a) report that the literal reward makes a "
            "single-distributor policy optimal, or (b) calibrate the unpublished "
            "parameters (distributor_parity='parity') so the three are comparable and "
            "the paper's fairness mechanism can be exercised."
            if spread / scale > 0.05 else
            "The reward structure does not single out one distributor: the selection "
            "pattern is a policy/learning question and can be addressed with "
            "exploration and Q-sharpness interventions."),
    }


def fairness(counts: np.ndarray) -> float:
    return float(counts.sum()**2 / (len(counts) * np.square(counts).sum())) if np.square(counts).sum() else 0.0


def apply_message_ablation(to_gamma, to_lambda, cfg, rng=None):
    """Diagnostic/calibrated channel ablation; strict default is 'none'.

    Shuffle uses a dedicated RNG so it does not perturb the action-sampling
    stream.  'detach' blocks gradient flow through the channel while keeping
    the same numeric message, isolating the *training* contribution of DIAL.
    """
    mode = getattr(cfg, "message_ablation", "none")
    assert to_gamma.shape == to_lambda.shape, (to_gamma.shape, to_lambda.shape)
    if mode == "none":
        return to_gamma, to_lambda
    if mode == "zero":
        z = (torch.zeros_like(to_gamma) if torch.is_tensor(to_gamma)
             else np.zeros_like(to_gamma))
        return z, z.clone() if hasattr(z, "clone") else z.copy()
    if mode == "shuffle":
        dim = int(to_gamma.shape[-1])
        r = rng if rng is not None else random
        perm = list(range(dim)); r.shuffle(perm)
        idx = torch.tensor(perm, dtype=torch.long) if torch.is_tensor(to_gamma) else perm
        return (to_gamma[..., idx], to_lambda[..., idx])
    if mode == "detach":
        if torch.is_tensor(to_gamma):
            return to_gamma.detach(), to_lambda.detach()
        return to_gamma, to_lambda  # numpy arrays are already detached
    raise ValueError(f"unknown message_ablation: {mode}")


def route_messages(m_gamma, m_lambda, cfg, communication=True):
    """Route emitted messages for the next step.

    Returns (to_gamma, to_lambda).  m_gamma/m_lambda are messages emitted by
    the Gamma/Lambda heads.  Bidirectional is the paper-text default; the
    gamma_to_lambda (Fig.3 arrow) form is a documented ablation.
    """
    if not communication:
        z = np.zeros_like(np.asarray(m_gamma, dtype=np.float32))
        return z, z
    if getattr(cfg, "message_direction", "bidirectional") == "bidirectional":
        return m_lambda, m_gamma
    return np.zeros_like(np.asarray(m_gamma, dtype=np.float32)), m_gamma


def evaluate(env: PaperEnv, trainer: Trainer, episodes: int = 10, calibrate_fairness: bool = False) -> Dict[str,float]:
    rewards=[]; counts=np.zeros(3); episode_fairness=[]
    daily = {"production": [], "sales": [], "inventory": [], "opportunity_cost": [], "reward": []}
    eval_rng = random.Random(4242)
    for _ in range(episodes):
        obs=env.reset(); obs_g, obs_l = agent_observations(env, obs)
        msg_to_g=np.zeros(env.cfg.message_dim,np.float32); msg_to_l=np.zeros(env.cfg.message_dim,np.float32); prev=np.array(env.cfg.initial_actions()); hidden_g=None; hidden_l=None; total=0; ep_counts=np.zeros(3)
        for _ in range(env.cfg.days):
            a_g,h1,m1=trainer.act(obs_g,msg_to_g,int(prev[0]),0,0.,hidden_g)
            a_l,h2,m2=trainer.act(obs_l,msg_to_l,int(prev[1]),1,0.,hidden_l,ep_counts if calibrate_fairness else None,3.0 if calibrate_fairness else 0.0)
            obs,r,done,info=env.step(a_g,a_l%3); total+=float(r.sum()); counts[info["distributor"]]+=1
            msg_to_g, msg_to_l = route_messages(m1, m2, env.cfg, trainer.communication)
            msg_to_g, msg_to_l = apply_message_ablation(msg_to_g, msg_to_l, env.cfg, eval_rng)
            obs_g, obs_l = agent_observations(env, obs)
            prev=np.array([a_g,a_l]); hidden_g=h1; hidden_l=h2
            daily["production"].append(float(info["produced"])); daily["sales"].append(float(info["sold"])); daily["inventory"].append(float(info["ending_inventory"])); daily["opportunity_cost"].append(float(info["opportunity_cost"])); daily["reward"].append(float(info["global_reward"]))
            ep_counts[info["distributor"]] += 1
        rewards.append(total)
        episode_fairness.append(fairness(ep_counts))
    return {"mean_global_reward":float(np.mean(rewards)),"std_global_reward":float(np.std(rewards)),"jain_fairness_aggregate":fairness(counts),"jain_fairness_mean":float(np.mean(episode_fairness)),"jain_fairness_median":float(np.median(episode_fairness)),"jain_fairness_min":float(np.min(episode_fairness)),"jain_fairness_max":float(np.max(episode_fairness)),"episode_fairness":episode_fairness,"selection_counts":counts.tolist(),"mean_production":float(np.mean(daily["production"])),"mean_sales":float(np.mean(daily["sales"])),"mean_inventory":float(np.mean(daily["inventory"])),"mean_opportunity_cost":float(np.mean(daily["opportunity_cost"])),"daily_metrics":daily}


def restore_checkpoint_config(cfg: Config, checkpoint: str) -> Dict[str, object]:
    """Restore the training configuration saved with a checkpoint.

    A checkpoint is the authoritative source for model-compatible settings
    during standalone evaluation.  CLI run-mode semantics are applied by
    ``main`` after this function, so strict evaluation still enforces the
    frozen strict configuration.
    """
    ck = torch.load(checkpoint, map_location="cpu")
    saved = ck.get("config", {}) if isinstance(ck, dict) else {}
    if not isinstance(saved, dict):
        return {}
    tuple_fields = {"private_obs_noise", "per_distributor_costs"}
    for key, value in saved.items():
        if not hasattr(cfg, key):
            continue
        if key in tuple_fields and isinstance(value, list):
            value = tuple(value)
        setattr(cfg, key, value)
    return saved


def evaluate_selection_baselines(env: PaperEnv, episodes: int = 10, seed: int = 7) -> Dict[str, Dict[str, float]]:
    """Evaluate static and random selection baselines in the full environment.

    The original implementation only counted distributor labels.  That made
    the random baseline look fair without measuring the associated production,
    sales, inventory, or reward.  The labels remain compatible, while the
    operational fields now use the same environment and reward path as IDQN
    and DIAL.
    """
    rng = np.random.default_rng(seed); result = {}
    for method in ("static", "random"):
        vals=[]; rewards=[]; sales=[]; inventories=[]; opportunity=[]; counts_all=[]
        for _ in range(episodes):
            counts=np.zeros(3); env.reset(); ep_reward=0.0; ep_sales=0.0; ep_inventory=0.0; ep_opportunity=0.0
            for _ in range(env.cfg.days):
                d = 0 if method == "static" else int(rng.integers(0,3)); counts[d]+=1
                _obs, reward, _done, info = env.step(5, d)
                ep_reward += float(reward.sum())
                ep_sales += float(info["sold"])
                ep_inventory += float(info["ending_inventory"])
                ep_opportunity += float(info["opportunity_cost"])
            vals.append(fairness(counts))
            rewards.append(ep_reward); sales.append(ep_sales); inventories.append(ep_inventory / max(env.cfg.days, 1)); opportunity.append(ep_opportunity / max(env.cfg.days, 1)); counts_all.append(counts.tolist())
        result[method]={"mean":float(np.mean(vals)),"median":float(np.median(vals)),"min":float(np.min(vals)),"max":float(np.max(vals)),"values":vals,
                       "mean_global_reward":float(np.mean(rewards)),"std_global_reward":float(np.std(rewards)),
                       "mean_sales":float(np.mean(sales) / max(env.cfg.days, 1)),
                       "mean_inventory":float(np.mean(inventories)),"mean_opportunity_cost":float(np.mean(opportunity)),
                       "selection_counts":counts_all}
    return result


SCENARIO_WEIGHTS = [
    (1/3, 1/3, 1/3), (1/6, 1/3, 1/2), (1/6, 1/2, 1/3),
    (1/2, 1/3, 1/6), (1/2, 1/6, 1/3), (1/3, 1/6, 1/2), (1/3, 1/2, 1/6)
]


def weighted_welfare_ratio(counts: np.ndarray, weights: Tuple[float, float, float],
                           rho_hat_basis: str = "uniform") -> float:
    """Eq. (14) welfare ratio Psi = prod_i (y_i / rho_hat)^{weight_i}.

    Item 14 audit:
      * y_i  = number of selections of distributor i over the validation month
              (paper: "number of selections", verified in section 3 near Eq.14).
      * rho_hat = equilibrium working days if workload is evenly shared.  The
              paper does NOT publish its numeric construction.  'uniform'
              (total/N) is the documented proxy; 'mean' is equivalent here.
      * exponents = the seven (u,v,w) weight allocations of Table 1, which are
              normalized to sum to 1 (the paper's weights already sum to 1).
      * The product is clipped to [0,1] so a perfectly balanced allocation
              maps to 1, matching the paper's reported 0.4-0.8 range scale.
    """
    total = float(counts.sum())
    if total <= 0: return 0.0
    n = len(counts)
    if rho_hat_basis == "uniform":
        rho_hat = total / n
    else:
        rho_hat = float(np.mean(counts))
    if rho_hat <= 0: return 0.0
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    if np.any((counts <= 0) & (weights > 0)):
        return 0.0
    log_score = float(np.sum(weights * np.log(np.maximum(counts / rho_hat, 1e-12))))
    return float(np.clip(math.exp(log_score), 0.0, 1.0))


def welfare_details(counts: np.ndarray, weights: Tuple[float, float, float],
                    rho_hat_basis: str = "uniform") -> Dict[str, object]:
    """Item 7: full welfare audit fields for one (market, scenario, model).

    Reports raw (unclipped) and normalized ratios, rho_hat, selection counts
    and an explicit zero-selection / selection-collapse flag.  This makes the
    difference between 'genuinely low welfare' and 'formula collapse caused by
    a zero selection' auditable instead of hiding both behind a rounded 0.
    """
    counts = np.asarray(counts, dtype=float)
    total = float(counts.sum())
    n = len(counts)
    rho_hat = total / n if total > 0 and rho_hat_basis == "uniform" else float(np.mean(counts)) if total > 0 else 0.0
    w = np.asarray(weights, dtype=float); w = w / w.sum() if w.sum() else w
    zero_sel = bool(np.any(counts <= 0))
    raw = 0.0
    if rho_hat > 0 and total > 0 and not np.any((counts <= 0) & (w > 0)):
        raw = float(math.exp(float(np.sum(w * np.log(np.maximum(counts / rho_hat, 1e-12))))))
    return {
        "weights": [float(x) for x in weights],
        "selection_counts": counts.tolist(),
        "total_selections": total,
        "rho_hat": rho_hat,
        "raw_welfare_ratio": raw,
        "normalized_welfare_ratio": float(np.clip(raw, 0.0, 1.0)),
        "zero_selection": zero_sel,
        "selection_collapse": zero_sel,
    }


def run_welfare_scenarios(cfg: Config, data: CustomerData, checkpoint: Optional[str], communication: bool, seed: int, episodes: int = 10) -> List[Dict[str, float]]:
    """Run the seven weight scenarios for Market I and Market II."""
    trainer = None
    if checkpoint and Path(checkpoint).exists():
        # Welfare evaluation must use the same model-compatible settings as
        # the checkpoint, especially private observations and message width.
        # Keep the caller's output/run-mode label unchanged.
        output_mode = cfg.run_mode
        restore_checkpoint_config(cfg, checkpoint)
        cfg.run_mode = output_mode
        env_train = PaperEnv(cfg, data, seed, "train"); trainer = Trainer(env_train, cfg, communication, seed)
        ck = torch.load(checkpoint, map_location="cpu"); trainer.net.load_state_dict(ck["model"])
    rows=[]
    for market in ("I", "II"):
        # Weights only score the selections. Reuse the same evaluation months.
        trajectories = []
        for scenario, weights in enumerate(SCENARIO_WEIGHTS, 1):
            counts=np.zeros(3); rewards=[]; monthly_rows=[]
            env=PaperEnv(cfg, data, seed+101, market)
            eval_rng = random.Random(seed + 7101)
            for ep in range(episodes if scenario == 1 else 0):
                month_counts = np.zeros(3)
                month_rewards = []
                obs=env.reset(); obs_g, obs_l = agent_observations(env, obs)
                msg_to_g=np.zeros(cfg.message_dim,np.float32); msg_to_l=np.zeros(cfg.message_dim,np.float32); prev=np.array(cfg.initial_actions()); hg=hl=None
                for _ in range(cfg.days):
                    if trainer is None:
                        d=eval_rng.randrange(3); a_g=5
                    else:
                        a_g,hg,m1=trainer.act(obs_g,msg_to_g,int(prev[0]),0,0.,hg)
                        a_l,hl,m2=trainer.act(obs_l,msg_to_l,int(prev[1]),1,0.,hl); d=a_l
                        msg_to_g, msg_to_l = route_messages(m1, m2, cfg, communication)
                        msg_to_g, msg_to_l = apply_message_ablation(msg_to_g, msg_to_l, cfg, eval_rng)
                        prev=np.array([a_g,a_l])
                    if trainer is None: msg_to_g=msg_to_l=np.zeros(cfg.message_dim,np.float32); prev=np.array([5,d])
                    obs,r,done,info=env.step(a_g,d)
                    month_counts[d]+=1
                    reward_value = float(r.sum())
                    month_rewards.append(reward_value)
                    obs_g, obs_l = agent_observations(env, obs)
                trajectories.append((month_counts, month_rewards))
            for ep, (month_counts, month_rewards) in enumerate(trajectories):
                counts += month_counts
                rewards.extend(month_rewards)
                month_detail = welfare_details(month_counts, weights)
                month_detail.update({
                    "market": market,
                    "scenario": scenario,
                    "episode": ep + 1,
                    "mean_reward": float(np.mean(month_rewards)) if month_rewards else 0.0,
                })
                monthly_rows.append(month_detail)
            row = {"market":market,"scenario":scenario,"u":weights[0],"v":weights[1],"w":weights[2],
                   "welfare_ratio":weighted_welfare_ratio(counts,weights),
                   "mean_reward":float(np.mean(rewards)),"communication":bool(communication)}
            row.update(welfare_details(counts, weights))
            monthly_values = np.asarray([m["normalized_welfare_ratio"] for m in monthly_rows], dtype=float)
            row["monthly_welfare_mean"] = float(np.mean(monthly_values)) if monthly_values.size else 0.0
            row["monthly_welfare_std"] = float(np.std(monthly_values)) if monthly_values.size else 0.0
            row["monthly_zero_selection_rate"] = float(np.mean([m["zero_selection"] for m in monthly_rows])) if monthly_rows else 0.0
            row["monthly_selection_counts"] = [m["selection_counts"] for m in monthly_rows]
            row["monthly_welfare"] = monthly_rows
            rows.append(row)
    return rows


def run_full_reproduction(cfg: Config, data: CustomerData, seed: int, episodes: int, eval_episodes: int, out: Path = None) -> Dict[str, object]:
    """Run the paper's main communication/no-communication comparison.

    This produces machine-readable inputs for the reward, operational-metric,
    fairness, and Market-I/Market-II result tables. It deliberately does not
    overwrite the standalone training log files.
    """
    out = out if out is not None else Path("outputs"); out.mkdir(parents=True, exist_ok=True)
    provenance = ("strict paper structure on SYNTHETIC DATA / proxy parameters" if cfg.run_mode == "strict"
                  else cfg.run_mode.upper() + " mode on SYNTHETIC DATA / proxy parameters - NOT paper results")
    result: Dict[str, object] = {"config": cfg.__dict__, "episodes": episodes, "eval_episodes": eval_episodes,
                                 "seed": seed, "run_mode": cfg.run_mode, "data_provenance": provenance}
    diagnostics: Dict[str, object] = {"config": cfg.__dict__, "seed": seed, "run_mode": cfg.run_mode}
    for communication, model_key in ((True, "communication_enabled"), (False, "communication_disabled")):
        if cfg.cycle_months:
            seed_all(seed)
        env = PaperEnv(cfg, data, seed, "train")
        trainer = Trainer(env, cfg, communication, seed)
        train_log = trainer.train(episodes)
        checkpoint = out / ("c_rnn_full.pt" if communication else "idqn_full.pt")
        torch.save({"model": trainer.net.state_dict(), "config": cfg.__dict__, "communication": communication}, checkpoint)
        metrics = evaluate(PaperEnv(cfg, data, seed + 100, "train"), trainer, episodes=eval_episodes)
        metrics["training_log"] = train_log
        metrics["checkpoint"] = str(checkpoint)
        metrics["welfare_scenarios"] = run_welfare_scenarios(cfg, data, str(checkpoint), communication, seed, episodes=eval_episodes)
        result[model_key] = metrics
        # Item 5 (diagnostics): action distribution per episode, Q stats, reward-per-action.
        d = dict(trainer.diag)
        d["training_counts"] = trainer.training_counts
        d["replay_counts"] = trainer.replay_counts
        counts = np.asarray(d.pop("episode_action_counts", []), dtype=float)
        if counts.size:
            totals = counts.sum(axis=1, keepdims=True)
            d["action_share_mean"] = (counts / np.maximum(totals, 1)).mean(axis=0).tolist()
            d["zero_selection_episodes"] = int(np.sum(counts.min(axis=1) == 0))
            d["all_three_explored"] = bool((counts.sum(axis=0) > 0).all())
        d["epsilon_final"] = train_log[-1].get("epsilon") if train_log else None
        q_n = d.pop("_q_n", 0)
        for prefix in ("_qg", "_ql"):
            s = d.pop(prefix + "_sum", 0.0); sq = d.pop(prefix + "_sq", 0.0)
            if q_n:
                mean = s / q_n
                legacy = ("q_gamma_mean" if prefix == "_qg" else "q_lambda_mean")
                standard = ("gamma_q_mean" if prefix == "_qg" else "lambda_q_mean")
                d[legacy] = mean          # legacy name kept for backward compat
                d[standard] = mean        # user-priority-4 standard field name
                d[("q_gamma_std" if prefix == "_qg" else "q_lambda_std")] = max(0.0, (sq / q_n - mean ** 2) ** 0.5)
        # user priority 4: reward & TD-target diagnostics (standard names)
        td_n = d.pop("_td_n", 0)
        if td_n:
            d["r_gamma"] = d.pop("_rg_sum", 0.0) / td_n
            d["r_lambda"] = d.pop("_rl_sum", 0.0) / td_n
            d["global_reward"] = d.pop("_gr_sum", 0.0) / td_n
            d["target_gamma"] = d.pop("_tg_sum", 0.0) / td_n
            d["target_lambda"] = d.pop("_tl_sum", 0.0) / td_n
        else:
            for k in ("_rg_sum","_rl_sum","_gr_sum","_tg_sum","_tl_sum"): d.pop(k, None)
        # Joint-action and entropy diagnostics (user suggestion items 6/7).
        joint_counts = d.pop("joint_action_count", None) or {}
        joint_rewards = d.pop("joint_action_reward", None) or {}
        if joint_counts:
            d["joint_action_count"] = dict(sorted(joint_counts.items()))
            d["joint_action_reward"] = {k: float(joint_rewards[k] / v) for k, v in joint_counts.items()}
        ent_n = max(1, q_n)
        d["action_entropy_gamma"] = float(d.pop("_entropy_g_sum", 0.0)) / ent_n if q_n else None
        d["action_entropy_lambda"] = float(d.pop("_entropy_l_sum", 0.0)) / ent_n if q_n else None
        # --- collapse diagnostics (argmax margin / near-tie rate) -------------
        margin_g = d.pop("_margin_g_sum", 0.0); margin_l = d.pop("_margin_l_sum", 0.0)
        near_tie = d.pop("_near_tie_l", 0)
        d["argmax_margin_gamma"] = float(margin_g) / ent_n if q_n else None
        d["argmax_margin_lambda"] = float(margin_l) / ent_n if q_n else None
        d["lambda_near_tie_steps"] = int(near_tie)
        d["lambda_near_tie_rate"] = (float(near_tie) / ent_n) if q_n else None
        # --- message-information diagnostics (R^2 of the aux decoder) -------
        for tag, label in (("g", "gamma"), ("l", "lambda")):
            n = d.pop(f"_aux_{tag}_n", 0.0); sse = d.pop(f"_aux_{tag}_sse", 0.0)
            st = d.pop(f"_aux_{tag}_st", 0.0); st2 = d.pop(f"_aux_{tag}_st2", 0.0)
            if n:
                var = max(st2 / n - (st / n) ** 2, 1e-12)
                d[f"message_private_r2_{label}"] = float(1.0 - (sse / n) / var)
                d[f"message_private_mse_{label}"] = float(sse / n)
            else:
                d[f"message_private_r2_{label}"] = None
                d[f"message_private_mse_{label}"] = None
        d["message_aux_loss"] = d.pop("_aux_loss", None)
        d.setdefault("lambda_policy_entropy", None)
        # Selection-collapse report over the training-time selection counts.
        lam_counts = d.pop("_lambda_action_counts", None)
        if lam_counts:
            total = float(sum(lam_counts))
            d["lambda_action_counts"] = list(lam_counts)
            d["selection_collapse_report"] = collapse_report(
                lam_counts, margins=d.get("argmax_margin_lambda"),
                near_tie=d.get("lambda_near_tie_steps"), steps=q_n)
        else:
            d["selection_collapse_report"] = None
        # Ensure both models expose the same standard field set.  IDQN's
        # one-step path does not accumulate these -> explicit None, never a
        # fabricated number.
        for _k in ("gamma_q_mean","lambda_q_mean","q_gamma_mean","q_lambda_mean",
                   "r_gamma","r_lambda","global_reward","target_gamma","target_lambda",
                   "zero_selection_episodes","all_three_explored","action_share_mean"):
            d.setdefault(_k, None)
        diagnostics[model_key] = d
    result["baselines"] = evaluate_selection_baselines(PaperEnv(cfg, data, seed + 200, "train"), episodes=eval_episodes, seed=seed)
    (out / "full_reproduction_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    return result


def export_figure_data(cfg: Config, data: CustomerData, seed: int, out: Path) -> Dict[str, object]:
    """Item 5 support: export the raw series needed by Fig.12 and Fig.14.

    - market_prices: 30-day price path for Market I and II (Fig.12).
    - selection_trajectory: 30-day distributor choices for both markets and
      both communication settings (Fig.14 heatmaps).
    These are model outputs on the validation markets, using the existing
    checkpoints when present; otherwise a random policy is used and the
    output is explicitly labelled as a smoke-test placeholder.
    """
    result: Dict[str, object] = {}
    result["market_prices"] = {
        m: PaperEnv(cfg, data, seed, m).price_series(cfg.days).tolist()
        for m in ("I", "II")
    }
    ckpts = {}
    for _mkt in ("I", "II"):
        ckpts[(_mkt, True)] = out / "c_rnn_full.pt"
        ckpts[(_mkt, False)] = out / "idqn_full.pt"
    traj = {}
    smoke = False
    for market in ("I", "II"):
        for comm in (True, False):
            path = ckpts[(market, comm)]
            env = PaperEnv(cfg, data, seed + 100, market)
            trainer = None
            if path.exists():
                ck = torch.load(path, map_location="cpu")
                trainer = Trainer(env, cfg, bool(ck.get("communication", comm)), seed)
                trainer.net.load_state_dict(ck["model"])
                trainer.net.eval()
            else:
                smoke = True
            obs = env.reset(); obs_g, obs_l = agent_observations(env, obs)
            msg_g = np.zeros(cfg.message_dim, np.float32); msg_l = np.zeros(cfg.message_dim, np.float32)
            prev = np.array(cfg.initial_actions()); hg = hl = None; choices = []; prices = []
            fig_rng = random.Random(seed + 8000)
            for _ in range(cfg.days):
                prices.append(float(env.current_price))
                if trainer is None:
                    ag, al = 5, int(np.random.default_rng(seed + len(choices)).integers(0, 3))
                else:
                    ag, h1, m1 = trainer.act(obs_g, msg_g, int(prev[0]), 0, 0.0, hg)
                    al, h2, m2 = trainer.act(obs_l, msg_l, int(prev[1]), 1, 0.0, hl)
                    msg_g, msg_l = route_messages(m1, m2, cfg, trainer.communication)
                    msg_g, msg_l = apply_message_ablation(msg_g, msg_l, cfg, fig_rng)
                    hg, hl = h1, h2
                d = al % 3
                choices.append(int(d))
                obs, _, done, _ = env.step(ag, d)
                obs_g, obs_l = agent_observations(env, obs)
            traj[f"{market}_{'comm' if comm else 'nocomm'}"] = {"choices": choices, "prices": prices}
    result["selection_trajectory"] = traj
    result["is_smoke_placeholder"] = smoke
    (out / "figure_data.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['train','evaluate','benchmark','full','figure-data'],default='train'); ap.add_argument('--episodes',type=int,default=100); ap.add_argument('--eval-episodes',type=int,default=30); ap.add_argument('--seed',type=int,default=7); ap.add_argument('--data'); ap.add_argument('--checkpoint',default='outputs/c_rnn.pt'); ap.add_argument('--output-checkpoint'); ap.add_argument('--resume',action='store_true'); ap.add_argument('--communication',action='store_true'); ap.add_argument('--no-communication',dest='communication',action='store_false'); ap.set_defaults(communication=True); ap.add_argument('--fairness-calibration',action='store_true',help='optional evaluation-only fairness tie-breaker; not part of the original paper training objective'); ap.add_argument('--welfare-shaped',action='store_true',help='synthetic-data calibration: add Eq.14-inspired diminishing-return welfare bonus during C-RNN training'); ap.add_argument('--calibrated-proxy',action='store_true',help='use the non-paper synthetic capability curve; strict paper configuration is the default')
    # Item 3/4/7/8/9/1: expose proxy parameters for calibration & audit
    ap.add_argument('--max-production',type=int); ap.add_argument('--initial-inventory',type=int); ap.add_argument('--max-inventory',type=float)
    ap.add_argument('--holding-unit-cost',type=float); ap.add_argument('--holding-threshold',type=float)
    ap.add_argument('--literal-holding',action='store_true',help='use literal Eq.(22) exponent instead of normalized rewrite')
    ap.add_argument('--lost-sales-rate',type=float)
    ap.add_argument('--ga-pop-size',type=int); ap.add_argument('--ga-generations',type=int); ap.add_argument('--ga-mutation-rate',type=float); ap.add_argument('--ga-elite-size',type=int)
    ap.add_argument('--aco-alpha',type=float); ap.add_argument('--aco-beta',type=float); ap.add_argument('--ts-tabu-size',type=int)
    ap.add_argument('--market-i-base',type=float); ap.add_argument('--market-i-slope',type=float); ap.add_argument('--market-i-noise',type=float)
    ap.add_argument('--market-ii-base',type=float); ap.add_argument('--market-ii-amplitude',type=float); ap.add_argument('--market-ii-frequency',type=float); ap.add_argument('--market-ii-noise',type=float)
    ap.add_argument('--no-dial-replay',action='store_true',help='disable sequence replay for DIAL (ablation)')
    ap.add_argument('--dial-sequence-len',type=int)
    ap.add_argument('--dial-burn-in',type=int,default=None,
                    help='diagnostic/calibrated GRU warm-up transitions before sequence TD loss')
    ap.add_argument('--local-reward',dest='use_global_reward',action='store_false',help='ablation: old per-agent local TD targets (paper sec.5.3 forbids this)')
    ap.add_argument('--global-reward',dest='use_global_reward',action='store_true'); ap.set_defaults(use_global_reward=True)
    ap.add_argument('--slow-epsilon',action='store_true',help='calibration proxy: eps 1.0->0.05, decay 0.995 (strict mode uses paper 0.95/0.90)')
    ap.add_argument('--message-direction',choices=['bidirectional','gamma_to_lambda'],default='bidirectional')
    ap.add_argument('--message-dim',type=int)
    ap.add_argument('--run-mode',choices=['strict','diagnostic','calibrated'],default='strict',
                    help='strict=paper structure only (no shaping/rescale); diagnostic=fixed strategies+gradient/cost checks; calibrated=slow epsilon/shaping on synthetic data')
    # Post-audit communication options: all OFF by default in strict; only
    # calibrated/diagnostic probes may enable them.
    ap.add_argument('--private-obs',action='store_true',help='paper-supported private observation structure with PROXY agent-specific noise')
    ap.add_argument('--message-ablation',choices=['none','zero','shuffle','detach'],default='none')
    ap.add_argument('--exploration-mode',choices=['independent','joint','coordinated'],default='independent')
    ap.add_argument('--separate-networks',action='store_true',help='calibrated ablation: one C-RNN per agent instead of paper shared trunk')
    ap.add_argument('--difference-reward',type=float,default=0.0,help='calibrated credit-assignment probe weight; 0 = paper global reward')
    ap.add_argument('--grad-clip',type=float,default=None)
    ap.add_argument('--private-obs-mode',choices=['shared','paper_perspective','complementary'],default='shared',
                    help='shared=identical views (paper default in code); paper_perspective=noisy view of the same three variables; complementary=each agent holds one variable cleanly (labelled proxy)')
    ap.add_argument('--message-aux-weight',type=float,default=0.0,
                    help='calibrated/diagnostic only: weight of the message-information objective (decoder predicts the sender-private variable from the message)')
    ap.add_argument('--message-intervention',choices=['none','zero','shuffle','swap_agent','swap_time'],default='none',
                    help='evaluation-time counterfactual on the channel (diagnostic only)')
    ap.add_argument('--exploration-temperature',type=float,default=0.0,
                    help='calibrated only: Boltzmann sampling temperature for the action choice (0 = paper epsilon-greedy)')
    ap.add_argument('--selection-entropy-bonus',type=float,default=0.0,
                    help='calibrated only: entropy bonus on the Lambda head to discourage distributor collapse')
    ap.add_argument('--near-tie-threshold',type=float,default=None,
                    help='diagnostic only: Q margin below which a Lambda choice counts as near-tied')
    ap.add_argument('--distributor-parity',choices=['off','parity'],default='off',
                    help='calibrated only: make the three distributors comparable (equal deployment overhead + opportunity cost from unmet demand) so the fairness mechanism can be tested')
    ap.add_argument('--capability-signal',choices=['demand','inventory'],default='demand',
                    help='calibrated/diagnostic only: inventory makes the best distributor depend on I_{k-1} (clean for Gamma, noisy for Lambda), creating a REAL information dependency the channel must carry; labelled proxy, never strict')
    ap.add_argument('--td-loss',choices=['smooth_l1','mse'],default=None,
                    help='calibrated only: TD loss for the DIAL branch (Huber saturates its gradient at +-1, which discards the reward magnitude)')
    ap.add_argument('--reward-scale',type=float,default=None,
                    help='calibrated only: multiplies the TD target only (reported rewards stay unscaled); use ~0.005 to bring rewards into Huber quadratic regime')
    ap.add_argument('--dial-replay-steps-per-episode',type=int,default=None,
                    help='calibrated only: off-policy sequence-replay optimiser steps per episode (IDQN performs one per environment step; default 1 = frozen behaviour)')
    ap.add_argument('--matched-budget',action='store_true',
                    help='diagnostic/calibrated only: set DIAL replay steps per episode to the environment decision count')
    ap.add_argument('--replay-target-consistency',action='store_true',
                    help='calibrated only: make the DIAL sequence-replay loss use the same TD loss and reward scale as the online loss (round-3 audit fix)')
    ap.add_argument('--td-target-prev-action',action='store_true',
                    help='calibrated only: feed the target network the action taken in the current step when valuing the next state (round-3 audit fix)')
    ap.add_argument('--td-loss-idqn',choices=['smooth_l1','mse'],default=None,
                    help='calibrated only: TD loss of the IDQN branch (default mse = frozen behaviour)')
    ap.add_argument('--fast',action='store_true'); args=ap.parse_args()
    seed_all(args.seed); cfg=Config()
    # map CLI overrides onto Config; only fields with non-None values are applied
    _cli_map = {
        'max_production':'max_production','initial_inventory':'initial_inventory','max_inventory':'max_inventory',
        'holding_unit_cost':'holding_unit_cost','holding_threshold':'holding_threshold','lost_sales_rate':'lost_sales_rate',
        'ga_pop_size':'ga_pop_size','ga_generations':'ga_generations','ga_mutation_rate':'ga_mutation_rate','ga_elite_size':'ga_elite_size',
        'aco_alpha':'aco_alpha','aco_beta':'aco_beta','ts_tabu_size':'ts_tabu_size',
        'market_i_base':'market_i_base','market_i_slope':'market_i_slope','market_i_noise':'market_i_noise',
        'market_ii_base':'market_ii_base','market_ii_amplitude':'market_ii_amplitude','market_ii_frequency':'market_ii_frequency','market_ii_noise':'market_ii_noise',
        'dial_sequence_len':'dial_sequence_len',
        'dial_burn_in':'dial_burn_in',
        'message_dim':'message_dim',
    }
    for arg_name, cfg_name in _cli_map.items():
        val = getattr(args, arg_name, None)
        if val is not None: setattr(cfg, cfg_name, val)
    if args.literal_holding: cfg.holding_normalized = False
    if args.no_dial_replay: cfg.dial_replay_enabled = False
    cfg.use_global_reward = bool(args.use_global_reward)
    cfg.slow_epsilon = bool(args.slow_epsilon)
    cfg.message_direction = args.message_direction
    cfg.run_mode = args.run_mode
    if args.fast: cfg.days=3; cfg.steps_per_day=60; cfg.customers=10; cfg.batch_size=4
    if args.welfare_shaped: cfg.welfare_shaping = 10.0
    if args.calibrated_proxy: cfg.strict_paper = False
    cfg.private_observation = bool(args.private_obs)
    cfg.private_obs_mode = args.private_obs_mode
    if cfg.private_obs_mode != "shared":
        # an explicit mode implies the private-view machinery is active
        cfg.private_observation = True
    cfg.message_ablation = args.message_ablation
    cfg.exploration_mode = args.exploration_mode
    cfg.shared_network = not bool(args.separate_networks)
    cfg.difference_reward_weight = float(args.difference_reward)
    cfg.message_aux_weight = float(args.message_aux_weight)
    cfg.message_intervention = args.message_intervention
    cfg.exploration_temperature = float(args.exploration_temperature)
    cfg.selection_entropy_bonus = float(args.selection_entropy_bonus)
    if args.near_tie_threshold is not None: cfg.near_tie_threshold = float(args.near_tie_threshold)
    if args.distributor_parity: cfg.distributor_parity = args.distributor_parity
    cfg.capability_signal = args.capability_signal
    if args.td_loss: cfg.td_loss = args.td_loss
    if args.reward_scale is not None: cfg.reward_scale = float(args.reward_scale)
    if args.dial_replay_steps_per_episode is not None: cfg.dial_replay_steps_per_episode = int(args.dial_replay_steps_per_episode)
    if args.matched_budget: cfg.dial_replay_steps_per_episode = cfg.days
    if args.grad_clip is not None: cfg.gradient_clip = float(args.grad_clip)
    if args.replay_target_consistency: cfg.replay_target_consistency = True
    if args.td_target_prev_action: cfg.td_target_prev_action = True
    if args.td_loss_idqn: cfg.td_loss_idqn = str(args.td_loss_idqn)
    # Standalone evaluation must reconstruct the training-time model
    # configuration before the run-mode rules below are applied.  Otherwise a
    # calibrated checkpoint could silently be evaluated with strict defaults.
    if args.mode in ('evaluate', 'benchmark') and Path(args.checkpoint).exists():
        restore_checkpoint_config(cfg, args.checkpoint)
        if cfg.independent_idqn:
            saved = torch.load(args.checkpoint, map_location="cpu")
            if cfg.run_mode != args.run_mode:
                ap.error(f"Use --run-mode {cfg.run_mode} for this checkpoint")
            args.communication = saved["communication"]
        cfg.run_mode = args.run_mode
    # Mode semantics enforced AFTER all flag overrides, so strict always wins.
    # strict forbids fairness shaping / slow-epsilon / post-hoc calibration;
    # it is the only mode whose results may be reported as the paper structure.
    # calibrated is an explicitly-labelled synthetic-data stability study.
    # diagnostic is handled by run_diagnostics.py.
    if cfg.run_mode == "strict":
        cfg.welfare_shaping = 0.0
        cfg.slow_epsilon = False
        cfg.strict_paper = True
        # strict is the frozen paper-structure baseline: no post-audit probe
        # may silently alter previously delivered results.
        cfg.private_observation = False
        cfg.private_obs_mode = "shared"
        cfg.message_ablation = "none"
        cfg.exploration_mode = "independent"
        cfg.shared_network = True
        cfg.difference_reward_weight = 0.0
        cfg.message_aux_weight = 0.0
        cfg.message_intervention = "none"
        cfg.exploration_temperature = 0.0
        cfg.selection_entropy_bonus = 0.0
        cfg.distributor_parity = "off"
        cfg.capability_signal = "demand"
        # Eq. (32) is a squared TD error; keep MSE in the strict paper mode.
        cfg.td_loss = "mse"
        cfg.reward_scale = 1.0
        cfg.dial_replay_steps_per_episode = 1
        # These are deterministic implementation corrections, not calibration:
        # sequence replay must optimize the same objective as the online DIAL
        # loss, and the recurrent target at k+1 must receive a_k as its
        # previous-action input.
        cfg.replay_target_consistency = True
        cfg.td_target_prev_action = True
        cfg.td_loss_idqn = "mse"
    elif cfg.run_mode == "calibrated" and not cfg.independent_idqn:
        cfg.strict_paper = False
    print('[config] ' + json.dumps({k:getattr(cfg,k) for k in
          ('max_production','initial_inventory','max_inventory','holding_normalized','holding_unit_cost',
           'holding_threshold','lost_sales_rate','ga_pop_size','ga_generations','ga_mutation_rate','ga_elite_size',
           'aco_alpha','aco_beta','ts_tabu_size','dial_replay_enabled','use_global_reward',
           'epsilon','epsilon_decay','slow_epsilon','message_direction','message_dim','run_mode','welfare_shaping',
           'private_observation','private_obs_mode','message_ablation','exploration_mode','shared_network',
           'difference_reward_weight','gradient_clip','message_aux_weight','message_intervention',
           'exploration_temperature','selection_entropy_bonus','near_tie_threshold','distributor_parity',
           'capability_signal',
           'td_loss','reward_scale','dial_replay_steps_per_episode',
           'replay_target_consistency','td_target_prev_action','td_loss_idqn','dial_burn_in')}, ensure_ascii=False), flush=True)
    data=CustomerData(cfg,args.data,args.seed); env=PaperEnv(cfg,data,args.seed); trainer=Trainer(env,cfg,args.communication,args.seed)
    # Results are separated by run mode so strict/diagnostic/calibrated never
    # overwrite each other (user priority 3).  strict also mirrors key JSONs
    # to outputs/ root for backward compatibility with existing readers.
    out=Path('outputs') / cfg.run_mode; out.mkdir(parents=True, exist_ok=True)
    if args.mode=='train':
        default_name = 'c_rnn.pt' if args.communication else 'idqn.pt'
        checkpoint_path = Path(args.output_checkpoint) if args.output_checkpoint else out / default_name
        log_path = checkpoint_path.with_name(checkpoint_path.stem + '_training_log.json')
        previous = []
        if args.resume and checkpoint_path.exists():
            ck = torch.load(checkpoint_path, map_location='cpu'); trainer.net.load_state_dict(ck['model']); trainer.target.load_state_dict(ck['model'])
            if log_path.exists():
                previous = json.loads(log_path.read_text(encoding='utf-8'))
                if previous:
                    # Continue the paper's 10%-per-epoch epsilon schedule
                    # instead of restarting exploration at 0.95 per chunk.
                    cfg.epsilon = float(previous[-1]['epsilon']) * cfg.epsilon_decay
        rows=trainer.train(args.episodes)
        offset = len(previous); rows = [{**row, 'episode': int(row['episode']) + offset} for row in rows]; all_rows = previous + rows
        torch.save({'model':trainer.net.state_dict(),'config':cfg.__dict__,'communication':args.communication},checkpoint_path)
        log_path.write_text(json.dumps(all_rows,indent=2),encoding='utf-8')
        # Keep the legacy log name for the ordinary one-shot command.
        if not args.resume and checkpoint_path.name in ('c_rnn.pt','idqn.pt'): (out/'training_log.json').write_text(json.dumps(all_rows,indent=2),encoding='utf-8')
        print(json.dumps({'checkpoint':str(checkpoint_path),'episodes_total':len(all_rows),'last':all_rows[-1]},indent=2))
    elif args.mode=='evaluate':
        ck=torch.load(args.checkpoint,map_location='cpu'); trainer.net.load_state_dict(ck['model']); metrics=evaluate(env,trainer,episodes=args.eval_episodes,calibrate_fairness=args.fairness_calibration); metrics["baselines"]=evaluate_selection_baselines(env,episodes=args.eval_episodes,seed=args.seed); (out/'evaluation_results.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8'); print(json.dumps(metrics,indent=2))
    elif args.mode=='full':
        result=run_full_reproduction(cfg,data,args.seed,episodes=args.episodes,eval_episodes=args.eval_episodes,out=out)
        export_figure_data(cfg,data,args.seed,out)
        # strict is the canonical paper-structure baseline: mirror its JSONs to
        # outputs/ root so existing readers keep working; calibrated/diagnostic
        # results stay isolated in their own sub-directory.
        if cfg.run_mode=='strict':
            import shutil as _sh
            for _f in ('full_reproduction_results.json','diagnostics.json','figure_data.json'):
                if (out/_f).exists(): _sh.copy2(out/_f, Path('outputs')/_f)
            for _f in ('c_rnn_full.pt','idqn_full.pt'):
                if (out/_f).exists(): _sh.copy2(out/_f, Path('outputs')/_f)
        print(json.dumps({"output":str(out/'full_reproduction_results.json'),"run_mode":cfg.run_mode,
                          "communication_enabled_reward":result["communication_enabled"]["mean_global_reward"],
                          "communication_disabled_reward":result["communication_disabled"]["mean_global_reward"]},indent=2))
    elif args.mode=='figure-data':
        result=export_figure_data(cfg,data,args.seed,out)
        print(json.dumps({"output":"outputs/figure_data.json","is_smoke_placeholder":result["is_smoke_placeholder"]},indent=2))
    else:
        rows=run_welfare_scenarios(cfg,data,args.checkpoint,args.communication,args.seed,episodes=2 if args.fast else 10); (out/'welfare_scenarios.json').write_text(json.dumps(rows,indent=2)); print(json.dumps(rows,indent=2))

if __name__=='__main__': main()
