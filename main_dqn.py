"""
main_dqn.py — Training entry point for the DQN agent with SALE encoder and
EC (Experience Correction) on discrete-action environments (Atari ALE,
Procgen, JoinGym).

Usage examples
--------------
# Online training with EC on Atari Asteroids
python main_dqn.py --policy DQN_MC_SALE \\
                   --env ALE/Asteroids-v5 --N 2

# Offline training on Atari Asteroids (Minari dataset)
python main_dqn.py --policy DQN_MC_SALE_BC \\
                   --env ale_asteroids --offline 1

Hyperparameter summary
----------------------
- ``--policy``       : underscore-separated tags (e.g. "DQN_MC_SALE").
- ``--offline``      : 0 = online, 1 = Minari offline.
- ``--env``          : Gymnasium / ALE environment name.
- ``--interval``     : Steps between EC select/fit cycles.
- ``--k``            : Suspect transitions selected per EC cycle.
- ``--k_NN``         : Neighbourhood size for EC reward correction.
- ``--lmbda``        : Shrinkage weight λ for the EC reward blend.
- ``--N``            : Ensemble size (number of Q-heads).
"""

import argparse
import os
import random
import time

import torch
import gym
import procgen  # noqa: F401 — registers Procgen environments with Gym

from dqn import Agent
from helpers import PreprocessFrame, make_env


# ---------------------------------------------------------------------------
# Offline training loop
# ---------------------------------------------------------------------------

def train_offline(agent, env_eval, args):
    """Train the DQN agent on a static Minari offline dataset.

    Loads the dataset once into ``agent.memory``, then alternates evaluation
    and optimisation steps until ``args.max_timesteps`` is reached.

    Parameters
    ----------
    agent:
        Initialised ``dqn.Agent`` with the dataset loaded via
        ``agent.memory.load_D4RL``.
    env_eval:
        Evaluation environment.
    args:
        Parsed command-line arguments.
    """
    scores, times       = [], []
    biases, variances   = [], []
    bias_stds, stds     = [], []
    policy_best         = []

    agent.memory.load_D4RL(args.dataset, agent.preprocessor)

    while agent.t < args.max_timesteps:
        if agent.t % args.eval_freq == 0:
            evaluate(args, env_eval, agent, scores, biases, variances, bias_stds, stds, times, policy_best)

        agent.t += 1
        agent.optimize_model()

        # Soft target-network update: θ' ← τ θ + (1 - τ) θ'
        target_sd = agent.target_net.state_dict()
        policy_sd = agent.policy_net.state_dict()
        for key in policy_sd:
            target_sd[key] = policy_sd[key] * args.tau + target_sd[key] * (1 - args.tau)
        agent.target_net.load_state_dict(target_sd)


# ---------------------------------------------------------------------------
# Online training loop
# ---------------------------------------------------------------------------

def train_online(agent, env, env_eval, args):
    """Train the DQN agent online via epsilon-greedy exploration.

    Interacts with the environment episode by episode, stores transitions in
    the replay buffer, and calls ``agent.optimize_model()`` every step once
    ``args.timesteps_before_training`` steps have elapsed.

    Parameters
    ----------
    agent:
        Initialised ``dqn.Agent``.
    env:
        Training environment.
    env_eval:
        Evaluation environment (may differ in render mode).
    args:
        Parsed command-line arguments.
    """
    scores, times             = [], []
    target_bias_avgs          = []
    target_bias_stds          = []
    state_stds, biases        = [], []
    variances, bias_stds      = [], []
    steps_tot, stds           = [], []
    policy_best               = []

    while agent.t < args.max_timesteps:
        # ------------------------------------------------------------------
        # Episode initialisation
        # ------------------------------------------------------------------
        if "ALE" in args.env:
            state, _ = env.reset()
            state    = preprocessor.reset(state)
        else:
            state = env.reset()
            state = preprocessor.reset(state)

        state      = torch.tensor(state, dtype=torch.float32, device=args.device).unsqueeze(0)
        ep_finished = False
        trunc       = False
        returns     = []

        # ------------------------------------------------------------------
        # Episode loop
        # ------------------------------------------------------------------
        while not ep_finished:
            if agent.t % args.eval_freq == 0:
                evaluate(args, env_eval, agent,
                         scores, target_bias_avgs, target_bias_stds, state_stds,
                         biases, variances, bias_stds, steps_tot, stds, times, policy_best)

            agent.t += 1
            action  = agent.select_action(state)

            if "ALE" in args.env:
                observation, reward, done, trunc, _ = env.step(action.item())
                observation = agent.preprocessor.step(observation)
            else:
                observation, reward, done, _ = env.step(action.item())
                observation = agent.preprocessor.step(observation)

            reward     = torch.tensor([reward], dtype=torch.float32, device=args.device)
            ep_finished = done or trunc
            returns.append(reward)

            # Terminal states have no valid next observation
            if done:
                next_state = torch.zeros(state.shape, dtype=torch.float32, device=args.device)
            else:
                next_state = torch.tensor(observation, dtype=torch.float32, device=args.device).unsqueeze(0)

            agent.memory.push(state, action, next_state, reward, reward, 0, torch.tensor(done))
            state = next_state

            if agent.t >= args.timesteps_before_training:
                agent.optimize_model()

            if agent.t == args.max_timesteps:
                break

            # Soft target-network update: θ' ← τ θ + (1 - τ) θ'
            target_sd = agent.target_net.state_dict()
            policy_sd = agent.policy_net.state_dict()
            for key in policy_sd:
                target_sd[key] = policy_sd[key] * args.tau + target_sd[key] * (1 - args.tau)
                # Track absolute weight-bias for analysis
                agent.target_biases.append(
                    (policy_sd[key] - target_sd[key]).abs().flatten().mean()
                )
            agent.target_net.load_state_dict(target_sd)

            # Sync fixed encoder (SALE) with the latest encoder snapshot
            if "SALE" in agent.args.policy or "MC" in agent.args.policy:
                agent.fixed_encoder_target.load_state_dict(agent.fixed_encoder.state_dict())
                agent.fixed_encoder.load_state_dict(agent.encoder.state_dict())


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(args, env, agent,
             scores, target_bias_avgs, target_bias_stds, state_stds,
             biases, variances, bias_stds, steps_tot, stds, times, policy_best):
    """Evaluate the agent over ``args.eval_eps`` episodes and log results.

    Parameters
    ----------
    args:
        Parsed command-line arguments.
    env:
        Evaluation environment.
    agent:
        ``dqn.Agent`` to evaluate.
    scores, target_bias_avgs, …:
        Running lists updated in-place for plotting.
    policy_best:
        List storing the action sequence of the highest-scoring episode.
    """
    discounteds, qs = [], []
    step_tot        = 0

    for idx in range(args.eval_eps):
        if "ALE" in args.env:
            state, _ = env.reset()
            state    = preprocessor.reset(state)
        else:
            state = env.reset()
            state = preprocessor.reset(state)

        state = torch.tensor(state, dtype=torch.float32, device=args.device).unsqueeze(0)

        # Initial Q-value estimate (for bias tracking)
        with torch.no_grad():
            zs_target = agent.fixed_encoder_target.zs(state)
            q = (agent.target_net(state, zs_target)
                 .amax(-1).squeeze(-1).clone().detach()
                 .to(agent.args.device, dtype=torch.float32))
            qs.append(q)

        step = 0
        if idx == 0:
            policy = []

        rewards     = 0
        ep_finished = False
        trunc       = False

        while not ep_finished:
            action = agent.select_action(state, q_idx=random.randint(0, args.N - 1))
            if idx == 0:
                policy.append(action)

            if "ALE" in args.env:
                observation, reward, done, trunc, _ = env.step(action.item())
                observation = preprocessor.step(observation)
            else:
                observation, reward, done, _ = env.step(action.item())
                observation = preprocessor.step(observation)

            state = torch.tensor(observation, dtype=torch.float32, device=args.device).unsqueeze(0)

            rewards    += reward * agent.args.discount ** step
            step       += 1
            ep_finished = done or trunc

        discounteds.append(rewards)
        step_tot += step

    # ------------------------------------------------------------------
    # Compute and log metrics
    # ------------------------------------------------------------------
    rewards_avg      = torch.tensor(discounteds).mean()
    time_tot         = (time.time() - args.time_start) / 60

    target_bias_avg  = torch.tensor(agent.target_biases).mean()
    target_bias_std  = torch.tensor(agent.target_biases).std()
    agent.target_biases = []

    state_std = (
        agent.memory.state[agent.memory.size - args.eval_freq:agent.memory.size].std()
        / agent.memory.state[agent.memory.size - args.eval_freq:agent.memory.size].mean()
    ).item()

    qs_avg   = torch.tensor(qs).mean()
    bias     = torch.tensor(rewards_avg - qs_avg).abs().item()
    variance = torch.tensor(discounteds).std()
    bias_std = (torch.tensor(discounteds) - torch.tensor(qs)).abs().std().item()
    std      = (agent.memory.reward[:agent.memory.size].std()
                / agent.memory.reward[:agent.memory.size].mean()).item()
    step_tot /= args.eval_eps
    epsilon   = agent.get_epsilon()

    scores.append(rewards_avg)
    times.append(time_tot)
    target_bias_avgs.append(target_bias_avg)
    target_bias_stds.append(target_bias_std)
    state_stds.append(state_std)
    variances.append(variance)
    stds.append(std)
    biases.append(bias)
    bias_stds.append(bias_std)
    steps_tot.append(step_tot)

    if rewards_avg == max(scores):
        policy_best = policy

    with open(f"./results/Corrector/{args.env}/{args.file_name}", "w") as file:
        file.write(
            f"{scores}\n{times}\n{target_bias_avgs}\n{target_bias_stds}\n"
            f"{state_stds}\n{biases}\n{variances}\n{bias_stds}\n"
            f"{steps_tot}\n{stds}\n{policy_best}"
        )

    print(
        f"Steps: {agent.t:,.1f}\tTime: {time_tot:,.1f}\tScore: {rewards_avg:,.3f}\t"
        f"Avg(Target bias): {target_bias_avg:,.5f}\tStd(Target bias): {target_bias_std:,.5f}\t"
        f"Std(State): {state_std:,.5f}\tStd(R): {std:,.2f}\t"
        f"Bias: {bias:,.2f}\tVariance: {variance:,.2f}\tBias Std: {bias_std:,.2f}\t"
        f"Avg[h]: {step_tot:,.2f}\t"
        f"Conscious: {agent.memory.size:,.0f}\t"
        f"Unconscious: {agent.unconscious_memory.size:,.0f}\t"
        f"Epsilon: {epsilon:,.2f}"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Train a DQN agent (with optional SALE / EC) on "
                    "Atari ALE, Procgen, or JoinGym."
    )

    # Algorithm
    parser.add_argument("--policy", default="DQN", type=str,
                        help="Underscore-separated policy tags (e.g. DQN_MC_SALE).")
    parser.add_argument("--N", default=1, type=int, help="Ensemble size.")

    # Offline
    parser.add_argument("--alpha_cql", default=0.01, type=float)

    # EC hyperparameters
    parser.add_argument("--interval", default=1_000, type=int,
                        help="Steps between EC select/fit cycles.")
    parser.add_argument("--k",        default=1,     type=int,
                        help="Suspect transitions selected per cycle.")
    parser.add_argument("--k_NN",     default=10,    type=int,
                        help="Neighbourhood size for EC correction.")
    parser.add_argument("--lmbda",    default=1,   type=float,
                        help="EC reward shrinkage weight λ.")

    # Architecture
    parser.add_argument("--hdim",       default=256,  type=int)
    parser.add_argument("--zs_dim",     default=256,  type=int)
    parser.add_argument("--encoder_lr", default=3e-4, type=float)

    # Offline / environment
    parser.add_argument("--offline", default=0, type=int,
                        help="0 = online; 1 = Minari offline.")
    parser.add_argument("--env", default="join_left", type=str,
                        help="Gym environment name.")
    parser.add_argument("--disable_cp",  default=1, type=int)
    parser.add_argument("--q_directory", default="job", type=str)

    parser.add_argument("--seed", default=0, type=int)

    # Evaluation
    parser.add_argument("--max_timesteps",           default=int(1e6), type=int)
    parser.add_argument("--timesteps_before_training", default=1_000,  type=int)
    parser.add_argument("--eval_freq",               default=5_000,    type=int)
    parser.add_argument("--eval_eps",                default=10,       type=int)

    # Replay
    parser.add_argument("--replay_size", default=int(1e6), type=int)
    parser.add_argument("--batch_size",  default=256,      type=int)

    # RL
    parser.add_argument("--discount", default=0.99, type=float)

    # PER / PSER
    parser.add_argument("--alpha",       default=0.4, type=float)
    parser.add_argument("--trace_decay", default=0.5, type=float)
    parser.add_argument("--W",           default=5,   type=int)
    parser.add_argument("--rho",         default=0.7, type=float)

    # Epsilon-greedy schedule
    parser.add_argument("--eps_start", default=0.9,    type=float)
    parser.add_argument("--eps_end",   default=0.05,   type=float)
    parser.add_argument("--eps_decay", default=int(1e6), type=int)

    # Target network
    parser.add_argument("--tau", default=5e-3, type=float,
                        help="Soft update coefficient for target network.")

    # Optimiser
    parser.add_argument("--lr", default=3e-4, type=float)

    args = parser.parse_args()

    args.file_name = f"{args.policy}_{args.seed}"
    args.device    = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )

    os.makedirs(f"{os.getcwd()}/results/Corrector/{args.env}", exist_ok=True)

    # ------------------------------------------------------------------
    # Offline dataset loading (Minari)
    # ------------------------------------------------------------------
    if args.offline == 1:
        import minari
        args.dataset = minari.load_dataset(f"atari/{args.env[3:-3].lower()}/expert-v0")

    # ------------------------------------------------------------------
    # Environment setup
    # ------------------------------------------------------------------
    if "ALE" in args.env:
        import gymnasium as gym
        import ale_py
        gym.register_envs(ale_py)
        env      = gym.make(args.env, render_mode="rgb_array")
        env_eval = gym.make(args.env, render_mode="rgb_array")
    else:
        env      = gym.make(args.env, render_mode="rgb_array")
        env_eval = gym.make(args.env, render_mode="rgb_array")

    preprocessor = PreprocessFrame()
    state        = env.reset()

    if "ALE" in args.env:
        state = state[0]
        state = preprocessor.reset(state)
        args.n_actions = env.action_space.n
    else:
        state = preprocessor.reset(state)
        args.n_actions = env.action_space.n

    args.state_shape  = state.shape
    args.action_shape = (1,)

    print("---------------------------------------")
    print(
        f"Policy: {args.policy}, N: {args.N}, "
        f"State: {args.state_shape}, Actions: {args.n_actions}, Seed: {args.seed}, "
        f"Interval: {args.interval:,}, K: {args.k}, kNN: {args.k_NN}, "
        f"λ: {args.lmbda:.2f}, Device: {args.device}"
    )
    print("---------------------------------------")

    torch.manual_seed(args.seed)
    agent = Agent(args, env, preprocessor)
    args.time_start = time.time()

    if args.offline == 1:
        train_offline(agent, env_eval, args)
    else:
        train_online(agent, env, env_eval, args)
