import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import buffer

from dataclasses import dataclass
from typing import Callable
from torch.distributions import Normal

@dataclass
class Hyperparameters:
    # Generic
    batch_size: int = 256
    buffer_size: int = 1e6
    target_update_rate: int = 250

    # TD3
    target_policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_freq: int = 2

    # SAC
    LOG_SIG_MAX: float = 2
    LOG_SIG_MIN: float = -20
    ACTION_BOUND_EPSILON: float = 1E-6
    alpha_sac: float = .01

    # LAP
    alpha: float = 0.4
    min_priority: float = 1

    # TD3+BC
    lmbda: float = 0.1

    # BCPO
    alpha_bcpo: float = .4

    # Encoder Model
    zs_dim: int = 256
    enc_hdim: int = 256
    enc_activ: Callable = F.elu
    encoder_lr: float = 3e-4

    # CQL
    alpha_cql: float = 5 # old: .01
    cql_n_actions: int = 10
    cql_temp: float = 1

    # Critic Model
    critic_hdim: int = 256
    critic_activ: Callable = F.elu
    critic_lr: float = 3e-4

    # Actor Model
    actor_hdim: int = 256
    actor_activ: Callable = F.relu
    actor_lr: float = 3e-4

# Layer normalization.
def AvgL1Norm(x, eps=1e-8):
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)

# Huber.
def LAP_huber(x, min_priority=1):
    return torch.where(x < min_priority, 0.5 * x.pow(2), min_priority * x).sum(1).mean()

# Encoder.
class Encoder(nn.Module):
    def __init__(self, state_dim, action_dim, args, zs_dim=256, hdim=256, activ=F.elu):
        super(Encoder, self).__init__()

        self.activ = activ

        # state encoder
        self.zs1 = nn.Linear(state_dim, hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)

        # state-action encoder
        self.zsa1 = nn.Linear(zs_dim + action_dim, hdim)
        self.zsa2 = nn.Linear(hdim, hdim)
        self.zsa3 = nn.Linear(hdim, zs_dim)

        self.args = args

    def zs(self, state):
        # Fully connected.
        zs = self.activ(self.zs1(state))
        zs = self.activ(self.zs2(zs))

        # Normalization.
        zs = AvgL1Norm(self.zs3(zs))

        return zs

    def zsa(self, zs, action):
        # Fully connected.
        zsa = self.activ(self.zsa1(torch.cat([zs, action], 1)))
        zsa = self.activ(self.zsa2(zsa))
        zsa = self.zsa3(zsa)

        return zsa

# Actor.
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, args, LOG_SIG_MIN, LOG_SIG_MAX, ACTION_BOUND_EPSILON, zs_dim=256, hdim=256, activ=F.relu):
        super(Actor, self).__init__()

        self.activ = activ

        # Noisy linear.
        self.l0 = nn.Linear(state_dim, hdim)
        self.l1 = nn.Linear(zs_dim + hdim, hdim)
        self.l2 = nn.Linear(hdim, hdim)
        self.l3 = nn.Linear(hdim, action_dim)

        self.log_std = nn.Linear(hdim, action_dim)

        # SAC
        self.LOG_SIG_MIN = LOG_SIG_MIN
        self.LOG_SIG_MAX = LOG_SIG_MAX
        self.ACTION_BOUND_EPSILON = ACTION_BOUND_EPSILON

        self.args = args

    def forward(self, state, zs, deterministic=False, return_log_prob=True):
        # Normalization.
        a = AvgL1Norm(self.l0(state))

        # SALE
        a = torch.cat([a, zs], 1)

        # Fully connected.
        a = self.activ(self.l1(a))
        a = self.activ(self.l2(a))

        # Log prob.
        mean = self.l3(a)

        log_std = self.log_std(a)
        log_std = torch.clamp(log_std, self.LOG_SIG_MIN, self.LOG_SIG_MAX)
        std = torch.exp(log_std)

        normal = Normal(mean, std)

        if deterministic:
            pre_tanh_value = mean
            action = torch.tanh(mean)
        else:
            pre_tanh_value = normal.rsample()
            action = torch.tanh(pre_tanh_value)

        if return_log_prob:
            log_prob = normal.log_prob(pre_tanh_value)
            log_prob = log_prob.mean(1, keepdim=True)
        else:
            log_prob = None

        return action, log_prob

# Critic.
class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, args, zs_dim=256, hdim=256, activ=F.elu):
        super(Critic, self).__init__()

        self.activ = activ

        # Fully connected.
        self.q0 = nn.ParameterList([nn.Linear(state_dim + action_dim, hdim) for _ in range(args.N)])
        self.q1 = nn.ParameterList([nn.Linear(hdim + 2 * zs_dim, hdim) for _ in range(args.N)])
        self.q2 = nn.ParameterList([nn.Linear(hdim, hdim) for _ in range(args.N)])
        self.q3 = nn.ParameterList([nn.Linear(hdim, 1) for _ in range(args.N)])

        self.args = args

    def forward(self, state, action, zsa, zs):
        sa = torch.cat([state, action], 1)
        embeddings = torch.cat([zsa, zs], 1)

        q_values = []

        # Ensemble.
        for i in range(self.args.N):
            # Normalization.
            q = AvgL1Norm(self.q0[i](sa))

            # SALE
            q = torch.cat([q, embeddings], 1)

            # Fully connected.
            q = self.activ(self.q1[i](q))
            q = self.activ(self.q2[i](q))
            q = self.q3[i](q)

            q_values.append(q)

        return torch.cat([q_value for q_value in q_values], 1)

class Agent(object):
    def __init__(self, state_dim, action_dim, max_action, args, hp=Hyperparameters()):
        # Changing hyperparameters example: hp=Hyperparameters(batch_size=128)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hp = hp
        self.args = args

        # Environment.
        self.max_action = max_action
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.args.device = self.device

        self.init()

    def init(self):
        self.actor = Actor(self.state_dim, self.action_dim, self.args, self.hp.LOG_SIG_MIN, self.hp.LOG_SIG_MAX, self.hp.ACTION_BOUND_EPSILON,
                           self.hp.zs_dim, self.hp.actor_hdim, self.hp.actor_activ).to(self.device)
        self.critic = Critic(self.state_dim, self.action_dim, self.args, self.hp.zs_dim, self.hp.critic_hdim, self.hp.critic_activ).to(self.device)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.hp.actor_lr)
        self.actor_target = copy.deepcopy(self.actor)
        self.checkpoint_actor = copy.deepcopy(self.actor)

        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.hp.critic_lr)
        self.critic_target = copy.deepcopy(self.critic)

        # Encoder
        self.encoder = Encoder(self.state_dim, self.action_dim, self.args, self.hp.zs_dim, self.hp.enc_hdim,
                               self.hp.enc_activ).to(self.device)
        self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=self.hp.encoder_lr)
        self.fixed_encoder = copy.deepcopy(self.encoder)
        self.fixed_encoder_target = copy.deepcopy(self.encoder)
        self.checkpoint_encoder = copy.deepcopy(self.encoder)

        # Experience Replay
        self.conscious_replay = buffer.LAP(self.state_dim, self.action_dim, self.hp.zs_dim, self.device, self.args, self.args.buffer_size,
                                           self.hp.batch_size, self.max_action, normalize_actions=True,
										   prioritized="MC" in self.args.policy or "PER" in self.args.policy or "PSER" in self.args.policy or "RELO" in self.args.policy
                                           or "LABER" in self.args.policy)
        self.unconscious_replay = buffer.LAP(self.state_dim, self.action_dim, self.hp.zs_dim, self.device, self.args, self.args.buffer_size,
                                             self.hp.batch_size, self.max_action, normalize_actions=True,
											 prioritized="MC" in self.args.policy or "PER" in self.args.policy or "PSER" in self.args.policy or "RELO" in self.args.policy
                                             or "LABER" in self.args.policy)

        if "CQL" in self.args.policy:
            self.cql_alpha = torch.tensor(1.0, requires_grad=True, device=self.device)
            self.cql_alpha_optimizer = torch.optim.Adam([self.cql_alpha], lr=1e-4)

        self.training_steps = 0
        self.t = 0

        # Checkpointing tracked values
        self.eps_since_update = 0
        self.timesteps_since_update = 0
        self.max_eps_before_update = 1
        self.min_return = 1e8
        self.best_min_return = -1e8

        # Value clipping tracked values
        self.max = -1e8
        self.min = 1e8
        self.max_target = 0
        self.min_target = 0

        # BC, SALE, and ReLO losses
        self.bc_loss = 0
        self.sale_loss = 0
        self.relo_loss = 0

        # reinforce
        self.loss_tot = 0

    def compute_cql_loss(self, state, action, next_state):
        batch_size = state.shape[0]
        action_dim = action.shape[-1]

        # --- Sample actions (no gradients needed for the action tensors themselves) ---
        with torch.no_grad():
            # 1. Random uniform actions
            random_actions = torch.FloatTensor(
                batch_size, self.hp.cql_n_actions, action_dim
            ).uniform_(-1, 1).to(state.device)

            # 2. Current-policy actions for this state
            fixed_zs = self.fixed_encoder.zs(state.unsqueeze(1).repeat(1, self.hp.cql_n_actions, 1).reshape(-1, state.shape[-1]))
            current_actions, current_log_pis = self.actor(
                state.unsqueeze(1).repeat(1, self.hp.cql_n_actions, 1).reshape(-1, state.shape[-1]),
                fixed_zs
            )
            current_actions = current_actions.reshape(batch_size, self.hp.cql_n_actions, action_dim)
            current_log_pis = current_log_pis.reshape(batch_size, self.hp.cql_n_actions)
            current_log_pis = current_log_pis.unsqueeze(-1)
            current_log_pis = current_log_pis.expand(batch_size, self.hp.cql_n_actions, self.args.N)

            # 3. Current-policy actions for next_state
            fixed_zs_next = self.fixed_encoder.zs(next_state.unsqueeze(1).repeat(1, self.hp.cql_n_actions, 1).reshape(-1, state.shape[-1]))
            next_actions, next_log_pis = self.actor(
                next_state.unsqueeze(1).repeat(1, self.hp.cql_n_actions, 1).reshape(-1, state.shape[-1]),
                fixed_zs_next
            )
            next_actions = next_actions.reshape(batch_size, self.hp.cql_n_actions, action_dim)
            next_log_pis = next_log_pis.reshape(batch_size, self.hp.cql_n_actions)
            # old: next_log_pis = next_log_pis.unsqueeze(-1).reshape(batch_size, self.args.cql_n_actions, self.args.N)
            next_log_pis = next_log_pis.unsqueeze(-1).expand(batch_size, self.hp.cql_n_actions, self.args.N)

        # --- Q-values for sampled actions (gradients flow through critic) ---
        # Expand state to (batch, n_actions, state_dim) then flatten for critic
        state_rep = state.unsqueeze(1).repeat(1, self.hp.cql_n_actions, 1).reshape(-1, state.shape[-1])

        fixed_zs = self.fixed_encoder.zs(state_rep)
        fixed_zsa = self.fixed_encoder.zsa(fixed_zs, random_actions.reshape(-1, action_dim))

        q1_rand = self.critic(state_rep, random_actions.reshape(-1, action_dim), fixed_zsa, fixed_zs)
        # old: q1_rand = q1_rand.reshape(batch_size, self.args.cql_n_actions)
        q1_rand = q1_rand.reshape(batch_size, self.hp.cql_n_actions, self.args.N)

        fixed_zsa = self.fixed_encoder.zsa(fixed_zs, current_actions.reshape(-1, action_dim))

        q1_current = self.critic(state_rep, current_actions.reshape(-1, action_dim), fixed_zsa, fixed_zs)
        # old: q1_current = q1_current.reshape(batch_size, self.args.cql_n_actions)
        q1_current = q1_current.reshape(batch_size, self.hp.cql_n_actions, self.args.N)

        fixed_zsa = self.fixed_encoder.zsa(fixed_zs, next_actions.reshape(-1, action_dim))

        q1_next = self.critic(state_rep, next_actions.reshape(-1, action_dim), fixed_zsa, fixed_zs)
        # old: q1_next = q1_next.reshape(batch_size, self.args.cql_n_actions)
        q1_next = q1_next.reshape(batch_size, self.hp.cql_n_actions, self.args.N)

        fixed_zs = self.fixed_encoder.zs(state)
        fixed_zsa = self.fixed_encoder.zsa(fixed_zs, action)

        # --- Q-value for dataset actions (gradients flow here too) ---
        q1_data = self.critic(state, action, fixed_zsa, fixed_zs)  # (batch,)

        # --- Importance sampling corrections ---
        random_density = np.log(0.5 ** action_dim)  # log prob of uniform on [-1,1]^d

        # Concatenate: [random | next-policy | current-policy], subtract log probs
        cat_q1 = torch.cat([
            q1_rand - random_density,  # (batch, n_actions)
            q1_next - next_log_pis.detach(),  # (batch, n_actions)
            q1_current - current_log_pis.detach(),  # (batch, n_actions)
        ], dim=1)  # (batch, 3 * n_actions)

        # --- CQL loss: logsumexp over sampled actions minus Q on dataset action ---
        ood_value = torch.logsumexp(cat_q1 / self.hp.cql_temp, dim=1) * self.hp.cql_temp  # (batch,)
        cql_loss = (ood_value - q1_data).mean()

        # print("CQL", cql_loss)

        # old: return cql_loss * self.cql_alpha
        return cql_loss

    def estimate_pser(self, td_loss, state):
        max_value = td_loss[state]

        for i in range(self.args.W):
            max_value = max(td_loss[state], td_loss[min(state + i, td_loss.shape[0] - 1)] * self.args.rho ** i)

        return max_value

    def select_action(self, state, deterministic=True):
        with torch.no_grad():
            state = torch.tensor(state.reshape(1, -1), dtype=torch.float, device=self.device)
            zs = self.fixed_encoder.zs(state)
            action, _ = self.actor(state, zs, deterministic=deterministic)

        return action.cpu().data.numpy().flatten()

    def estimate_loss(self, replay):
        td_loss = 0

        if replay.size > 0:
            state, action, _, next_state, reward, _, _, not_done = replay.sample()

            with torch.no_grad():
                zs_next = self.fixed_encoder_target.zs(next_state)
                next_action, _ = self.actor_target(next_state, zs_next, deterministic=True)
                zsa_next = self.fixed_encoder_target.zsa(zs_next, next_action)
                Q_next = self.critic_target(next_state, next_action, zsa_next, zs_next).min(1, keepdim=True)[0]
                Q_next = reward + not_done * self.args.discount * Q_next

                zs = self.fixed_encoder.zs(state)
                zsa = self.fixed_encoder.zsa(zs, action)
                Q = self.critic(state, action, zsa, zs)

            td_loss = LAP_huber((Q - Q_next).abs())

        return td_loss

    def train(self):
        self.training_steps += 1

        t = self.t if self.args.offline == 0 else self.training_steps

        state, action, log_policy_old, next_state, reward, mc_score, zsa, not_done = self.conscious_replay.sample()

        # Update Encoder.
        if "SALE" in self.args.policy or "MC" in self.args.policy:
            with torch.no_grad():
                next_zs = self.encoder.zs(next_state)

            zs = self.encoder.zs(state)
            pred_zs = self.encoder.zsa(zs, action)

            # Loss.
            encoder_loss = F.mse_loss(pred_zs, next_zs)

            # Accumulate SALE loss
            self.sale_loss += encoder_loss.item()

            self.encoder_optimizer.zero_grad()
            encoder_loss.backward()
            self.encoder_optimizer.step()

        # Update Critic.
        with torch.no_grad():
            if not "REINFORCE" in self.args.policy:
                fixed_target_zs_next = self.fixed_encoder_target.zs(next_state)

                # State next.
                next_action, next_action_log_prob = self.actor_target(next_state, fixed_target_zs_next, deterministic=True)

                # Embedding
                fixed_target_zsa_next = self.fixed_encoder_target.zsa(fixed_target_zs_next, next_action)

            fixed_zs = self.fixed_encoder.zs(state)
            fixed_zsa = self.fixed_encoder.zsa(fixed_zs, action)

            # Update Replay Embeddings
            self.conscious_replay.zsa[self.conscious_replay.ind] = fixed_zsa

            if not "REINFORCE" in self.args.policy:
                # Q-values
                Q_next = self.critic_target(next_state, next_action, fixed_target_zsa_next, fixed_target_zs_next)
                Q_next = Q_next.min(1, keepdim=True)[0]
                entropy_bonus =  next_action_log_prob if "SAC" in self.args.policy else 0

                Q_next = Q_next - self.hp.alpha_sac * entropy_bonus
                Q_next = reward + not_done * self.args.discount * Q_next

        if not "REINFORCE" in self.args.policy:
            # TD loss.
            Q = self.critic(state, action, fixed_zsa, fixed_zs)
            td_loss = (Q - Q_next).abs()

            Q_a = Q

        if "CQL" in self.args.policy:
            # old: cql_loss = self.compute_cql_loss(state, action)
            cql_loss = self.compute_cql_loss(state, action, next_state)

            critic_loss = .5 * td_loss + self.hp.alpha_cql * cql_loss
            critic_loss = LAP_huber(critic_loss)

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

        else:
            if not "REINFORCE" in self.args.policy:
                # Critic step.
                critic_loss = LAP_huber(td_loss)

                self.critic_optimizer.zero_grad()
                critic_loss.backward(retain_graph=True)
                self.critic_optimizer.step()

        if "PER" in self.args.policy: # or ("MC" in self.args.policy and not "REINFORCE" in self.args.policy):
            priority = td_loss.max(1)[0]
            priority = priority.pow(self.hp.alpha)

            self.conscious_replay.update_priority(priority)

        elif "PSER" in self.args.policy:
            priority = torch.tensor([self.estimate_pser(td_loss.max(1)[0], i) for i in range(td_loss.max(1)[0].shape[0])]).to(self.args.device)
            priority = priority.pow(self.hp.alpha)

            self.conscious_replay.update_priority(priority)

        elif "RELO" in self.args.policy or ("MC" in self.args.policy and not "REINFORCE" in self.args.policy):
            with torch.no_grad():
                fixed_target_zs = self.fixed_encoder_target.zs(state)
                fixed_target_zsa = self.fixed_encoder_target.zsa(fixed_target_zs, action)
                Q_target = self.critic_target(state, action, fixed_target_zsa, fixed_target_zs)
                loss = (Q.mean(dim=1) - Q_target.mean(dim=1)).abs()

                # Accumulate ReLO losses
                self.relo_loss += loss.mean().item()

            priority = loss.max(0)[0]
            priority = priority.pow(self.hp.alpha)

            self.conscious_replay.update_priority(priority)

        # Update Actor.
        if self.training_steps % self.hp.policy_freq == 0 or "REINFORCE" in self.args.policy:
            actor, log_policy = self.actor(state, fixed_zs)

            if "REINFORCE" in self.args.policy:
                if self.conscious_replay.prioritized:
                    self.conscious_replay.update_priority((log_policy * mc_score).sum())

                if "PPO" in self.args.policy:
                    # ratio of probabilities
                    log_policy -= log_policy_old

                    # clip
                    clipped_log_ratio = torch.clamp(log_policy, torch.log(torch.tensor(1.0 - self.args.eps).to(self.args.device)),
                                                    torch.log(torch.tensor(1.0 + self.args.eps).to(self.args.device)))

                    gradient = torch.min(log_policy * mc_score, clipped_log_ratio * mc_score).sum()
                else:
                    gradient = (log_policy * mc_score).sum()

                self.loss_tot += gradient

                self.actor_optimizer.zero_grad()
                gradient.backward()
                self.actor_optimizer.step()

                self.conscious_replay.log_policy[self.conscious_replay.ind] = log_policy

            if not "REINFORCE" in self.args.policy:
                fixed_zsa = self.fixed_encoder.zsa(fixed_zs, actor)
                Q = self.critic(state, actor, fixed_zsa, fixed_zs)
                actor_loss = -Q.mean()

            if self.args.offline == 1 and ("BCPO" in self.args.policy):
                Q_pi = Q
                q_pi = Q_pi.min(1, keepdim=True)[0]

                # advantage proxy relative to behavior action a (stop grad through q_beh to avoid instability)
                with torch.no_grad():
                    q_beh = Q_a.min(1, keepdim=True)[0]
                    adv = q_pi - q_beh

                    # advantage-weighted BC weight (clipped for stability)
                    w = torch.exp(-self.hp.alpha_bcpo * adv).clamp(max=10.0)

                # behavior cloning term (BCPO-style, optional)
                actor_loss = (w * (actor - action).pow(2).sum(-1)).mean()

            # BC
            elif self.args.offline == 1 and ("BC" in self.args.policy):
                # Accumulate BC loss
                BC_loss = F.mse_loss(actor, action)

                self.bc_loss += BC_loss.item()

                actor_loss += self.hp.lmbda * Q.abs().mean().detach() * BC_loss

            if not "REINFORCE" in self.args.policy:
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

        if "MC" in self.args.policy:
            if t % self.args.interval == 0:
                # print(t, "select")
                # select topk experiences
                state, action, next_state, reward, r_correction, mc_correction, done = self.conscious_replay.select()

                self.unconscious_replay.add(state, action, next_state, reward, r_correction, mc_correction, 0, done)

            if t % self.args.interval == self.args.interval // 2 and self.unconscious_replay.size > 0:
                # print(t, "correct")
                # fit experiences
                state, action, log_policy, next_state, reward, mc_score, zsa, done = self.unconscious_replay.fit()

                # back to conscious
                self.conscious_replay.add(state, action, next_state, reward, reward, mc_score, zsa, done, mc_score)

        # Update Iteration
        if t % self.hp.target_update_rate == 0:
            # print(t, "target")
            self.actor_target.load_state_dict(self.actor.state_dict())
            self.critic_target.load_state_dict(self.critic.state_dict())

            if "RELO" in self.args.policy or "PER" in self.args.policy or "PSER" in self.args.policy or "MC" in self.args.policy:
                self.conscious_replay.reset_max_priority()

            if "SALE" in self.args.policy or "MC" in self.args.policy:
                self.fixed_encoder_target.load_state_dict(self.fixed_encoder.state_dict())
                self.fixed_encoder.load_state_dict(self.encoder.state_dict())