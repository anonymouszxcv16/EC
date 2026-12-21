"""
dqn.py — DQN agent with SALE encoder and EC (Experience Correction) for
discrete-action environments (Atari ALE, Procgen).

Network architecture
--------------------
Input frame  →  Encoder (SALE)  →  DQN (N-head ensemble)
                 ↓ zs                ↓ Q-values per action
             fixed_encoder       argmax → action

The agent supports the same policy-flag system as the continuous-action agent
in TD.py:
- SALE    — state-action learned embeddings (self-predictive encoder).
- MC      — Experience Correction: select → push to unconscious → fit → re-add.
- PER     — Prioritised Experience Replay (TD-error priority).
- PSER    — Prioritised Sequence Experience Replay.
- ReLO    — Reducible-Loss prioritisation.
- BC      — Behavioural Cloning regulariser (offline).
- CQL     — Conservative Q-Learning penalty (offline).

The ``ReplayMemory`` class is a pixel-replay buffer backed by pre-allocated
device tensors, with the same EC interface (``select``, ``remove``, ``fit``)
as the continuous-action ``LAP`` buffer.
"""

import copy
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def AvgL1Norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Average-L1 layer normalisation (used throughout SALE networks).

    Parameters
    ----------
    x:
        Input tensor of shape ``(batch, dim)``.
    eps:
        Numerical stability floor.

    Returns
    -------
    torch.Tensor
        Row-normalised tensor of the same shape.
    """
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------

class ReplayMemory:
    """Pixel replay buffer for discrete-action RL with EC support.

    Stores observations as float32 tensors (pre-processed frames) together
    with SALE embeddings, priorities, and EC correction signals.

    Parameters
    ----------
    capacity:
        Maximum number of stored transitions.
    args:
        Experiment arguments.  Key fields: ``state_shape``, ``action_shape``,
        ``zs_dim``, ``device``, ``batch_size``, ``k``, ``k_NN``, ``lmbda``.
    """

    def __init__(self, capacity: int, args):
        self.capacity = capacity
        self.args     = args
        self.ptr      = 0
        self.size     = 0

        # Pre-allocated tensor buffers
        self.state      = torch.zeros((capacity, *args.state_shape),  dtype=torch.float32, device=args.device)
        self.action     = torch.zeros((capacity, *args.action_shape), dtype=torch.long,    device=args.device)
        self.next_state = torch.zeros((capacity, *args.state_shape),  dtype=torch.float32, device=args.device)
        self.reward     = torch.zeros((capacity, 1),                  dtype=torch.float32, device=args.device)
        self.correction = torch.zeros((capacity, 1),                  device=args.device)   # EC correction target
        self.zsa        = torch.zeros((capacity, args.zs_dim),        device=args.device)   # SALE embeddings
        self.done       = torch.zeros((capacity, 1), dtype=torch.bool, device=args.device)

        # Priority (uniform initialisation; updated by PER / ReLO)
        self.priority = torch.ones((capacity, 1), dtype=torch.float32, device=args.device)

    # -----------------------------------------------------------------------
    # EC: select suspect transitions
    # -----------------------------------------------------------------------

    def select(self):
        """Select the top-k highest-priority transitions for EC relabelling.

        Finds ``k_NN`` nearest neighbours in SALE embedding space for each
        selected transition and computes the average neighbour reward as the
        correction target.

        Side effect: calls ``self.remove(idxs)``.

        Returns
        -------
        tuple
            ``(state, action, next_state, reward, correction, done)``
            tensors for the selected transitions.
        """
        idxs = self.priority.topk(k=min(self.args.k, self.size), largest=True, dim=0)[1]
        idxs = idxs[:, 0]

        sim_idxs = [
            (self.zsa[idx] - torch.cat((self.zsa[:idx], self.zsa[idx + 1:self.size])))
            .abs().mean(dim=1).topk(k=self.args.k_NN, largest=False)[1]
            for idx in idxs
        ]

        # Average neighbour immediate reward as the correction target
        correction = torch.tensor([
            torch.tensor([self.reward[sim_idx] for sim_idx in sim_idxs[i]]).mean()
            for i in range(len(idxs))
        ]).unsqueeze(-1)

        to_correct = (
            self.state[idxs],
            self.action[idxs],
            self.next_state[idxs],
            self.reward[idxs],
            correction,
            self.done[idxs],
        )
        self.remove(idxs)
        return to_correct

    # -----------------------------------------------------------------------
    # EC: remove transitions
    # -----------------------------------------------------------------------

    def remove(self, idxs):
        """Physically remove transitions by shifting subsequent buffer entries.

        Parameters
        ----------
        idxs:
            1-D integer tensor of indices to remove.
        """
        for idx in idxs:
            for item in [self.state, self.action, self.next_state,
                         self.reward, self.zsa, self.done, self.priority]:
                item[idx:, :] = torch.cat((
                    item[idx + 1:, :],
                    torch.zeros((1, item.shape[1])).to(self.args.device),
                ))
        self.size -= len(idxs)
        self.ptr  -= len(idxs)

    # -----------------------------------------------------------------------
    # EC: apply correction
    # -----------------------------------------------------------------------

    def fit(self):
        """Apply neighbourhood-consensus correction and return corrected batch.

        Blends stored rewards with correction targets using ``args.lmbda``:

            r_corrected = (1 - λ) * r + λ * correction

        Returns the full corrected buffer as a sampled batch, then clears via
        ``remove``.

        Returns
        -------
        dict
            Corrected transition batch (same format as ``sample()``).
        """
        idxs = range(self.size)
        self.reward[:self.size, 0] = (
            (1 - self.args.lmbda) * self.reward[:self.size, 0]
            + self.args.lmbda * self.correction[idxs, 0]
        )
        sample = self.sample()
        self.remove(idxs)
        return sample

    # -----------------------------------------------------------------------
    # Add transition
    # -----------------------------------------------------------------------

    def push(self, state, action, next_state, reward, correction, zsa, done):
        """Insert a batch of transitions into the buffer.

        Parameters
        ----------
        state, action, next_state:
            Transition tensors of shape ``(B, *shape)``.
        reward:
            Reward tensor of shape ``(B, 1)``.
        correction:
            Immediate-reward EC correction target, shape ``(B, 1)``.
        zsa:
            SALE embedding (or placeholder 0), shape ``(B, zsa_dim)`` or scalar.
        done:
            Boolean termination flags.
        """
        n = state.shape[0]
        self.state[self.ptr:self.ptr + n]      = state
        self.action[self.ptr:self.ptr + n]     = action
        self.next_state[self.ptr:self.ptr + n] = next_state
        self.reward[self.ptr:self.ptr + n]     = reward
        self.correction[self.ptr:self.ptr + n] = correction
        self.zsa[self.ptr:self.ptr + n]        = zsa
        self.done[self.ptr:self.ptr + n]       = done

        # New transitions get the current maximum priority
        self.priority[self.ptr:self.ptr + n] = (
            self.priority.max().item() if self.size > 0 else 1.0
        )

        self.ptr  = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    # -----------------------------------------------------------------------
    # Sample mini-batch
    # -----------------------------------------------------------------------

    def sample(self, priority: bool = False) -> dict:
        """Sample a mini-batch of transitions.

        Parameters
        ----------
        priority:
            If ``True``, sample proportionally to stored priorities using
            ``torch.multinomial``; otherwise sample uniformly.

        Returns
        -------
        dict
            Keys: ``state``, ``action``, ``next_state``, ``reward``,
            ``zsa``, ``done``, ``idxs``.
        """
        if priority:
            probs = self.priority[:self.size]
            probs = probs / probs.sum()
            idxs  = torch.multinomial(probs, self.args.batch_size, replacement=True)
        else:
            idxs = np.random.randint(0, self.size, size=min(self.args.batch_size, self.size))

        return {
            'state':      self.state[idxs],
            'action':     self.action[idxs],
            'next_state': self.next_state[idxs],
            'reward':     self.reward[idxs],
            'zsa':        self.zsa[idxs],
            'done':       self.done[idxs],
            'idxs':       idxs,
        }

    # -----------------------------------------------------------------------
    # Priority management
    # -----------------------------------------------------------------------

    def update_priorities(self, idxs, td_errors: torch.Tensor):
        """Overwrite priorities for the given indices.

        Parameters
        ----------
        idxs:
            Index array aligned with ``td_errors``.
        td_errors:
            New priority values of shape ``(batch,)``.
        """
        self.priority[idxs, :] = td_errors.unsqueeze(-1)

    # -----------------------------------------------------------------------
    # Offline dataset loading
    # -----------------------------------------------------------------------

    def load_D4RL(self, dataset, preprocessor):
        """Load a Minari offline dataset into the buffer.

        Iterates over all episodes in ``dataset``, pre-processes each frame
        through ``preprocessor.preprocess``, then stores the resulting
        tensors directly in the buffer arrays.

        Parameters
        ----------
        dataset:
            Minari dataset iterable of episodes.  Each episode must expose
            ``observations``, ``actions``, ``rewards``,
            ``terminations``, ``truncations``.
        preprocessor:
            ``PreprocessFrame`` instance used to convert raw frames.
        """
        all_states, all_actions, all_rewards, all_next_states, all_dones = [], [], [], [], []

        for episode in dataset:
            obs_processed = np.array([preprocessor.preprocess(frame) for frame in episode.observations])

            # Align transitions: s_t → a_t → r_t → s_{t+1}
            states      = obs_processed[:-1]
            next_states = obs_processed[1:]

            all_states.append(states)
            all_actions.append(episode.actions.astype(np.int64))
            all_rewards.append(episode.rewards)
            all_next_states.append(next_states)
            all_dones.append((episode.terminations | episode.truncations).astype(np.float32))

        self.state      = torch.tensor(np.concatenate(all_states),      dtype=torch.float32,  device=self.args.device)
        self.action     = torch.tensor(np.concatenate(all_actions),      dtype=torch.long,     device=self.args.device).unsqueeze(-1)
        self.next_state = torch.tensor(np.concatenate(all_next_states),  dtype=torch.float32,  device=self.args.device)
        self.reward     = torch.tensor(np.concatenate(all_rewards).reshape(-1, 1), dtype=torch.float32, device=self.args.device)
        self.done       = torch.tensor(np.concatenate(all_dones).reshape(-1, 1),   dtype=torch.bool,    device=self.args.device)
        self.size       = self.state.shape[0]

    def __len__(self) -> int:
        return self.size


# ---------------------------------------------------------------------------
# Network modules
# ---------------------------------------------------------------------------

class Encoder(nn.Module):
    """SALE encoder for discrete-action environments.

    Identical architecture to the continuous-action encoder in ``TD.py``:
    two 3-layer MLPs sharing the same hidden dimension, with AvgL1Norm on the
    state embedding output.

    Parameters
    ----------
    args:
        Must expose ``state_shape[0]`` and ``action_shape[0]``.
    zs_dim:
        Dimensionality of both embedding heads.
    hdim:
        Hidden layer width.
    activ:
        Activation function (default: ELU).
    """

    def __init__(self, args, zs_dim: int = 256, hdim: int = 256, activ=F.elu):
        super(Encoder, self).__init__()

        self.activ = activ

        # State encoder
        self.zs1 = nn.Linear(args.state_shape[0], hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)

        # State-action encoder
        self.zsa1 = nn.Linear(zs_dim + args.action_shape[0], hdim)
        self.zsa2 = nn.Linear(hdim, hdim)
        self.zsa3 = nn.Linear(hdim, zs_dim)

        self.args = args

    def zs(self, state: torch.Tensor) -> torch.Tensor:
        """Encode state to normalised embedding.

        Parameters
        ----------
        state:
            Shape ``(batch, state_dim)``.

        Returns
        -------
        torch.Tensor
            AvgL1Norm-normalised embedding, shape ``(batch, zs_dim)``.
        """
        zs = self.activ(self.zs1(state))
        zs = self.activ(self.zs2(zs))
        return AvgL1Norm(self.zs3(zs))

    def zsa(self, zs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Encode (state embedding, action) to state-action embedding.

        Parameters
        ----------
        zs:
            State embedding from ``self.zs``, shape ``(batch, zs_dim)``.
        action:
            Action tensor of shape ``(batch, action_dim)``.

        Returns
        -------
        torch.Tensor
            Un-normalised embedding, shape ``(batch, zs_dim)``.
        """
        zsa = self.activ(self.zsa1(torch.cat([zs, action], 1)))
        zsa = self.activ(self.zsa2(zsa))
        return self.zsa3(zsa)


class DQN(nn.Module):
    """Ensemble DQN network with SALE conditioning.

    Maintains N independent Q-heads.  Each head receives:
    - AvgL1Norm projection of the flat input state.
    - Concatenated SALE state embedding ``zs``.

    Parameters
    ----------
    args:
        Must expose ``state_shape``, ``hdim``, ``zs_dim``,
        ``n_actions``, ``N`` (ensemble size).
    """

    def __init__(self, args):
        super(DQN, self).__init__()

        self.args = args

        self.layer1 = nn.ParameterList([nn.Linear(*args.state_shape, args.hdim)              for _ in range(args.N)])
        self.layer2 = nn.ParameterList([nn.Linear(args.zs_dim + args.hdim, args.hdim)        for _ in range(args.N)])
        self.layer3 = nn.ParameterList([nn.Linear(args.hdim, args.n_actions)                  for _ in range(args.N)])

    def forward(self, x: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        """Compute Q-values for all actions from all ensemble heads.

        Parameters
        ----------
        x:
            Flat input state, shape ``(batch, state_dim)``.
        zs:
            SALE state embedding, shape ``(batch, zs_dim)``.

        Returns
        -------
        torch.Tensor
            Q-value tensor of shape ``(N, batch, n_actions)``.
        """
        q_values = []
        for i in range(self.args.N):
            q = AvgL1Norm(self.layer1[i](x))
            q = torch.cat([q, zs], 1)
            q = F.relu(self.layer2[i](q))
            q_values.append(self.layer3[i](q))
        return torch.stack(q_values, dim=0)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class Agent:
    """DQN agent with SALE encoder and EC support.

    Parameters
    ----------
    args:
        Experiment arguments.  Key fields: ``policy``, ``N``, ``device``,
        ``replay_size``, ``batch_size``, ``discount``, ``lr``,
        ``encoder_lr``, ``hdim``, ``zs_dim``, ``n_actions``,
        ``state_shape``, ``action_shape``.
    env:
        Gymnasium environment (used for ``action_space.sample``).
    preprocessor:
        ``PreprocessFrame`` instance for frame preprocessing.
    """

    def __init__(self, args, env, preprocessor):
        self.env          = env
        self.args         = args
        self.preprocessor = preprocessor
        self.t            = 0

        # Networks
        self.policy_net = DQN(args).to(args.device)
        self.target_net = DQN(args).to(args.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer  = optim.AdamW(self.policy_net.parameters(), lr=args.lr, amsgrad=True)

        # SALE encoder
        self.encoder              = Encoder(args).to(args.device)
        self.encoder_optimizer    = torch.optim.Adam(self.encoder.parameters(), lr=args.encoder_lr)
        self.fixed_encoder        = copy.deepcopy(self.encoder)
        self.fixed_encoder_target = copy.deepcopy(self.encoder)

        # Replay buffers
        self.memory            = ReplayMemory(args.replay_size, args)
        self.unconscious_memory = ReplayMemory(args.replay_size, args)

        # Weight-bias tracking (Q vs Q_target, for analysis)
        self.target_biases = []

        # CQL learnable temperature
        if "CQL" in self.args.policy:
            self.cql_alpha           = torch.tensor(1.0, requires_grad=True, device=self.args.device)
            self.cql_alpha_optimizer = torch.optim.Adam([self.cql_alpha], lr=1e-4)

    # -----------------------------------------------------------------------
    # CQL loss
    # -----------------------------------------------------------------------

    def compute_cql_loss(
        self,
        state: torch.Tensor,
        zs: torch.Tensor,
        action: torch.Tensor,
        actor: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the CQL conservative penalty for discrete actions.

        Estimates the logsumexp of Q-values over all actions (using the
        policy-network argmax action as the ood action), then subtracts
        the Q-value at the dataset action.

        Parameters
        ----------
        state:
            State batch, shape ``(batch, state_dim)``.
        zs:
            SALE state embedding, shape ``(batch, zs_dim)``.
        action:
            Dataset actions, shape ``(batch, 1)``.
        actor:
            Policy-argmax actions used as OOD sample, shape ``(batch, 1)``.

        Returns
        -------
        torch.Tensor
            Scalar CQL penalty.
        """
        with torch.no_grad():
            # Q-values at OOD (policy) actions
            q_ood = (self.policy_net(state, zs)
                     .squeeze(2)
                     .gather(index=actor.reshape(1, state.shape[0], 1), dim=-1)
                     .flip(0).squeeze(-1))

            # Q-values at dataset actions
            q_data = (self.policy_net(state, zs)
                      .squeeze(2)
                      .gather(index=action.reshape(1, state.shape[0], 1), dim=-1)
                      .flip(0).squeeze(-1))

        penalty_target = torch.logsumexp(q_ood, dim=1, keepdim=True)
        return (penalty_target - q_data).mean()

    # -----------------------------------------------------------------------
    # PSER priority estimation
    # -----------------------------------------------------------------------

    def estimate_pser(self, td_loss: torch.Tensor, state: int) -> float:
        """Estimate the PSER priority for transition at index ``state``.

        Parameters
        ----------
        td_loss:
            1-D tensor of per-transition TD errors.
        state:
            Index of the transition.

        Returns
        -------
        float
            PSER priority scalar (discounted window maximum).
        """
        max_value = td_loss[state]
        for i in range(self.args.W):
            max_value = max(
                td_loss[state],
                td_loss[min(state + i, td_loss.shape[0] - 1)] * self.args.rho ** i,
            )
        return max_value

    # -----------------------------------------------------------------------
    # Epsilon-greedy schedule
    # -----------------------------------------------------------------------

    def get_epsilon(self) -> float:
        """Return the current epsilon value using exponential decay.

        Returns
        -------
        float
            Epsilon in ``[eps_end, eps_start]``.
        """
        return (
            self.args.eps_end
            + (self.args.eps_start - self.args.eps_end)
            * math.exp(-1.0 * self.t / self.args.eps_decay)
        )

    # -----------------------------------------------------------------------
    # Action selection
    # -----------------------------------------------------------------------

    def select_action(
        self,
        state: torch.Tensor,
        q_idx: int = 0,
        greedy: bool = False,
    ) -> torch.Tensor:
        """Select an action via epsilon-greedy policy.

        Parameters
        ----------
        state:
            Pre-processed state tensor of shape ``(1, state_dim)``.
        q_idx:
            Index of the ensemble head to use for the greedy action.
        greedy:
            If ``True``, always select the greedy action (epsilon = 0).

        Returns
        -------
        torch.Tensor
            Action tensor of shape ``(1, 1)``.
        """
        if random.random() > self.get_epsilon() or greedy:
            with torch.no_grad():
                zs       = self.fixed_encoder.zs(state)
                q_values = self.policy_net(state, zs)[q_idx]
                action   = q_values.argmax(-1)
            return torch.tensor(action, dtype=torch.long).unsqueeze(1).to(self.args.device)
        else:
            return torch.tensor(
                [[self.env.action_space.sample()]], device=self.args.device, dtype=torch.long
            )

    # -----------------------------------------------------------------------
    # Training step
    # -----------------------------------------------------------------------

    def optimize_model(self):
        """Execute one gradient update step.

        Steps:
        1. Encoder update (SALE next-state prediction).
        2. Compute target Q-values (double-DQN style with fixed encoder target).
        3. Compute Huber TD loss; apply optional BC / CQL terms.
        4. Update priorities (PER / PSER / ReLO).
        5. Gradient step on the policy network.
        6. EC cycle (every ``interval`` steps): select → push to unconscious
           → fit → re-add to main memory.
        """
        if len(self.memory) < self.args.batch_size:
            return

        batch = self.memory.sample(
            priority=("PER" in self.args.policy
                      or "RELO" in self.args.policy
                      or "PSER" in self.args.policy)
        )

        non_final_mask  = torch.tensor(~batch['done'].squeeze(-1), dtype=torch.bool, device=self.args.device)
        non_final_next  = batch['next_state'][non_final_mask]
        state           = batch['state']
        action          = batch['action']
        reward          = batch['reward']

        # ------------------------------------------------------------------
        # 1. Encoder update (SALE)
        # ------------------------------------------------------------------
        if "SALE" in self.args.policy or "MC" in self.args.policy:
            with torch.no_grad():
                next_zs = self.encoder.zs(batch['next_state'])

            zs      = self.encoder.zs(state)
            pred_zs = self.encoder.zsa(zs, action)

            encoder_loss = F.mse_loss(pred_zs, next_zs)
            self.encoder_optimizer.zero_grad()
            encoder_loss.backward()
            self.encoder_optimizer.step()

        # ------------------------------------------------------------------
        # 2. Q-values and Bellman target
        # ------------------------------------------------------------------
        with torch.no_grad():
            zs  = self.fixed_encoder.zs(state)
            zsa = self.fixed_encoder.zsa(zs, action)
            self.memory.zsa[batch['idxs']] = zsa   # refresh stored embeddings

        q = (self.policy_net(state, zs)
             .squeeze(2)
             .gather(index=action.reshape(1, state.shape[0], 1), dim=-1)
             .flip(0).squeeze(-1))

        q_next = torch.zeros(self.args.N, state.shape[0], device=self.args.device, dtype=torch.float32)
        with torch.no_grad():
            zs_target = self.fixed_encoder_target.zs(non_final_next)
            q_next[:, non_final_mask] = (
                self.target_net(non_final_next, zs_target)
                .amax(-1).squeeze(-1).clone().detach().to(self.args.device, dtype=torch.float32)
            )

        reward_batch = reward.reshape(1, reward.shape[0])
        q_next       = q_next * self.args.discount + reward_batch

        # ------------------------------------------------------------------
        # 3. Loss
        # ------------------------------------------------------------------
        criterion = nn.SmoothL1Loss()
        td_loss   = criterion(q, q_next)

        if self.args.offline == 1 and "BC" in self.args.policy:
            # TD3+BC-style behavioural cloning regulariser
            actor    = torch.tensor(self.policy_net(state, zs).argmax(-1), dtype=torch.float32).reshape(-1, 1)
            BC_loss  = F.mse_loss(actor, action)
            td_loss += self.args.lmbda * q.abs().mean().detach() * BC_loss

            if "CQL" in self.args.policy:
                cql_loss = self.compute_cql_loss(state, zs, action, torch.tensor(actor, dtype=torch.int32))
                td_loss  = 0.5 * td_loss + self.args.alpha_cql * cql_loss

        # ------------------------------------------------------------------
        # 4. Priority update
        # ------------------------------------------------------------------
        if "PER" in self.args.policy:
            td_error = (q - q_next).abs().squeeze(0)
            priority = td_error.pow(self.args.alpha)
            self.memory.update_priorities(batch['idxs'], priority)

        elif "PSER" in self.args.policy:
            td_error = (q - q_next).abs().squeeze(0)
            priority = torch.tensor([
                self.estimate_pser(td_error, i) for i in range(td_error.shape[0])
            ]).to(self.args.device).pow(self.args.alpha)
            self.memory.update_priorities(batch['idxs'], priority)

        elif "RELO" in self.args.policy or "MC" in self.args.policy:
            with torch.no_grad():
                zs_target = self.fixed_encoder_target.zs(state)
                q_target  = (self.target_net(state, zs_target)
                             .squeeze(2)
                             .gather(index=action.reshape(1, state.shape[0], 1), dim=-1)
                             .flip(0).squeeze(-1)
                             .to(self.args.device, dtype=torch.long))
                loss      = (q - q_target).abs().squeeze(0)

            priority = loss.pow(self.args.alpha)
            self.memory.update_priorities(batch['idxs'], priority)

        # ------------------------------------------------------------------
        # 5. Gradient step
        # ------------------------------------------------------------------
        self.optimizer.zero_grad()
        td_loss.backward()
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()

        # ------------------------------------------------------------------
        # 6. EC cycle
        # ------------------------------------------------------------------
        if "MC" in self.args.policy:
            if self.t % self.args.interval == 0:
                state_s, action_s, next_state_s, reward_s, correction_s, done_s = self.memory.select()
                self.unconscious_memory.push(state_s, action_s, next_state_s, reward_s, correction_s, 0, done_s)

            if self.t % self.args.interval == self.args.interval // 2 and self.unconscious_memory.size > 0:
                batch_f = self.unconscious_memory.fit()
                self.memory.push(
                    batch_f['state'], batch_f['action'], batch_f['next_state'],
                    batch_f['reward'], batch_f['reward'], batch_f['zsa'], batch_f['done'],
                )
