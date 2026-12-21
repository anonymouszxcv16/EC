"""
TD.py — Actor-critic agent with SALE encoder, EC (Experience Correction), and
offline / online training support.

Supported policy variants (selected via ``args.policy`` string flags):
- DDPG / SAC actor (deterministic or stochastic).
- Ensemble critic (N heads) with SALE state-action embeddings.
- PER   — Prioritised Experience Replay (TD-error priority).
- PSER  — Prioritised Sequence Experience Replay.
- ReLO  — Reducible-Loss prioritisation (online / target critic divergence).
- MC    — Experience Correction: select suspect transitions, relabel rewards
          via neighbour consensus, re-inject into the conscious replay.
- BC    — Behavioural Cloning regulariser (offline).
- BCPO  — Advantage-weighted BC (offline).
- CQL   — Conservative Q-Learning penalty (offline).
- SAC   — Entropy bonus in Bellman target.

Architecture overview
---------------------
                    ┌─────────────────────────────────────────┐
  conscious replay  │  Encoder  →  fixed_encoder              │
  (online buffer)   │  Actor    ←  zs(state)                  │
        ↕           │  Critic   ←  zsa(state, action)         │
  unconscious replay│  EC select → fit → re-add               │
  (correction buffer│                                         │
                    └─────────────────────────────────────────┘

The two-replay design mirrors the EC paper:
- **conscious replay**: the standard online replay buffer.
- **unconscious replay**: a temporary buffer holding suspect transitions
  selected by ReLO priority; their rewards are relabelled with the
  neighbourhood-average correction before being re-inserted.
"""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import buffer

from dataclasses import dataclass
from typing import Callable
from torch.distributions import Normal


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

@dataclass
class Hyperparameters:
    """Flat dataclass holding all algorithm hyperparameters.

    Generic
    -------
    batch_size:
        Mini-batch size for critic / actor updates.
    buffer_size:
        Maximum number of transitions in each replay buffer.
    target_update_rate:
        Number of gradient steps between hard target-network syncs.

    TD3
    ---
    target_policy_noise:
        Std of Gaussian noise added to target actions (smoothing).
    noise_clip:
        Absolute clip applied to target-policy noise.
    policy_freq:
        Actor update frequency relative to critic updates (delayed policy).

    SAC
    ---
    LOG_SIG_MAX / LOG_SIG_MIN:
        Clamp range for the log-std head of the stochastic actor.
    ACTION_BOUND_EPSILON:
        Numerical stability constant for the tanh log-prob correction.
    alpha_sac:
        Entropy temperature coefficient.

    LAP / PER
    ---------
    alpha:
        Priority exponent (p^alpha used as sampling weight).
    min_priority:
        Floor for the Huber loss priority.

    TD3+BC
    ------
    lmbda:
        Relative weight of the BC term vs. the Q-value term.

    BCPO
    ----
    alpha_bcpo:
        Inverse temperature for the advantage-weighted BC loss.

    Encoder (SALE)
    --------------
    zs_dim:
        Dimensionality of the state embedding z_s.
    enc_hdim:
        Hidden width of encoder MLP layers.
    enc_activ:
        Activation function used throughout the encoder.
    encoder_lr:
        Adam learning rate for the encoder.

    CQL
    ---
    alpha_cql:
        Penalty coefficient multiplying the CQL loss term.
    cql_n_actions:
        Number of sampled actions for the logsumexp OOD estimate.
    cql_temp:
        Temperature for the logsumexp in the CQL penalty.

    Critic / Actor
    --------------
    critic_hdim / actor_hdim:
        Hidden widths of critic / actor MLP layers.
    critic_activ / actor_activ:
        Activation functions.
    critic_lr / actor_lr:
        Adam learning rates.
    """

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
    alpha_cql: float = 5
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


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def AvgL1Norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Apply layer normalisation via average L1 norm (used in SALE).

    Divides each row vector by its mean absolute value, clamped to avoid
    division by zero.  Equivalent to the normalisation described in the SALE
    paper (Fujimoto et al., 2023).

    Parameters
    ----------
    x:
        Input tensor of shape ``(batch, dim)``.
    eps:
        Numerical stability floor applied before division.

    Returns
    -------
    torch.Tensor
        Row-normalised tensor with the same shape as ``x``.
    """
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


def LAP_huber(x: torch.Tensor, min_priority: float = 1) -> torch.Tensor:
    """Compute the LAP-Huber loss used for prioritised critic updates.

    Applies a per-element Huber transition at ``min_priority``:

        L(x) = 0.5 * x^2          if x < min_priority
               min_priority * x   otherwise

    Then sums over the ensemble dimension and averages over the batch.

    Parameters
    ----------
    x:
        Absolute TD errors of shape ``(batch, N_ensemble)``.
    min_priority:
        Huber threshold; also the minimum LAP priority floor.

    Returns
    -------
    torch.Tensor
        Scalar loss.
    """
    return torch.where(x < min_priority, 0.5 * x.pow(2), min_priority * x).sum(1).mean()


# ---------------------------------------------------------------------------
# Network modules
# ---------------------------------------------------------------------------

class Encoder(nn.Module):
    """SALE state-action learned embedding encoder.

    Produces two embeddings:
    - ``zs(state)``        — normalised state embedding (AvgL1Norm).
    - ``zsa(zs, action)``  — state-action embedding (un-normalised).

    Both are 3-layer MLPs with hidden dimension ``hdim`` and ``activ``
    activations.  The state encoder applies ``AvgL1Norm`` to its output;
    the state-action encoder does not (its output feeds the critic directly).

    Parameters
    ----------
    state_dim, action_dim:
        Dimensionalities of raw state and action spaces.
    args:
        Experiment arguments (passed through for future extensibility).
    zs_dim:
        Output dimension of both embedding heads.
    hdim:
        Hidden layer width.
    activ:
        Activation function (default: ELU).
    """

    def __init__(self, state_dim, action_dim, args, zs_dim=256, hdim=256, activ=F.elu):
        super(Encoder, self).__init__()

        self.activ = activ

        # State encoder: state → z_s
        self.zs1 = nn.Linear(state_dim, hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)

        # State-action encoder: (z_s, action) → z_sa
        self.zsa1 = nn.Linear(zs_dim + action_dim, hdim)
        self.zsa2 = nn.Linear(hdim, hdim)
        self.zsa3 = nn.Linear(hdim, zs_dim)

        self.args = args

    def zs(self, state: torch.Tensor) -> torch.Tensor:
        """Encode a state batch into a normalised embedding.

        Parameters
        ----------
        state:
            Raw state tensor of shape ``(batch, state_dim)``.

        Returns
        -------
        torch.Tensor
            AvgL1Norm-normalised embedding of shape ``(batch, zs_dim)``.
        """
        zs = self.activ(self.zs1(state))
        zs = self.activ(self.zs2(zs))
        return AvgL1Norm(self.zs3(zs))

    def zsa(self, zs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Encode a (state-embedding, action) pair into a state-action embedding.

        Parameters
        ----------
        zs:
            State embedding from ``self.zs``, shape ``(batch, zs_dim)``.
        action:
            Action tensor of shape ``(batch, action_dim)``.

        Returns
        -------
        torch.Tensor
            Un-normalised state-action embedding of shape ``(batch, zs_dim)``.
        """
        zsa = self.activ(self.zsa1(torch.cat([zs, action], 1)))
        zsa = self.activ(self.zsa2(zsa))
        return self.zsa3(zsa)


class Actor(nn.Module):
    """Stochastic SAC-style actor with SALE conditioning.

    Outputs a squashed-Gaussian policy (tanh-Normal).  The architecture
    concatenates the SALE state embedding ``zs`` with the AvgL1Norm-normalised
    raw-state projection before the main MLP trunk.

    Parameters
    ----------
    state_dim, action_dim:
        Dimensionalities of raw state and action spaces.
    args:
        Experiment arguments.
    LOG_SIG_MIN, LOG_SIG_MAX:
        Clamp range for the log-std head.
    ACTION_BOUND_EPSILON:
        Unused numerically here; retained for API compatibility.
    zs_dim:
        Dimensionality of the SALE state embedding.
    hdim:
        Hidden layer width.
    activ:
        Activation function (default: ReLU).
    """

    def __init__(self, state_dim, action_dim, args, LOG_SIG_MIN, LOG_SIG_MAX,
                 ACTION_BOUND_EPSILON, zs_dim=256, hdim=256, activ=F.relu):
        super(Actor, self).__init__()

        self.activ = activ
        self.LOG_SIG_MIN = LOG_SIG_MIN
        self.LOG_SIG_MAX = LOG_SIG_MAX
        self.ACTION_BOUND_EPSILON = ACTION_BOUND_EPSILON
        self.args = args

        # Input projection (normalised state only; zs concatenated after)
        self.l0 = nn.Linear(state_dim, hdim)
        # Main trunk (receives concatenated AvgL1Norm state + zs)
        self.l1 = nn.Linear(zs_dim + hdim, hdim)
        self.l2 = nn.Linear(hdim, hdim)
        # Output heads
        self.l3 = nn.Linear(hdim, action_dim)       # mean
        self.log_std = nn.Linear(hdim, action_dim)  # log-std

    def forward(
        self,
        state: torch.Tensor,
        zs: torch.Tensor,
        deterministic: bool = False,
        return_log_prob: bool = True,
    ):
        """Compute an action (and optionally its log-probability).

        Parameters
        ----------
        state:
            Raw state batch, shape ``(batch, state_dim)``.
        zs:
            SALE state embedding, shape ``(batch, zs_dim)``.
        deterministic:
            If ``True``, return ``tanh(mean)`` without sampling.
        return_log_prob:
            If ``True``, also return the log-probability of the sampled action.

        Returns
        -------
        action : torch.Tensor
            Tanh-squashed action, shape ``(batch, action_dim)``.
        log_prob : torch.Tensor or None
            Mean log-probability over action dimensions, shape ``(batch, 1)``,
            or ``None`` if ``return_log_prob=False``.
        """
        # Normalised state projection → concatenate SALE embedding
        a = AvgL1Norm(self.l0(state))
        a = torch.cat([a, zs], 1)

        a = self.activ(self.l1(a))
        a = self.activ(self.l2(a))

        mean = self.l3(a)
        log_std = torch.clamp(self.log_std(a), self.LOG_SIG_MIN, self.LOG_SIG_MAX)
        std = torch.exp(log_std)

        normal = Normal(mean, std)

        if deterministic:
            pre_tanh_value = mean
        else:
            pre_tanh_value = normal.rsample()

        action = torch.tanh(pre_tanh_value)

        if return_log_prob:
            log_prob = normal.log_prob(pre_tanh_value).mean(1, keepdim=True)
        else:
            log_prob = None

        return action, log_prob


class Critic(nn.Module):
    """Ensemble critic with SALE conditioning.

    Maintains N independent Q-heads (each a 3-layer MLP).  Each head receives:
    - AvgL1Norm projection of ``(state, action)``.
    - Concatenated SALE embeddings ``(zsa, zs)``.

    Parameters
    ----------
    state_dim, action_dim:
        Dimensionalities of raw state and action spaces.
    args:
        Experiment arguments; must expose ``args.N`` (ensemble size).
    zs_dim:
        Dimensionality of SALE state embedding (zs and zsa share this dim).
    hdim:
        Hidden layer width for each Q-head.
    activ:
        Activation function (default: ELU).
    """

    def __init__(self, state_dim, action_dim, args, zs_dim=256, hdim=256, activ=F.elu):
        super(Critic, self).__init__()

        self.activ = activ
        self.args = args

        # N independent Q-heads; each is a 4-layer MLP
        self.q0 = nn.ParameterList([nn.Linear(state_dim + action_dim, hdim)      for _ in range(args.N)])
        self.q1 = nn.ParameterList([nn.Linear(hdim + 2 * zs_dim, hdim)           for _ in range(args.N)])
        self.q2 = nn.ParameterList([nn.Linear(hdim, hdim)                         for _ in range(args.N)])
        self.q3 = nn.ParameterList([nn.Linear(hdim, 1)                            for _ in range(args.N)])

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        zsa: torch.Tensor,
        zs: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Q-values from all N ensemble heads.

        Parameters
        ----------
        state:
            Raw state batch, shape ``(batch, state_dim)``.
        action:
            Action batch, shape ``(batch, action_dim)``.
        zsa:
            State-action SALE embedding, shape ``(batch, zs_dim)``.
        zs:
            State SALE embedding, shape ``(batch, zs_dim)``.

        Returns
        -------
        torch.Tensor
            Q-value matrix of shape ``(batch, N)``.
        """
        sa = torch.cat([state, action], 1)
        embeddings = torch.cat([zsa, zs], 1)

        q_values = []
        for i in range(self.args.N):
            q = AvgL1Norm(self.q0[i](sa))
            q = torch.cat([q, embeddings], 1)
            q = self.activ(self.q1[i](q))
            q = self.activ(self.q2[i](q))
            q_values.append(self.q3[i](q))

        return torch.cat(q_values, dim=1)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class Agent(object):
    """Full actor-critic agent combining SALE, EC, and offline/online RL.

    Parameters
    ----------
    state_dim, action_dim:
        Environment dimensionalities.
    max_action:
        Absolute maximum action magnitude (used for normalisation).
    args:
        Parsed command-line arguments.  Key fields:
        ``policy``, ``N``, ``offline``, ``discount``, ``buffer_size``,
        ``interval``, ``k``, ``k_NN``, ``lmbda``.
    hp:
        Hyperparameter dataclass instance.  Defaults to ``Hyperparameters()``.
    """

    def __init__(self, state_dim, action_dim, max_action, args, hp=Hyperparameters()):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hp = hp
        self.args = args
        self.max_action = max_action
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.args.device = self.device
        self.init()

    def init(self):
        """Instantiate all networks, optimisers, and replay buffers.

        Called once from ``__init__``.  Creates:
        - ``actor`` / ``actor_target`` / ``checkpoint_actor``
        - ``critic`` / ``critic_target``
        - ``encoder`` / ``fixed_encoder`` / ``fixed_encoder_target`` /
          ``checkpoint_encoder``
        - ``conscious_replay`` and ``unconscious_replay`` (LAP buffers)
        - CQL alpha parameter (if CQL policy)
        - Tracking scalars (steps, value clipping, losses)
        """
        # ------------------------------------------------------------------
        # Networks
        # ------------------------------------------------------------------
        self.actor = Actor(
            self.state_dim, self.action_dim, self.args,
            self.hp.LOG_SIG_MIN, self.hp.LOG_SIG_MAX, self.hp.ACTION_BOUND_EPSILON,
            self.hp.zs_dim, self.hp.actor_hdim, self.hp.actor_activ,
        ).to(self.device)
        self.critic = Critic(
            self.state_dim, self.action_dim, self.args,
            self.hp.zs_dim, self.hp.critic_hdim, self.hp.critic_activ,
        ).to(self.device)

        self.actor_optimizer  = torch.optim.Adam(self.actor.parameters(),  lr=self.hp.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.hp.critic_lr)

        self.actor_target     = copy.deepcopy(self.actor)
        self.checkpoint_actor = copy.deepcopy(self.actor)
        self.critic_target    = copy.deepcopy(self.critic)

        # ------------------------------------------------------------------
        # Encoder (SALE)
        # ------------------------------------------------------------------
        self.encoder = Encoder(
            self.state_dim, self.action_dim, self.args,
            self.hp.zs_dim, self.hp.enc_hdim, self.hp.enc_activ,
        ).to(self.device)
        self.encoder_optimizer     = torch.optim.Adam(self.encoder.parameters(), lr=self.hp.encoder_lr)
        self.fixed_encoder         = copy.deepcopy(self.encoder)
        self.fixed_encoder_target  = copy.deepcopy(self.encoder)
        self.checkpoint_encoder    = copy.deepcopy(self.encoder)

        # ------------------------------------------------------------------
        # Experience replay buffers
        # ------------------------------------------------------------------
        _prioritized = any(tag in self.args.policy for tag in ("MC", "PER", "PSER", "RELO", "LABER"))

        self.conscious_replay = buffer.LAP(
            self.state_dim, self.action_dim, self.hp.zs_dim, self.device, self.args,
            self.args.buffer_size, self.hp.batch_size, self.max_action,
            normalize_actions=True, prioritized=_prioritized,
        )
        self.unconscious_replay = buffer.LAP(
            self.state_dim, self.action_dim, self.hp.zs_dim, self.device, self.args,
            self.args.buffer_size, self.hp.batch_size, self.max_action,
            normalize_actions=True, prioritized=_prioritized,
        )

        # CQL learnable temperature
        if "CQL" in self.args.policy:
            self.cql_alpha           = torch.tensor(1.0, requires_grad=True, device=self.device)
            self.cql_alpha_optimizer = torch.optim.Adam([self.cql_alpha], lr=1e-4)

        # ------------------------------------------------------------------
        # Counters and tracked values
        # ------------------------------------------------------------------
        self.training_steps = 0
        self.t = 0

        # Checkpoint selection
        self.eps_since_update      = 0
        self.timesteps_since_update = 0
        self.max_eps_before_update  = 1
        self.min_return             = 1e8
        self.best_min_return        = -1e8

        # Value clipping bounds
        self.max = -1e8
        self.min =  1e8
        self.max_target = 0
        self.min_target = 0

        # Accumulated losses (reset every eval_freq steps in the trainer)
        self.bc_loss   = 0
        self.sale_loss = 0
        self.relo_loss = 0
        self.loss_tot  = 0

    # -----------------------------------------------------------------------
    # CQL loss
    # -----------------------------------------------------------------------

    def compute_cql_loss(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the CQL conservative penalty (Kumar et al., 2020).

        Estimates the logsumexp of Q-values over three action distributions
        (uniform random, current-policy on state, current-policy on next_state)
        and subtracts the Q-value at the dataset action.

        Parameters
        ----------
        state, action, next_state:
            Transition batch tensors from the replay buffer.

        Returns
        -------
        torch.Tensor
            Scalar CQL penalty (before multiplying by ``alpha_cql``).
        """
        batch_size = state.shape[0]
        action_dim = action.shape[-1]

        with torch.no_grad():
            # 1. Random uniform actions
            random_actions = torch.FloatTensor(
                batch_size, self.hp.cql_n_actions, action_dim
            ).uniform_(-1, 1).to(state.device)

            # 2. Current-policy actions for this state
            fixed_zs = self.fixed_encoder.zs(
                state.unsqueeze(1).repeat(1, self.hp.cql_n_actions, 1).reshape(-1, state.shape[-1])
            )
            current_actions, current_log_pis = self.actor(
                state.unsqueeze(1).repeat(1, self.hp.cql_n_actions, 1).reshape(-1, state.shape[-1]),
                fixed_zs,
            )
            current_actions  = current_actions.reshape(batch_size, self.hp.cql_n_actions, action_dim)
            current_log_pis  = current_log_pis.reshape(batch_size, self.hp.cql_n_actions)
            current_log_pis  = current_log_pis.unsqueeze(-1).expand(batch_size, self.hp.cql_n_actions, self.args.N)

            # 3. Current-policy actions for next_state
            fixed_zs_next = self.fixed_encoder.zs(
                next_state.unsqueeze(1).repeat(1, self.hp.cql_n_actions, 1).reshape(-1, state.shape[-1])
            )
            next_actions, next_log_pis = self.actor(
                next_state.unsqueeze(1).repeat(1, self.hp.cql_n_actions, 1).reshape(-1, state.shape[-1]),
                fixed_zs_next,
            )
            next_actions  = next_actions.reshape(batch_size, self.hp.cql_n_actions, action_dim)
            next_log_pis  = next_log_pis.reshape(batch_size, self.hp.cql_n_actions)
            next_log_pis  = next_log_pis.unsqueeze(-1).expand(batch_size, self.hp.cql_n_actions, self.args.N)

        # Q-values for sampled actions (gradients flow through critic)
        state_rep  = state.unsqueeze(1).repeat(1, self.hp.cql_n_actions, 1).reshape(-1, state.shape[-1])
        fixed_zs   = self.fixed_encoder.zs(state_rep)

        fixed_zsa  = self.fixed_encoder.zsa(fixed_zs, random_actions.reshape(-1, action_dim))
        q1_rand    = self.critic(state_rep, random_actions.reshape(-1, action_dim), fixed_zsa, fixed_zs)
        q1_rand    = q1_rand.reshape(batch_size, self.hp.cql_n_actions, self.args.N)

        fixed_zsa  = self.fixed_encoder.zsa(fixed_zs, current_actions.reshape(-1, action_dim))
        q1_current = self.critic(state_rep, current_actions.reshape(-1, action_dim), fixed_zsa, fixed_zs)
        q1_current = q1_current.reshape(batch_size, self.hp.cql_n_actions, self.args.N)

        fixed_zsa  = self.fixed_encoder.zsa(fixed_zs, next_actions.reshape(-1, action_dim))
        q1_next    = self.critic(state_rep, next_actions.reshape(-1, action_dim), fixed_zsa, fixed_zs)
        q1_next    = q1_next.reshape(batch_size, self.hp.cql_n_actions, self.args.N)

        # Q-value for dataset actions
        fixed_zs   = self.fixed_encoder.zs(state)
        fixed_zsa  = self.fixed_encoder.zsa(fixed_zs, action)
        q1_data    = self.critic(state, action, fixed_zsa, fixed_zs)

        # Importance-sampling correction for uniform distribution
        random_density = np.log(0.5 ** action_dim)

        # Concatenate over sampled-action dimension; subtract log-probs
        cat_q1 = torch.cat([
            q1_rand    - random_density,
            q1_next    - next_log_pis.detach(),
            q1_current - current_log_pis.detach(),
        ], dim=1)

        # logsumexp over sampled actions minus dataset Q-value
        ood_value = torch.logsumexp(cat_q1 / self.hp.cql_temp, dim=1) * self.hp.cql_temp
        return (ood_value - q1_data).mean()

    # -----------------------------------------------------------------------
    # PSER priority estimation
    # -----------------------------------------------------------------------

    def estimate_pser(self, td_loss: torch.Tensor, state: int) -> float:
        """Estimate PSER priority for transition at index ``state``.

        Computes a discounted maximum over a window of W subsequent TD errors,
        with exponential decay ``rho^i``:

            priority = max_{i=0}^{W-1} td_loss[state+i] * rho^i

        Parameters
        ----------
        td_loss:
            1-D tensor of per-transition TD errors.
        state:
            Index of the transition to prioritise.

        Returns
        -------
        float
            PSER priority scalar.
        """
        max_value = td_loss[state]
        for i in range(self.args.W):
            max_value = max(
                td_loss[state],
                td_loss[min(state + i, td_loss.shape[0] - 1)] * self.args.rho ** i,
            )
        return max_value

    # -----------------------------------------------------------------------
    # Action selection
    # -----------------------------------------------------------------------

    def select_action(self, state: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Select an action from the current (fixed) actor.

        Parameters
        ----------
        state:
            Raw environment observation (numpy array).
        deterministic:
            If ``True``, use ``tanh(mean)`` without sampling noise.

        Returns
        -------
        np.ndarray
            Flat action array in the environment's action space.
        """
        with torch.no_grad():
            state_t = torch.tensor(state.reshape(1, -1), dtype=torch.float, device=self.device)
            zs      = self.fixed_encoder.zs(state_t)
            action, _ = self.actor(state_t, zs, deterministic=deterministic)
        return action.cpu().data.numpy().flatten()

    # -----------------------------------------------------------------------
    # Loss estimation (for logging)
    # -----------------------------------------------------------------------

    def estimate_loss(self, replay) -> float:
        """Estimate the current TD loss on a sample from ``replay``.

        Used purely for logging; no gradients are computed.

        Parameters
        ----------
        replay:
            A ``buffer.LAP`` replay buffer instance.

        Returns
        -------
        float or int
            LAP-Huber TD loss scalar, or 0 if the buffer is empty.
        """
        if replay.size == 0:
            return 0

        state, action, _, next_state, reward, _, _, not_done = replay.sample()

        with torch.no_grad():
            zs_next     = self.fixed_encoder_target.zs(next_state)
            next_action, _ = self.actor_target(next_state, zs_next, deterministic=True)
            zsa_next    = self.fixed_encoder_target.zsa(zs_next, next_action)
            Q_next      = self.critic_target(next_state, next_action, zsa_next, zs_next).min(1, keepdim=True)[0]
            Q_next      = reward + not_done * self.args.discount * Q_next

            zs  = self.fixed_encoder.zs(state)
            zsa = self.fixed_encoder.zsa(zs, action)
            Q   = self.critic(state, action, zsa, zs)

        return LAP_huber((Q - Q_next).abs())

    # -----------------------------------------------------------------------
    # Training step
    # -----------------------------------------------------------------------

    def train(self):
        """Execute one gradient update step.

        Covers, in order:
        1. Encoder update (SALE next-state prediction loss).
        2. Critic update (TD loss, with optional CQL penalty).
        3. Priority update (PER / PSER / ReLO).
        4. Actor update (delayed policy gradient, with optional BC / BCPO).
        5. EC cycle: select suspect transitions → push to unconscious →
           relabel rewards → re-inject into conscious replay.
        6. Hard target-network sync (every ``target_update_rate`` steps).
        """
        self.training_steps += 1
        t = self.t if self.args.offline == 0 else self.training_steps

        state, action, log_policy_old, next_state, reward, mc_score, zsa, not_done = \
            self.conscious_replay.sample()

        # ------------------------------------------------------------------
        # 1. Encoder update (SALE)
        # ------------------------------------------------------------------
        if "SALE" in self.args.policy or "MC" in self.args.policy:
            with torch.no_grad():
                next_zs = self.encoder.zs(next_state)

            zs      = self.encoder.zs(state)
            pred_zs = self.encoder.zsa(zs, action)

            encoder_loss = F.mse_loss(pred_zs, next_zs)
            self.sale_loss += encoder_loss.item()

            self.encoder_optimizer.zero_grad()
            encoder_loss.backward()
            self.encoder_optimizer.step()

        # ------------------------------------------------------------------
        # 2. Critic update
        # ------------------------------------------------------------------
        with torch.no_grad():
            if "REINFORCE" not in self.args.policy:
                fixed_target_zs_next  = self.fixed_encoder_target.zs(next_state)
                next_action, next_action_log_prob = self.actor_target(
                    next_state, fixed_target_zs_next, deterministic=True
                )
                fixed_target_zsa_next = self.fixed_encoder_target.zsa(fixed_target_zs_next, next_action)

            fixed_zs  = self.fixed_encoder.zs(state)
            fixed_zsa = self.fixed_encoder.zsa(fixed_zs, action)

            # Refresh stored SALE embeddings in the replay buffer
            self.conscious_replay.zsa[self.conscious_replay.ind] = fixed_zsa

            if "REINFORCE" not in self.args.policy:
                Q_next        = self.critic_target(next_state, next_action, fixed_target_zsa_next, fixed_target_zs_next)
                Q_next        = Q_next.min(1, keepdim=True)[0]
                entropy_bonus = next_action_log_prob if "SAC" in self.args.policy else 0
                Q_next        = Q_next - self.hp.alpha_sac * entropy_bonus
                Q_next        = reward + not_done * self.args.discount * Q_next

        if "REINFORCE" not in self.args.policy:
            Q       = self.critic(state, action, fixed_zsa, fixed_zs)
            td_loss = (Q - Q_next).abs()
            Q_a     = Q  # reference Q at the dataset action (used by BCPO)

        if "CQL" in self.args.policy:
            cql_loss    = self.compute_cql_loss(state, action, next_state)
            critic_loss = LAP_huber(.5 * td_loss + self.hp.alpha_cql * cql_loss)
        else:
            if "REINFORCE" not in self.args.policy:
                critic_loss = LAP_huber(td_loss)

        if "REINFORCE" not in self.args.policy or "CQL" in self.args.policy:
            self.critic_optimizer.zero_grad()
            critic_loss.backward(retain_graph=True)
            self.critic_optimizer.step()

        # ------------------------------------------------------------------
        # 3. Priority update
        # ------------------------------------------------------------------
        if "PER" in self.args.policy:
            priority = td_loss.max(1)[0].pow(self.hp.alpha)
            self.conscious_replay.update_priority(priority)

        elif "PSER" in self.args.policy:
            priority = torch.tensor([
                self.estimate_pser(td_loss.max(1)[0], i)
                for i in range(td_loss.max(1)[0].shape[0])
            ]).to(self.args.device).pow(self.hp.alpha)
            self.conscious_replay.update_priority(priority)

        elif "RELO" in self.args.policy or ("MC" in self.args.policy and "REINFORCE" not in self.args.policy):
            # ReLO: prioritise transitions where Q diverges from Q_target
            with torch.no_grad():
                fixed_target_zs  = self.fixed_encoder_target.zs(state)
                fixed_target_zsa = self.fixed_encoder_target.zsa(fixed_target_zs, action)
                Q_target         = self.critic_target(state, action, fixed_target_zsa, fixed_target_zs)
                loss             = (Q.mean(dim=1) - Q_target.mean(dim=1)).abs()
                self.relo_loss  += loss.mean().item()

            priority = loss.max(0)[0].pow(self.hp.alpha)
            self.conscious_replay.update_priority(priority)

        # ------------------------------------------------------------------
        # 4. Actor update (delayed)
        # ------------------------------------------------------------------
        if self.training_steps % self.hp.policy_freq == 0 or "REINFORCE" in self.args.policy:
            actor, log_policy = self.actor(state, fixed_zs)

            if "REINFORCE" in self.args.policy:
                # Policy-gradient update (REINFORCE / PPO)
                if self.conscious_replay.prioritized:
                    self.conscious_replay.update_priority((log_policy * mc_score).sum())

                if "PPO" in self.args.policy:
                    log_policy -= log_policy_old
                    clipped_log_ratio = torch.clamp(
                        log_policy,
                        torch.log(torch.tensor(1.0 - self.args.eps).to(self.args.device)),
                        torch.log(torch.tensor(1.0 + self.args.eps).to(self.args.device)),
                    )
                    gradient = torch.min(log_policy * mc_score, clipped_log_ratio * mc_score).sum()
                else:
                    gradient = (log_policy * mc_score).sum()

                self.loss_tot += gradient
                self.actor_optimizer.zero_grad()
                gradient.backward()
                self.actor_optimizer.step()
                self.conscious_replay.log_policy[self.conscious_replay.ind] = log_policy

            if "REINFORCE" not in self.args.policy:
                fixed_zsa   = self.fixed_encoder.zsa(fixed_zs, actor)
                Q           = self.critic(state, actor, fixed_zsa, fixed_zs)
                actor_loss  = -Q.mean()

            if self.args.offline == 1 and "BCPO" in self.args.policy:
                # Advantage-weighted BC (BCPO): push policy toward dataset
                # actions weighted by advantage relative to the behaviour policy
                Q_pi  = Q
                q_pi  = Q_pi.min(1, keepdim=True)[0]
                with torch.no_grad():
                    q_beh = Q_a.min(1, keepdim=True)[0]
                    adv   = q_pi - q_beh
                    w     = torch.exp(-self.hp.alpha_bcpo * adv).clamp(max=10.0)
                actor_loss = (w * (actor - action).pow(2).sum(-1)).mean()

            elif self.args.offline == 1 and "BC" in self.args.policy:
                # TD3+BC: add BC regulariser scaled by mean |Q|
                BC_loss         = F.mse_loss(actor, action)
                self.bc_loss   += BC_loss.item()
                actor_loss     += self.hp.lmbda * Q.abs().mean().detach() * BC_loss

            if "REINFORCE" not in self.args.policy:
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

        # ------------------------------------------------------------------
        # 5. Experience Correction (EC) cycle
        # ------------------------------------------------------------------
        if "MC" in self.args.policy:
            if t % self.args.interval == 0:
                # Select the top-k suspect transitions (highest ReLO priority)
                # and move them to the unconscious replay for relabelling.
                state_s, action_s, next_state_s, reward_s, r_correction, mc_correction, done_s = \
                    self.conscious_replay.select()
                self.unconscious_replay.add(
                    state_s, action_s, next_state_s, reward_s,
                    r_correction, mc_correction, 0, done_s,
                )

            if t % self.args.interval == self.args.interval // 2 and self.unconscious_replay.size > 0:
                # Apply neighbourhood-consensus reward correction (fit step),
                # then re-inject corrected transitions into the conscious replay.
                state_f, action_f, log_policy_f, next_state_f, reward_f, mc_score_f, zsa_f, done_f = \
                    self.unconscious_replay.fit()
                self.conscious_replay.add(
                    state_f, action_f, next_state_f, reward_f,
                    reward_f, mc_score_f, zsa_f, done_f, mc_score_f,
                )

        # ------------------------------------------------------------------
        # 6. Target network sync
        # ------------------------------------------------------------------
        if t % self.hp.target_update_rate == 0:
            self.actor_target.load_state_dict(self.actor.state_dict())
            self.critic_target.load_state_dict(self.critic.state_dict())

            if any(tag in self.args.policy for tag in ("RELO", "PER", "PSER", "MC")):
                self.conscious_replay.reset_max_priority()

            if "SALE" in self.args.policy or "MC" in self.args.policy:
                self.fixed_encoder_target.load_state_dict(self.fixed_encoder.state_dict())
                self.fixed_encoder.load_state_dict(self.encoder.state_dict())
