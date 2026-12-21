"""
buffer.py — Replay buffer for continuous-action RL (MuJoCo / Robust Gymnasium).

Implements a single ``LAP`` class that covers:
- Uniform sampling (default).
- Prioritised sampling: PER, PSER, ReLO (cumulative-sum stochastic sampling).
- LaBER and AER heuristic sampling schemes.
- REINFORCE trajectory sampling.
- Experience Correction (EC) operations: ``select``, ``remove``, ``fit``.
- D4RL offline dataset loading.

The buffer stores transitions as pre-allocated GPU tensors for zero-copy
mini-batch sampling.
"""

import random

import numpy as np
import torch
import torch.nn.functional as F


class LAP(object):
    """Prioritised replay buffer with EC support (continuous-action RL).

    Parameters
    ----------
    state_dim, action_dim:
        Dimensionalities of raw state and action vectors.
    zsa_dim:
        Dimensionality of the SALE state-action embedding stored alongside
        each transition (used by the EC neighbourhood lookup).
    device:
        PyTorch device for sampling outputs.
    args:
        Experiment arguments.  Key fields: ``policy``, ``k``, ``k_NN``,
        ``lmbda``, ``batch_size``.
    max_size:
        Maximum buffer capacity (transitions).
    batch_size:
        Default mini-batch size returned by ``sample()``.
    max_action:
        Environment action bound; used to normalise stored actions when
        ``normalize_actions=True``.
    normalize_actions:
        Divide stored actions by ``max_action`` on insert.
    prioritized:
        Allocate a priority array and enable prioritised sampling paths.
    """

    def __init__(
        self,
        state_dim,
        action_dim,
        zsa_dim,
        device,
        args,
        max_size=1e6,
        batch_size=256,
        max_action=1,
        normalize_actions=True,
        prioritized=True,
    ):
        max_size = int(max_size)
        self.max_size   = max_size
        self.ptr        = 0      # write pointer
        self.size       = 0      # current number of valid transitions

        self.device     = device
        self.batch_size = batch_size

        self.action_dim = action_dim
        self.state_dim  = state_dim
        self.zsa_dim    = zsa_dim
        self.args       = args

        # ------------------------------------------------------------------
        # Pre-allocated tensor storage (all on the target device)
        # ------------------------------------------------------------------
        self.state      = torch.zeros((max_size, state_dim)).to(args.device)
        self.action     = torch.zeros((max_size, action_dim)).to(args.device)
        self.log_policy = torch.zeros((max_size, 1)).to(args.device)       # PPO log-probs
        self.next_state = torch.zeros((max_size, state_dim)).to(args.device)
        self.reward     = torch.zeros((max_size, 1)).to(args.device)
        self.mc_score   = torch.zeros((max_size, 1)).to(args.device)       # Monte-Carlo return

        # EC correction signals
        self.r_correction  = torch.zeros((max_size, 1)).to(args.device)   # immediate reward avg
        self.mc_correction = torch.zeros((max_size, 1)).to(args.device)   # MC return avg

        self.zsa      = torch.zeros((max_size, zsa_dim)).to(args.device)   # SALE embeddings
        self.not_done = torch.zeros((max_size, 1)).to(args.device)

        # Priority array (shape (max_size, 1) for broadcast compatibility)
        self.prioritized = prioritized
        if prioritized:
            self.priority     = torch.zeros((max_size, 1), device=device)
            self.max_priority = 1

        self.normalize_actions = max_action if normalize_actions else 1

        # TER internal step counter
        self.t0 = 0
        self.t  = 0

    # -----------------------------------------------------------------------
    # EC: select suspect transitions
    # -----------------------------------------------------------------------

    def select(self):
        """Select the top-k highest-priority transitions for EC correction.

        For each selected transition ``i``, finds the ``k_NN`` nearest
        neighbours in SALE embedding space (excluding ``i`` itself), then
        computes their average immediate reward and MC return as the
        correction targets.

        Side effect: calls ``self.remove(idxs)`` — the selected transitions
        are physically removed from the conscious replay before being pushed
        to the unconscious replay by the caller.

        Returns
        -------
        tuple
            ``(state, action, next_state, reward, r_correction,
               mc_correction, not_done)`` tensors for the selected
            transitions, where ``r_correction`` and ``mc_correction``
            are the neighbourhood-averaged targets.
        """
        # Select indices with the k highest priorities
        idxs = self.priority.topk(k=min(self.args.k, self.size), largest=True, dim=0)[1]
        idxs = idxs[:, 0]

        # For each selected index, find k_NN nearest neighbours by SALE
        # embedding distance (L1), excluding the selected index itself
        sim_idxs = [
            (self.zsa[idx] - torch.cat((self.zsa[:idx], self.zsa[idx + 1:self.size])))
            .abs().mean(dim=1).topk(k=self.args.k_NN, largest=False)[1]
            for idx in idxs
        ]

        # Average neighbour rewards and MC returns as correction targets
        r_correction = torch.tensor([
            torch.tensor([self.reward[sim_idx] for sim_idx in sim_idxs[i]]).mean()
            for i in range(len(idxs))
        ]).unsqueeze(-1)

        mc_correction = torch.tensor([
            torch.tensor([self.mc_score[sim_idx] for sim_idx in sim_idxs[i]]).mean()
            for i in range(len(idxs))
        ]).unsqueeze(-1)

        to_correct = (
            self.state[idxs],
            self.action[idxs],
            self.next_state[idxs],
            self.reward[idxs],
            r_correction,
            mc_correction,
            self.not_done[idxs],
        )

        self.remove(idxs)
        return to_correct

    # -----------------------------------------------------------------------
    # EC: remove transitions
    # -----------------------------------------------------------------------

    def remove(self, idxs):
        """Remove transitions at ``idxs`` by shifting subsequent entries.

        Operates in-place: each removed row is replaced by shifting all rows
        after it one step forward, then zeroing the last slot.  Adjusts both
        ``self.size`` and ``self.ptr`` accordingly.

        Parameters
        ----------
        idxs:
            1-D integer tensor of indices to remove (must be sorted ascending
            for correctness).
        """
        for idx in idxs:
            for item in [self.state, self.action, self.next_state,
                         self.reward, self.mc_score, self.zsa,
                         self.not_done, self.priority]:
                item[idx:, :] = torch.cat((
                    item[idx + 1:, :],
                    torch.zeros((1, item.shape[1])).to(self.device),
                ))

        self.size -= len(idxs)
        self.ptr  -= len(idxs)

    # -----------------------------------------------------------------------
    # EC: apply correction and return corrected batch
    # -----------------------------------------------------------------------

    def fit(self):
        """Apply neighbourhood-consensus reward correction to all stored transitions.

        Blends the stored (noisy) reward and MC score with the correction
        targets using the shrinkage weight ``args.lmbda``:

            r_corrected = (1 - λ) * r + λ * r_correction

        Returns the full corrected buffer as a sampled batch, then clears the
        buffer via ``remove``.

        Returns
        -------
        tuple
            Full corrected transition batch (same format as ``sample()``).
        """
        idxs = range(self.size)

        # In-place reward correction (shrinkage blend)
        self.reward[:self.size, 0] = (
            (1 - self.args.lmbda) * self.reward[:self.size, 0]
            + self.args.lmbda * self.r_correction[idxs, 0]
        )
        self.mc_score[:self.size, 0] = (
            (1 - self.args.lmbda) * self.mc_score[:self.size, 0]
            + self.args.lmbda * self.mc_correction[idxs, 0]
        )

        sample = self.sample(ind=torch.arange(0, self.size, dtype=torch.int64, device=self.args.device))
        self.remove(idxs)
        return sample

    # -----------------------------------------------------------------------
    # Add transition
    # -----------------------------------------------------------------------

    def add(self, state, action, next_state, reward, r_correction, mc_correction,
            zsa, done, mc_score=None):
        """Insert a batch of transitions into the buffer.

        Parameters
        ----------
        state, action, next_state:
            Environment transition tensors of shape ``(B, dim)``.
        reward:
            Reward tensor of shape ``(B, 1)``.
        r_correction:
            Immediate-reward correction target (neighbourhood average),
            shape ``(B, 1)``.
        mc_correction:
            MC-return correction target, shape ``(B, 1)``.
        zsa:
            SALE state-action embedding, shape ``(B, zsa_dim)``.
        done:
            Episode-termination flags of shape ``(B,)`` or ``(B, 1)``.
        mc_score:
            Monte-Carlo return estimate; stored as ``mc_score`` if provided.
        """
        n = state.shape[0]

        self.state[self.ptr:self.ptr + n]      = state
        self.action[self.ptr:self.ptr + n]     = action / self.normalize_actions
        self.next_state[self.ptr:self.ptr + n] = next_state
        self.reward[self.ptr:self.ptr + n]     = reward
        self.r_correction[self.ptr:self.ptr + n]  = r_correction
        self.mc_correction[self.ptr:self.ptr + n] = mc_correction
        self.zsa[self.ptr:self.ptr + n]        = zsa
        self.not_done[self.ptr:self.ptr + n]   = 1.0 - done

        if mc_score is not None:
            self.mc_score[self.ptr:self.ptr + n] = mc_score

        if self.prioritized:
            self.priority[self.ptr:self.ptr + n] = self.max_priority

        self.ptr  = (self.ptr + n) % self.max_size
        self.size = min(self.size + n, self.max_size)

    # -----------------------------------------------------------------------
    # Sample mini-batch
    # -----------------------------------------------------------------------

    def sample(self, prioritized=False, ind=None):
        """Sample a mini-batch of transitions.

        Sampling mode is determined by the ``args.policy`` flag string:

        - ``ind`` provided  : use those exact indices.
        - ``AER``           : cosine-similarity neighbourhood sampling.
        - ``TER``           : terminal-biased sampling.
        - ``LABER``         : large-batch stochastic priority sampling.
        - ``REINFORCE``     : contiguous trajectory sampling.
        - ``PER/PSER/ReLO`` : stochastic priority sampling (cumsum + search).
        - default           : uniform random.

        Parameters
        ----------
        prioritized:
            Force stochastic priority sampling regardless of policy flag.
        ind:
            Pre-computed index tensor; bypasses all sampling logic.

        Returns
        -------
        tuple
            ``(state, action, log_policy, next_state, reward, mc_score,
               zsa, not_done)`` tensors of shape ``(batch_size, dim)``.
        """
        if ind is not None:
            self.ind = ind

        elif "AER" in self.args.policy:
            # Cosine-similarity neighbourhood sampling
            self.ind = np.random.randint(0, self.size,
                                         size=min(int(self.batch_size * self.args.lambda_aer), self.size),
                                         dtype=np.int64)
            sims   = F.cosine_similarity(self.next_state[self.ptr - 1, :], self.next_state[self.ind, :], dim=1)
            topk   = torch.topk(sims, k=self.batch_size, largest=True).indices.cpu()
            self.ind = self.ind[topk]

        elif "TER" in self.args.policy:
            # Terminal-biased sampling: mix terminal transitions with uniform random
            ter_size = int(self.batch_size * self.args.eta_ter)

            if self.t == 0:
                ter_inds = (torch.where(
                    self.not_done[self.args.max_ep_length_ter:self.size] == 0
                )[0][:ter_size] + self.args.max_ep_length_ter)
            else:
                self.ind[:ter_size] -= 1
                ter_inds = self.ind[:ter_size]

            rand_size = int(self.batch_size * (1 - self.args.eta_ter))
            rand_inds = torch.randint(0, self.size, (rand_size,), device=ter_inds.device)

            self.ind = torch.cat([ter_inds[:self.batch_size], rand_inds])[:self.batch_size]
            self.t   = 0 if self.t == self.args.max_ep_length_ter else self.t + 1

        elif "LABER" in self.args.policy:
            # Large-batch importance sampling (Lahire et al., 2022)
            self.ind = np.random.randint(0, self.size,
                                         size=min(self.args.batch_size_laber, self.size),
                                         dtype=np.int64)
            csum     = torch.cumsum(self.priority[self.ind], 0)
            val      = torch.rand(size=(self.batch_size,), device=self.device) * csum[-1]
            self.ind = torch.searchsorted(csum, val).cpu().data.numpy()

        elif "REINFORCE" in self.args.policy:
            # Contiguous trajectory window
            start    = random.randint(0, self.size - 1 - self.batch_size)
            self.ind = torch.arange(start, start + self.batch_size, dtype=torch.int64)

        elif prioritized or any(tag in self.args.policy for tag in ("PER", "PSER", "RELO")):
            # Stochastic proportional priority sampling
            csum     = torch.cumsum(self.priority[:self.size], 0)
            val      = torch.rand(size=(self.batch_size,), device=self.device) * csum[-1]
            self.ind = torch.searchsorted(csum, val).cpu().data.numpy()

        else:
            # Uniform random
            self.ind = np.random.randint(0, self.size,
                                         size=min(self.batch_size, self.size),
                                         dtype=np.int64)

        return (
            torch.tensor(self.state[self.ind],      dtype=torch.float, device=self.device),
            torch.tensor(self.action[self.ind],     dtype=torch.float, device=self.device),
            torch.tensor(self.log_policy[self.ind], dtype=torch.float, device=self.device),
            torch.tensor(self.next_state[self.ind], dtype=torch.float, device=self.device),
            torch.tensor(self.reward[self.ind],     dtype=torch.float, device=self.device),
            torch.tensor(self.mc_score[self.ind],   dtype=torch.float, device=self.device),
            torch.tensor(self.zsa[self.ind],        dtype=torch.float, device=self.device),
            torch.tensor(self.not_done[self.ind],   dtype=torch.float, device=self.device),
        )

    # -----------------------------------------------------------------------
    # Priority management
    # -----------------------------------------------------------------------

    def update_priority(self, priority: torch.Tensor):
        """Overwrite priorities for the most recently sampled indices.

        Parameters
        ----------
        priority:
            New priority values aligned with ``self.ind``, shape ``(batch,)``.
        """
        self.priority[self.ind] = priority.reshape(-1).detach()
        self.max_priority       = max(float(priority.max()), self.max_priority)

    def reset_max_priority(self):
        """Recompute ``max_priority`` from the current buffer contents.

        Called after a hard target-network sync to prevent stale maximums
        from biasing future priority assignments.
        """
        self.max_priority = float(self.priority[:self.size].max())

    # -----------------------------------------------------------------------
    # Offline dataset loading
    # -----------------------------------------------------------------------

    def load_D4RL(self, dataset: dict):
        """Load a D4RL offline dataset directly into the buffer tensors.

        Replaces the buffer's pre-allocated tensors with tensors created from
        the dataset arrays.  ``ptr`` is set to ``size`` so that subsequent
        ``add`` calls append correctly.

        Parameters
        ----------
        dataset:
            Dictionary returned by ``d4rl.qlearning_dataset(env)``, with keys
            ``observations``, ``actions``, ``next_observations``, ``rewards``,
            ``terminals``.
        """
        self.state      = torch.tensor(dataset['observations'],      dtype=torch.float, device=self.device)
        self.action     = torch.tensor(dataset['actions'],           dtype=torch.float, device=self.device)
        self.next_state = torch.tensor(dataset['next_observations'], dtype=torch.float, device=self.device)
        self.reward     = torch.tensor(dataset['rewards'].reshape(-1, 1), dtype=torch.float, device=self.device)
        self.not_done   = torch.tensor(1.0 - dataset['terminals'].reshape(-1, 1), dtype=torch.float, device=self.device)
        self.size       = self.state.shape[0]
        self.ptr        = self.size

        if self.prioritized:
            self.priority = torch.ones(self.size).to(self.device)
