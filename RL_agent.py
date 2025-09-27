import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import gym
# from gym.vector import AsyncVectorEnv
import time
import matplotlib.pyplot as plt
# import sys

deque = __import__('collections').deque
from typing import List, Tuple, Optional

# 1) Action-space helpers
from actions import ActionDecoder


from scheduler import Scheduler

# -----------------------------------------
# 1) Gym wrapper around Scheduler
# -----------------------------------------
class SchedulerEnv(gym.Env):
    def __init__(self, scheduler: Scheduler, action_decoder: ActionDecoder):
        super().__init__()
        self.scheduler = scheduler
        self.ActionDecoder = action_decoder

        # composite action space = (assign, delay)
        self.action_space = gym.spaces.Tuple((
            self.ActionDecoder.assign_space,
            self.ActionDecoder.delay_space
        ))

        dim = len(self.scheduler.build_state())
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(dim,), dtype=np.float32
        )

    def reset(self,
              *,
              seed: Optional[int] = None,
              options: Optional[dict] = None
    ) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        # self.scheduler.arrival.reset(seed)
        st = self.scheduler.reset()
        return np.array(st, dtype=np.float32), {}
##############
    def get_valid_mask(self) -> np.ndarray:
        """Boolean mask [A] of legal assign actions at the current state."""
        m = self.ActionDecoder.valid_assign_mask(self.scheduler)  # torch.bool or np
        m = m.detach().cpu().numpy() if hasattr(m, "detach") else np.asarray(m)
        if hasattr(m, "detach"):
            m = m.detach().cpu().numpy()
        else:
            m = np.asarray(m)
        return m.astype(bool)
####
    def render(self, mode='human'):
        self.scheduler.render(mode)

    def step(self, action: Tuple[int, int]
             ): #-> Tuple[np.ndarray, float, bool, dict]:
        assign_int, delay_int = action
        # print(assign_int, delay_int)

        # decode your two sub-actions
        cmd, core, slot = self.ActionDecoder.decode_assign(assign_int)
        # (delay_int is just the number of ticks to hold)
        # print(f'time:{self.scheduler.t}')

        state, reward, done, garbage, info = self.scheduler.step(
            (cmd, core, slot),
            delay_int
        )

        # print(np.array(state).shape)
        return np.array(state, dtype=np.float32), reward, done, False, info


class ActorCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        # SimpleModel-like trunk: state_dim → 512 → 256 (ReLU, no normalization)
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        # Heads sized off the 256-d feature
        self.policy_head = nn.Linear(256, action_dim)  # returns logits (not log_softmax)
        self.value_head  = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        logits = self.policy_head(h)              # shape: [B, action_dim]
        value  = self.value_head(h).squeeze(-1)   # shape: [B]
        return logits, value
#####################################################################

class A2CAgent:
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 lr: float = 1e-3,
                 gamma: float = 0.99):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.gamma = gamma

########################################################################################
    # def select_action(self,                    # the one with high overhead
    #                   state: np.ndarray,
    #                   valid_mask: List[bool]
    # ) -> Tuple[int, torch.Tensor, torch.Tensor]:
    #     s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
    #     logits, value = self.model(s)           # [1×A], [1]
    #     logits = logits[0]
    #     mask = torch.tensor(valid_mask, device=self.device)
    #     logits[~mask] = -1e9
    #     dist = torch.distributions.Categorical(logits=logits)
    #     a = dist.sample()
    #     return int(a.item()), dist.log_prob(a), value.squeeze(0)
##################################################################################################
    ### the one with low overhead
    def select_action(
            self,
            obs: torch.Tensor,
            mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        obs:    [N, S] or [1, S] state tensor (already on self.device)
        mask:   optional bool tensor of shape [N, A], True for legal actions

        Returns:
          actions:   [N] sampled action indices
          log_probs: [N] log-probabilities of those actions
          values:    [N] state-values V(s)
          entropies: [N] policy entropies
          logits:    [N, A] pre-softmax scores (after masking if used)
        """
        # Forward pass
        logits, values = self.model(obs)  # logits: [N, A], values: [N]
        logits = torch.nan_to_num(logits,
                                         nan=-1e9, posinf=+1e9, neginf=-1e9)

        # Apply mask if provided
        if mask is not None:
            # mask is True for valid, so invalidate others by -1e9
            logits = logits.masked_fill(~mask, float('-inf'))

        # Build distribution & sample
        dist = torch.distributions.Categorical(logits=logits)
        actions = dist.sample()  # [N]
        log_probs = dist.log_prob(actions)  # [N]
        entropies = dist.entropy()  # [N]

        return actions, log_probs, values, entropies, logits




class A2CTrainer:
    def __init__(self, agent, rollout_T,env, action_decoder: ActionDecoder):
        """
        assign_agent: your A2CAgent (with .gamma, .optimizer, .model, .device)
        """
        self.agent         = agent
        self.device        = agent.device
        self.env           = env
        self.ActionDecoder = action_decoder
        self.T = rollout_T
        # logs
        self.episode_rewards = []  # list of floats (per finished episode, across workers)
        self.episode_lengths = []  # list of ints
        self.loss_log = []  # list of tuples (total, policy, value, entropy)
    def _returns_advantages(
            self,
            rewards ,  # shape (T,)
            dones,  # shape (T,), bool
            values: torch.Tensor,  # shape (T,), on device
            next_value: float,  # scalar V(s_T) bootstrap
            gae_lambda: float = 0.95,  # <-- GAE λ (tune 0.90–0.97)
            device = "cpu"
    ) -> Tuple[torch.Tensor, torch.Tensor]:
                 ##

        gamma = self.agent.gamma
        T, N = rewards.shape
        adv = torch.zeros((T, N), device=device)
        lastgaelam = torch.zeros(N, device=device)

        for t in reversed(range(T)):
            next_nonterm = 1.0 - dones[t].float()
            next_value = next_value if t == T - 1 else values[t + 1]
            delta = rewards[t] + gamma * next_value * next_nonterm - values[t]
            lastgaelam = delta + gamma * gae_lambda * next_nonterm * lastgaelam
            adv[t] = lastgaelam
        ret = adv + values
        return adv, ret

    def optimize_(self,
                       log_probs,  # torch.Tensor shape (B,)
                       entropies,  # torch.Tensor shape (B,)
                       values,  # torch.Tensor shape (B,)
                       returns,  # torch.Tensor shape (B,)
                       advantages,  # torch.Tensor shape (B,)
                       entropy_coef=0.01,
                       value_coef=0.5):
        # Policy loss
        policy_loss = -(advantages.detach() * log_probs).mean()
        # Value loss
        # value_loss = advantages.pow(2).sum()
        value_loss = 1 * F.mse_loss(values, returns)
        # Entropy loss (to encourage exploration)
        entropy_loss = entropies.mean()
        # Total loss
        loss = policy_loss + (value_coef * value_loss) - (entropy_coef * entropy_loss)

        self.agent.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.agent.model.parameters(), max_norm=0.5)
        self.agent.optimizer.step()
        return loss.item(), policy_loss.item(), value_loss.item(), entropy_loss.item()

    def training_batch(self):

        device = self.device
        num_steps = 2715506



        N = self.env.num_envs
        obs, _ = self.env.reset()  # [N,S]
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
        step = 0
        # per-worker accumulators for episode logging
        ep_returns = np.zeros(N, dtype=np.float64)
        ep_lengths = np.zeros(N, dtype=np.int64)

        while step < num_steps:
            rewards = torch.zeros(self.T, N, device=self.device)
            dones = torch.zeros(self.T, N, dtype=torch.bool, device=self.device)
            values = torch.zeros(self.T, N, device=self.device)
            logps = torch.zeros(self.T, N, device=self.device)
            ents = torch.zeros(self.T, N, device=self.device)
            # collect one trajectory of length B
            for t in range(self.T):

                masks_list = self.env.call("get_valid_mask")  # list of N arrays [A]
                action_mask = torch.tensor(np.stack(masks_list), dtype=torch.bool, device=device)

                # 2) sample both heads + value
                acts, log_p, v, ent, _ = self.agent.select_action(
                    obs_t, mask= action_mask
                )
                values[t], logps[t], ents[t] = v, log_p, ent

                assign = acts.detach().cpu().numpy()  # [N]
                delay = np.zeros(N, dtype=np.int64)
                next_obs, r, terminated, truncated, infos = self.env.step((assign, delay))


                done = np.logical_or(terminated, truncated)
                r_np = np.array(r, dtype=np.float32)
                rewards[t] = torch.as_tensor(r_np, device=self.device, dtype=torch.float32)
                dones[t] = torch.as_tensor(done, device=self.device)




                # print(step)
                ep_returns += r_np
                ep_lengths += 1
                for i, d in enumerate(done):
                    if d:
                        self.episode_rewards.append(float(ep_returns[i]))
                        self.episode_lengths.append(int(ep_lengths[i]))
                        ep_returns[i] = 0.0
                        ep_lengths[i] = 0

                if done.any():

                    next_obs, _ = self.env.reset_done()

                obs_t = torch.tensor(next_obs, dtype=torch.float32, device=self.device)
                step += N
            with torch.no_grad():
                _, last_values = self.agent.model(obs_t)

                rets, advs = self._returns_advantages(rewards, dones, values, last_values)
            B = self.T * N
            adv_flat = advs.reshape(B)
            adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)
            loss, pol, val, ent= self.optimize_(log_probs=logps.reshape(B),
                           entropies=ents.reshape(B),
                           values=values.reshape(B),
                           returns=rets.reshape(B),
                           advantages=adv_flat)
            self.loss_log.append((loss, pol, val, ent))

                # return logs so you can plot/save
        return {
                    "episode_rewards": self.episode_rewards,
                    "episode_lengths": self.episode_lengths,
                    "losses": self.loss_log,  # list of (total, policy, value, entropy) per update
                }


def moving_avg(x, k=50):
    x = np.asarray(x, dtype=float)
    if len(x) == 0: return np.array([])
    k = max(1, min(k, len(x)))
    return np.convolve(x, np.ones(k) / k, mode="valid")

def loss_per_episode(loss_log, episodes_finished_per_update):
    # if you want a per-episode view of update losses, expand each update’s loss
    # by how many episodes finished in that update. Here we approximate with total dones per rollout:
    # (You can record `finished_this_update = int(dones.sum().item())` each update if you want this exactly.)
    total, policy, value, entropy = [], [], [], []
    # Fallback: assume at least 1 episode per update if you didn't record counts
    counts = episodes_finished_per_update if episodes_finished_per_update else [1]*len(loss_log)
    for (L, P, V, E), k in zip(loss_log, counts):
        total.extend([L]*k); policy.extend([P]*k); value.extend([V]*k); entropy.extend([E]*k)
    return {"total": total, "policy": policy, "value": value, "entropy": entropy}
