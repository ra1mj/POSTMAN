"""Official FlashSAC off-policy agent (Holiday Robotics 2026, MIT License) in pure PyTorch.

Follows upstream FlashSAC commit ``87edc906`` architecture and update rules:
- Inverted-residual ``FlashSACBlock`` / ``EnsembleFlashSACBlock`` with pre-activation
  ``UnitBatchNorm`` and post-encoder ``UnitRMSNorm``;
- Weight normalization on all ``UnitLinear`` / norm modules after every optimizer step;
- Cross-batch concatenation ``[obs, next_obs]`` in actor/critic forwards;
- 101-bin categorical distributional Double-Q critic with running return scaling;
- Per-environment truncated Zeta correlated exploration noise + GPU n-step replay buffer.
"""

from __future__ import annotations

import dataclasses
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FlashSACConfig:
    """Hyperparameters for Asymmetric Vectorized FlashSAC."""

    actor_obs_dim: int
    critic_obs_dim: int
    action_dim: int
    seed: int = 42
    gamma: float = 0.985
    n_step: int = 3
    normalize_reward: bool = True
    normalized_g_max: float = 5.0

    actor_num_blocks: int = 2
    actor_hidden_dim: int = 256
    actor_expansion: int = 4
    actor_bc_alpha: float = 0.0
    actor_update_period: int = 2

    critic_num_blocks: int = 2
    critic_hidden_dim: int = 512
    critic_expansion: int = 4
    critic_num_bins: int = 101
    critic_target_tau: float = 0.01

    temp_initial_value: float = 0.002
    temp_target_sigma: float = 0.12

    lr_init: float = 3.0e-4
    lr_peak: float = 3.0e-4
    lr_end: float = 1.5e-4
    lr_warmup_steps: int = 100
    lr_decay_steps: int = 12_000

    noise_zeta_mu: float = 2.0
    noise_zeta_max: int = 6

    buffer_max_length: int = 1_500_000
    buffer_min_length: int = 32_768
    sample_batch_size: int = 2048

    amp_dtype: str = "bfloat16"


def _safe_tanh_log_det_jacobian(x: torch.Tensor) -> torch.Tensor:
    return 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x))


class UnitLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.w = nn.Linear(in_dim, out_dim, bias=False)
        nn.init.orthogonal_(self.w.weight, gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w(x)

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.w.weight.copy_(F.normalize(self.w.weight, dim=-1, eps=1e-8))


class UnitBatchNorm(nn.Module):
    running_mean: torch.Tensor
    running_var: torch.Tensor

    def __init__(self, dim: int, momentum: float = 0.01, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.register_buffer("running_mean", torch.zeros(dim))
        self.register_buffer("running_var", torch.ones(dim))
        self.momentum = momentum
        self.eps = eps

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        return F.batch_norm(
            x,
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            training=training,
            momentum=self.momentum,
            eps=self.eps,
        )

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        scale, bias = self.weight.data, self.bias.data
        sqsum = torch.sum(scale * scale + bias * bias, dim=-1, keepdim=True)
        factor = math.sqrt(scale.shape[-1]) * torch.rsqrt(sqsum + 1e-8)
        scale.copy_(scale * factor)
        bias.copy_(bias * factor)


class UnitRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * rms) * self.weight

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        scale = self.weight.data
        sqsum = torch.sum(scale * scale, dim=-1, keepdim=True)
        factor = math.sqrt(scale.shape[-1]) * torch.rsqrt(sqsum + 1e-8)
        scale.copy_(scale * factor)


class FlashSACEmbedder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.norm = UnitBatchNorm(in_dim)
        self.w = UnitLinear(in_dim, hidden_dim)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        return self.w(self.norm(x, training=training))


class FlashSACBlock(nn.Module):
    def __init__(self, hidden_dim: int, expansion: int = 4):
        super().__init__()
        self.w1 = UnitLinear(hidden_dim, hidden_dim * expansion)
        self.w2 = UnitLinear(hidden_dim * expansion, hidden_dim)
        self.norm1 = UnitBatchNorm(hidden_dim * expansion)
        self.norm2 = UnitBatchNorm(hidden_dim)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        residual = x
        h = F.relu(self.norm1(self.w1(x), training=training))
        h = F.relu(self.norm2(self.w2(h), training=training))
        return h + residual


class NormalTanhPolicy(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        log_std_min: float = -5.0,
        log_std_max: float = -1.2,
    ):
        super().__init__()
        self.mean_w = UnitLinear(hidden_dim, action_dim)
        self.mean_bias = nn.Parameter(torch.zeros(action_dim))
        self.std_w = UnitLinear(hidden_dim, action_dim)
        self.std_bias = nn.Parameter(torch.zeros(action_dim))
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def get_mean_and_std(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = F.linear(x, self.mean_w.w.weight, self.mean_bias)
        raw_ls = F.linear(x, self.std_w.w.weight, self.std_bias)
        log_std = self.log_std_min + (self.log_std_max - self.log_std_min) * 0.5 * (
            1.0 + torch.tanh(raw_ls)
        )
        return mean, torch.exp(log_std)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, std = self.get_mean_and_std(x)
        dist = torch.distributions.Normal(mean.float(), std.float())
        raw_action = dist.rsample()
        tanh_action = torch.tanh(raw_action)
        log_prob = (dist.log_prob(raw_action) - _safe_tanh_log_det_jacobian(raw_action)).sum(dim=-1)
        return tanh_action, log_prob


class FlashSACActor(nn.Module):
    def __init__(
        self,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        action_dim: int,
        expansion: int = 4,
    ):
        super().__init__()
        self.embedder = FlashSACEmbedder(input_dim, hidden_dim)
        self.encoder = nn.ModuleList(
            [FlashSACBlock(hidden_dim, expansion=expansion) for _ in range(num_blocks)]
        )
        self.post_norm = UnitRMSNorm(hidden_dim)
        self.predictor = NormalTanhPolicy(hidden_dim, action_dim)

    def _encode(self, obs: torch.Tensor, training: bool) -> torch.Tensor:
        x = self.embedder(obs, training=training)
        for block in self.encoder:
            x = block(x, training=training)
        return self.post_norm(x)

    def get_mean_and_std(
        self, obs: torch.Tensor, training: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.predictor.get_mean_and_std(self._encode(obs, training=training))

    def forward(self, obs: torch.Tensor, training: bool) -> tuple[torch.Tensor, torch.Tensor]:
        return self.predictor(self._encode(obs, training=training))


class EnsembleUnitLinear(nn.Module):
    def __init__(self, num_ensemble: int, in_dim: int, out_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_ensemble, out_dim, in_dim))
        for i in range(num_ensemble):
            nn.init.orthogonal_(self.weight.data[i], gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("nbi,noi->nbo", x, self.weight)

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.weight.copy_(F.normalize(self.weight, dim=-1, eps=1e-8))


class EnsembleUnitBatchNorm(nn.Module):
    running_mean: torch.Tensor
    running_var: torch.Tensor

    def __init__(self, num_ensemble: int, dim: int, momentum: float = 0.01, eps: float = 1e-5):
        super().__init__()
        self.momentum = momentum
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_ensemble, dim))
        self.bias = nn.Parameter(torch.zeros(num_ensemble, dim))
        self.register_buffer("running_mean", torch.zeros(num_ensemble, dim))
        self.register_buffer("running_var", torch.ones(num_ensemble, dim))

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        if training:
            mean = x.mean(dim=1, keepdim=True)
            var = x.var(dim=1, correction=0, keepdim=True)
            with torch.no_grad():
                bsz = max(int(x.shape[1]), 2)
                self.running_mean.lerp_(mean.squeeze(1).float(), self.momentum)
                self.running_var.lerp_((var.squeeze(1) * (bsz / (bsz - 1))).float(), self.momentum)
            x = (x - mean) * torch.rsqrt(var + self.eps)
        else:
            x = (x - self.running_mean.unsqueeze(1)) * torch.rsqrt(
                self.running_var.unsqueeze(1) + self.eps
            )
        return x * self.weight.unsqueeze(1) + self.bias.unsqueeze(1)

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        scale, bias = self.weight.data, self.bias.data
        sqsum = torch.sum(scale * scale + bias * bias, dim=-1, keepdim=True)
        factor = math.sqrt(scale.shape[-1]) * torch.rsqrt(sqsum + 1e-8)
        scale.copy_(scale * factor)
        bias.copy_(bias * factor)


class EnsembleUnitRMSNorm(nn.Module):
    def __init__(self, num_ensemble: int, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_ensemble, dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return (x * rms) * self.weight.unsqueeze(1)

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        scale = self.weight.data
        sqsum = torch.sum(scale * scale, dim=-1, keepdim=True)
        factor = math.sqrt(scale.shape[-1]) * torch.rsqrt(sqsum + 1e-8)
        scale.copy_(scale * factor)


class EnsembleFlashSACEmbedder(nn.Module):
    def __init__(self, num_ensemble: int, in_dim: int, hidden_dim: int):
        super().__init__()
        self.norm = EnsembleUnitBatchNorm(num_ensemble, in_dim)
        self.w = EnsembleUnitLinear(num_ensemble, in_dim, hidden_dim)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        return self.w(self.norm(x, training=training))


class EnsembleFlashSACBlock(nn.Module):
    def __init__(self, num_ensemble: int, hidden_dim: int, expansion: int = 4):
        super().__init__()
        self.w1 = EnsembleUnitLinear(num_ensemble, hidden_dim, hidden_dim * expansion)
        self.w2 = EnsembleUnitLinear(num_ensemble, hidden_dim * expansion, hidden_dim)
        self.norm1 = EnsembleUnitBatchNorm(num_ensemble, hidden_dim * expansion)
        self.norm2 = EnsembleUnitBatchNorm(num_ensemble, hidden_dim)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        residual = x
        h = F.relu(self.norm1(self.w1(x), training=training))
        h = F.relu(self.norm2(self.w2(h), training=training))
        return h + residual


class EnsembleCategoricalValue(nn.Module):
    bin_values: torch.Tensor

    def __init__(
        self, num_ensemble: int, hidden_dim: int, num_bins: int, min_v: float, max_v: float
    ):
        super().__init__()
        self.w = EnsembleUnitLinear(num_ensemble, hidden_dim, num_bins)
        self.bias = nn.Parameter(torch.zeros(num_ensemble, num_bins))
        self.register_buffer(
            "bin_values",
            torch.linspace(min_v, max_v, steps=num_bins, dtype=torch.float32).reshape(1, 1, -1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.w(x) + self.bias.unsqueeze(1)
        log_prob = F.log_softmax(logits.float(), dim=-1)
        q_val = torch.sum(torch.exp(log_prob) * self.bin_values, dim=-1)
        return q_val, log_prob


class FlashSACDoubleCritic(nn.Module):
    def __init__(
        self,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        num_bins: int,
        min_v: float,
        max_v: float,
        num_qs: int = 2,
        expansion: int = 4,
    ):
        super().__init__()
        self.num_qs = num_qs
        self.embedder = EnsembleFlashSACEmbedder(num_qs, input_dim, hidden_dim)
        self.encoder = nn.ModuleList(
            [
                EnsembleFlashSACBlock(num_qs, hidden_dim, expansion=expansion)
                for _ in range(num_blocks)
            ]
        )
        self.post_norm = EnsembleUnitRMSNorm(num_qs, hidden_dim)
        self.predictor = EnsembleCategoricalValue(num_qs, hidden_dim, num_bins, min_v, max_v)

    def forward(
        self, obs: torch.Tensor, actions: torch.Tensor, training: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat((obs, actions), dim=-1).unsqueeze(0).expand(self.num_qs, -1, -1)
        x = self.embedder(x, training=training)
        for block in self.encoder:
            x = block(x, training=training)
        return self.predictor(self.post_norm(x))


class RewardNormalizer:
    """Running discounted-return variance normalizer preventing categorical bin overflow."""

    def __init__(
        self, num_envs: int, gamma: float, g_max: float, device: torch.device, eps: float = 1e-8
    ):
        self.gamma = gamma
        self.g_max = g_max
        self.eps = eps
        self.device = device
        self.g_r = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.g_r_max = torch.zeros(1, dtype=torch.float32, device=device)
        self.mean = torch.zeros(1, dtype=torch.float32, device=device)
        self.var = torch.ones(1, dtype=torch.float32, device=device)
        self.count = torch.tensor(1e-4, dtype=torch.float32, device=device)

    @torch.no_grad()
    def update(self, reward: torch.Tensor, done: torch.Tensor) -> None:
        self.g_r = self.gamma * (1.0 - done) * self.g_r + reward
        p99 = torch.quantile(self.g_r.abs(), 0.99)
        self.g_r_max = torch.maximum(0.9995 * self.g_r_max, p99)
        s_mean = self.g_r.mean()
        s_var = self.g_r.var(unbiased=False)
        s_count = float(self.g_r.numel())
        delta = s_mean - self.mean
        tot = self.count + s_count
        ratio = s_count / tot
        m2 = (
            self.var * (self.count + self.eps)
            + s_var * s_count
            + delta.square() * self.count * ratio
        )
        self.mean = self.mean + delta * ratio
        self.var = m2 / tot
        self.count = tot

    def scale(self, rewards: torch.Tensor) -> torch.Tensor:
        denom = torch.maximum(torch.sqrt(self.var + self.eps), self.g_r_max / self.g_max).clamp(
            min=1e-4
        )
        return rewards / denom

    def state_dict(self) -> dict[str, Any]:
        return {
            "g_r_max": self.g_r_max.cpu(),
            "mean": self.mean.cpu(),
            "var": self.var.cpu(),
            "count": self.count.cpu(),
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.g_r_max.copy_(sd["g_r_max"].to(self.device))
        self.mean.copy_(sd["mean"].to(self.device))
        self.var.copy_(sd["var"].to(self.device))
        self.count.copy_(sd["count"].to(self.device))


class GpuNStepReplayBuffer:
    """Device-resident circular n-step experience replay buffer for vectorized envs."""

    def __init__(self, cfg: FlashSACConfig, device: torch.device):
        m = cfg.buffer_max_length
        self.capacity = m
        self.min_length = cfg.buffer_min_length
        self.batch_size = cfg.sample_batch_size
        self.n_step = cfg.n_step
        self.gamma = cfg.gamma
        self.device = device

        self.actor_obs = torch.empty((m, cfg.actor_obs_dim), dtype=torch.float32, device=device)
        self.critic_obs = torch.empty((m, cfg.critic_obs_dim), dtype=torch.float32, device=device)
        self.next_actor_obs = torch.empty(
            (m, cfg.actor_obs_dim), dtype=torch.float32, device=device
        )
        self.next_critic_obs = torch.empty(
            (m, cfg.critic_obs_dim), dtype=torch.float32, device=device
        )
        self.actions = torch.empty((m, cfg.action_dim), dtype=torch.float32, device=device)
        self.rewards = torch.empty((m,), dtype=torch.float32, device=device)
        self.terminateds = torch.empty((m,), dtype=torch.float32, device=device)
        self.n_steps = torch.empty((m,), dtype=torch.float32, device=device)

        self._queue: deque[dict[str, torch.Tensor]] = deque(maxlen=self.n_step)
        self.size = 0
        self.cursor = 0

    @torch.no_grad()
    def add(
        self,
        *,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        next_actor_obs: torch.Tensor,
        next_critic_obs: torch.Tensor,
    ) -> None:
        self._queue.append(
            {
                "actor_obs": actor_obs.detach(),
                "critic_obs": critic_obs.detach(),
                "action": action.detach(),
                "reward": reward.detach(),
                "terminated": terminated.detach().float(),
                "done": (terminated.bool() | truncated.bool()).float(),
                "next_actor_obs": next_actor_obs.detach(),
                "next_critic_obs": next_critic_obs.detach(),
            }
        )
        if len(self._queue) < self.n_step:
            return

        first = self._queue[0]
        cum_r = torch.zeros_like(first["reward"])
        disc = torch.ones_like(first["reward"])
        active = torch.ones_like(first["done"])
        n_term = torch.zeros_like(first["terminated"])
        n_next_a = first["next_actor_obs"].clone()
        n_next_c = first["next_critic_obs"].clone()
        eff_n = torch.zeros_like(first["reward"])

        for tr in self._queue:
            cum_r = cum_r + active * disc * tr["reward"]
            eff_n = eff_n + active
            done_now = (active > 0.5) & (tr["done"] > 0.5)
            n_term = torch.where(done_now, tr["terminated"], n_term)
            n_next_a = torch.where(active[:, None] > 0.5, tr["next_actor_obs"], n_next_a)
            n_next_c = torch.where(active[:, None] > 0.5, tr["next_critic_obs"], n_next_c)
            active = active * (1.0 - tr["done"])
            disc = disc * self.gamma

        n_add = int(first["reward"].shape[0])
        end = self.cursor + n_add
        if end <= self.capacity:
            idx: Any = slice(self.cursor, end)
        else:
            idx = (torch.arange(n_add, device=self.device) + self.cursor) % self.capacity

        self.actor_obs[idx] = first["actor_obs"]
        self.critic_obs[idx] = first["critic_obs"]
        self.actions[idx] = first["action"]
        self.rewards[idx] = cum_r
        self.terminateds[idx] = n_term
        self.n_steps[idx] = eff_n
        self.next_actor_obs[idx] = n_next_a
        self.next_critic_obs[idx] = n_next_c

        self.size = min(self.size + n_add, self.capacity)
        self.cursor = (self.cursor + n_add) % self.capacity

    def can_sample(self) -> bool:
        return self.size >= self.min_length

    def sample(self) -> dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (self.batch_size,), device=self.device)
        return {
            "actor_obs": self.actor_obs[idx],
            "critic_obs": self.critic_obs[idx],
            "action": self.actions[idx],
            "reward": self.rewards[idx],
            "terminated": self.terminateds[idx],
            "n_steps": self.n_steps[idx],
            "next_actor_obs": self.next_actor_obs[idx],
            "next_critic_obs": self.next_critic_obs[idx],
        }


class PerEnvZetaNoise:
    """Truncated Zeta(mu, max_n) correlated action exploration noise independently per env."""

    def __init__(self, num_envs: int, action_dim: int, mu: float, max_n: int, device: torch.device):
        ns = torch.arange(1, max_n + 1, dtype=torch.float32, device=device)
        pmf = ns.pow(-mu)
        pmf = pmf / pmf.sum()
        self.cdf = torch.cumsum(pmf, dim=0)
        self.cdf[-1] = 1.0
        self.noise = torch.randn((num_envs, action_dim), device=device)
        self.count = torch.zeros(num_envs, dtype=torch.int32, device=device)
        self.length = torch.ones(num_envs, dtype=torch.int32, device=device)
        self.device = device

    @torch.no_grad()
    def sample(
        self, mean: torch.Tensor, std: torch.Tensor, done_mask: torch.Tensor
    ) -> torch.Tensor:
        reinit = done_mask.bool() | (self.count == 0) | (self.count >= self.length)
        new_noise = torch.randn_like(mean)
        u = torch.rand((mean.shape[0], 1), device=self.device)
        new_len = (torch.argmax((u < self.cdf[None]).to(torch.int32), dim=-1) + 1).to(torch.int32)
        self.noise = torch.where(reinit[:, None], new_noise, self.noise)
        self.length = torch.where(reinit, new_len, self.length)
        self.count = torch.where(reinit, 0, self.count) + 1
        return torch.tanh(mean + std * self.noise)


def _normalize_module_weights(module: nn.Module) -> None:
    for sub in module.modules():
        if hasattr(sub, "normalize_parameters") and callable(sub.normalize_parameters):
            sub.normalize_parameters()


def _compute_categorical_td_target(
    target_log_probs: torch.Tensor,
    reward: torch.Tensor,
    terminated: torch.Tensor,
    next_actor_entropy: torch.Tensor,
    gamma_n: torch.Tensor,
    num_bins: int,
    min_v: float,
    max_v: float,
) -> torch.Tensor:
    bin_width = (max_v - min_v) / (num_bins - 1)
    bin_values = torch.linspace(
        min_v, max_v, num_bins, device=target_log_probs.device, dtype=torch.float32
    ).view(1, -1)
    target_z = reward[:, None] + gamma_n[:, None] * (bin_values - next_actor_entropy[:, None]) * (
        1.0 - terminated[:, None]
    )
    target_z = target_z.clamp(min_v, max_v)
    b = (target_z - min_v) / bin_width
    lo = torch.floor(b).long()
    hi = torch.clamp(lo + 1, 0, num_bins - 1)
    frac = b - lo.float()
    probs_exp = target_log_probs.exp()
    out = torch.zeros_like(probs_exp)
    out.scatter_add_(1, lo, probs_exp * (1.0 - frac))
    out.scatter_add_(1, hi, probs_exp * frac)
    return out


class FlashSACAgent:
    """Complete asymmetric vectorized FlashSAC learner + inference wrapper."""

    def __init__(self, cfg: FlashSACConfig, *, num_envs: int, device: str | torch.device):
        self.cfg = cfg
        self.device = torch.device(device)
        torch.manual_seed(cfg.seed)

        self.target_entropy = (
            0.5 * cfg.action_dim * math.log(2.0 * math.pi * math.e * (cfg.temp_target_sigma**2))
        )
        min_v, max_v = -cfg.normalized_g_max, cfg.normalized_g_max

        self.actor = FlashSACActor(
            cfg.actor_num_blocks,
            cfg.actor_obs_dim,
            cfg.actor_hidden_dim,
            cfg.action_dim,
            expansion=cfg.actor_expansion,
        ).to(self.device)
        self.critic = FlashSACDoubleCritic(
            cfg.critic_num_blocks,
            cfg.critic_obs_dim + cfg.action_dim,
            cfg.critic_hidden_dim,
            cfg.critic_num_bins,
            min_v,
            max_v,
            expansion=cfg.critic_expansion,
        ).to(self.device)
        self.target_critic = FlashSACDoubleCritic(
            cfg.critic_num_blocks,
            cfg.critic_obs_dim + cfg.action_dim,
            cfg.critic_hidden_dim,
            cfg.critic_num_bins,
            min_v,
            max_v,
            expansion=cfg.critic_expansion,
        ).to(self.device)
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.log_temp = nn.Parameter(
            torch.tensor([math.log(cfg.temp_initial_value)], device=self.device)
        )

        _normalize_module_weights(self.actor)
        _normalize_module_weights(self.critic)
        _normalize_module_weights(self.target_critic)

        use_fused = self.device.type == "cuda" and torch.cuda.is_available()
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_peak, fused=use_fused)
        self.critic_opt = torch.optim.Adam(
            self.critic.parameters(), lr=cfg.lr_peak, fused=use_fused
        )
        self.temp_opt = torch.optim.Adam([self.log_temp], lr=1.5e-3, fused=use_fused)

        def _lr_mult(step: int) -> float:
            if step < cfg.lr_warmup_steps and cfg.lr_warmup_steps > 0:
                return (
                    cfg.lr_init + (cfg.lr_peak - cfg.lr_init) * (step / cfg.lr_warmup_steps)
                ) / cfg.lr_peak
            prog = min(1.0, max(0.0, (step - cfg.lr_warmup_steps) / max(1, cfg.lr_decay_steps)))
            cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
            return (cfg.lr_end + (cfg.lr_peak - cfg.lr_end) * cosine) / cfg.lr_peak

        self.schedulers = (
            torch.optim.lr_scheduler.LambdaLR(self.actor_opt, _lr_mult),
            torch.optim.lr_scheduler.LambdaLR(self.critic_opt, _lr_mult),
            torch.optim.lr_scheduler.LambdaLR(self.temp_opt, _lr_mult),
        )
        self.reward_norm = RewardNormalizer(num_envs, cfg.gamma, cfg.normalized_g_max, self.device)
        self.buffer = GpuNStepReplayBuffer(cfg, self.device)
        self.noise = PerEnvZetaNoise(
            num_envs, cfg.action_dim, cfg.noise_zeta_mu, cfg.noise_zeta_max, self.device
        )
        self.update_step = 0

        if self.device.type == "cuda" and cfg.amp_dtype in ("bfloat16", "float16"):
            self._use_amp = True
            self._amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bfloat16" else torch.float16
            self._scaler = (
                torch.amp.GradScaler("cuda", enabled=True) if cfg.amp_dtype == "float16" else None
            )
        else:
            self._use_amp = False
            self._amp_dtype = torch.float32
            self._scaler = None

    @torch.no_grad()
    def act_training(self, actor_obs: torch.Tensor, done_mask: torch.Tensor) -> torch.Tensor:
        mean, std = self.actor.get_mean_and_std(actor_obs.to(self.device), training=False)
        return self.noise.sample(mean.float(), std.float(), done_mask.to(self.device))

    @torch.no_grad()
    def act_inference(self, actor_obs: torch.Tensor) -> torch.Tensor:
        mean, _ = self.actor.get_mean_and_std(actor_obs.to(self.device), training=False)
        return torch.tanh(mean.float())

    def store_transition(
        self,
        *,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        next_actor_obs: torch.Tensor,
        next_critic_obs: torch.Tensor,
    ) -> None:
        self.buffer.add(
            actor_obs=actor_obs,
            critic_obs=critic_obs,
            action=action,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            next_actor_obs=next_actor_obs,
            next_critic_obs=next_critic_obs,
        )
        if self.cfg.normalize_reward:
            done = (terminated.bool() | truncated.bool()).float()
            self.reward_norm.update(reward.detach(), done)

    def can_update(self) -> bool:
        return self.buffer.can_sample()

    def _step_opt(self, opt: torch.optim.Optimizer, loss: torch.Tensor) -> None:
        opt.zero_grad(set_to_none=True)
        if self._scaler is not None:
            self._scaler.scale(loss).backward()
            self._scaler.step(opt)
            self._scaler.update()
        else:
            loss.backward()
            opt.step()

    def update(self) -> dict[str, float]:
        batch = self.buffer.sample()
        reward = (
            self.reward_norm.scale(batch["reward"])
            if self.cfg.normalize_reward
            else batch["reward"]
        )
        cfg = self.cfg
        info: dict[str, float] = {}
        do_actor = (self.update_step % cfg.actor_update_period) == 0

        if do_actor:
            with torch.autocast(
                device_type=self.device.type, dtype=self._amp_dtype, enabled=self._use_amp
            ):
                # Cross-batch BN statistics across current + next actor observations
                a_all = torch.cat((batch["actor_obs"], batch["next_actor_obs"]), dim=0)
                acts_all, lp_all = self.actor(a_all, training=True)
                acts = acts_all.chunk(2, dim=0)[0]
                log_prob = lp_all.chunk(2, dim=0)[0]

                self.critic.requires_grad_(False)
                qs, _ = self.critic(batch["critic_obs"], acts, training=False)
                q_min = torch.minimum(qs[0], qs[1])
                self.critic.requires_grad_(True)

                temp = torch.exp(self.log_temp).detach()
                actor_loss = (log_prob * temp - q_min).mean()
                if cfg.actor_bc_alpha > 0.0:
                    bc_loss = (acts - batch["action"]).square().mean()
                    actor_loss = (
                        actor_loss + cfg.actor_bc_alpha * q_min.abs().mean().detach() * bc_loss
                    )

            self._step_opt(self.actor_opt, actor_loss)
            self.schedulers[0].step()
            _normalize_module_weights(self.actor)

            entropy = (-log_prob).mean().detach()
            temp_loss = torch.exp(self.log_temp) * (entropy - self.target_entropy)
            self.temp_opt.zero_grad(set_to_none=True)
            temp_loss.backward()
            self.temp_opt.step()
            self.schedulers[2].step()

            info["actor_loss"] = float(actor_loss.detach().item())
            info["entropy"] = float(entropy.item())
            info["temp"] = float(torch.exp(self.log_temp).detach().item())

        # Distributional critic update with cross-batch [obs, next_obs] concatenation
        with torch.autocast(
            device_type=self.device.type, dtype=self._amp_dtype, enabled=self._use_amp
        ):
            with torch.no_grad():
                next_acts, next_lp = self.actor(batch["next_actor_obs"], training=False)
                next_ent = torch.exp(self.log_temp) * next_lp
                obs_all = torch.cat((batch["critic_obs"], batch["next_critic_obs"]), dim=0)
                act_all = torch.cat((batch["action"], next_acts), dim=0)
                t_qs, t_lp = self.target_critic(obs_all, act_all, training=True)
                next_qs = t_qs.chunk(2, dim=1)[1]
                next_q_lp = t_lp.chunk(2, dim=1)[1]
                min_idx = next_qs.argmin(dim=0)
                sel_lp = torch.gather(
                    next_q_lp,
                    dim=0,
                    index=min_idx[None, :, None].expand(1, -1, cfg.critic_num_bins),
                )[0]
                gamma_n = cfg.gamma ** batch["n_steps"]
                target_probs = _compute_categorical_td_target(
                    sel_lp,
                    reward.float(),
                    batch["terminated"].float(),
                    next_ent.float(),
                    gamma_n.float(),
                    cfg.critic_num_bins,
                    -cfg.normalized_g_max,
                    cfg.normalized_g_max,
                )

            _, pred_lp_all = self.critic(obs_all, act_all, training=True)
            pred_lp = pred_lp_all.chunk(2, dim=1)[0]
            critic_loss = -(target_probs.unsqueeze(0) * pred_lp).sum(dim=-1).mean()

        self._step_opt(self.critic_opt, critic_loss)
        self.schedulers[1].step()
        _normalize_module_weights(self.critic)

        with torch.no_grad():
            t_params = list(self.target_critic.parameters())
            c_params = list(self.critic.parameters())
            torch._foreach_lerp_(t_params, c_params, cfg.critic_target_tau)
            _normalize_module_weights(self.target_critic)

        self.update_step += 1
        info["critic_loss"] = float(critic_loss.detach().item())
        return info

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": dataclasses.asdict(self.cfg),
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "target_critic": self.target_critic.state_dict(),
                "log_temp": self.log_temp.detach().cpu(),
                "reward_norm": self.reward_norm.state_dict(),
                "update_step": self.update_step,
            },
            path,
        )

    @classmethod
    def load(
        cls, path: Path, *, num_envs: int = 1, device: str | torch.device = "cpu"
    ) -> FlashSACAgent:
        ckpt = torch.load(Path(path), map_location=device, weights_only=False)
        cfg = FlashSACConfig(**ckpt["config"])
        agent = cls(cfg, num_envs=num_envs, device=device)
        agent.actor.load_state_dict(ckpt["actor"])
        agent.critic.load_state_dict(ckpt["critic"])
        agent.target_critic.load_state_dict(ckpt["target_critic"])
        with torch.no_grad():
            agent.log_temp.copy_(ckpt["log_temp"].to(agent.device))
        agent.reward_norm.load_state_dict(ckpt["reward_norm"])
        agent.update_step = int(ckpt["update_step"])
        return agent
