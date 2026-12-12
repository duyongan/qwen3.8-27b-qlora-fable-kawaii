# -*- coding: utf-8 -*-
"""GRPO math: group-relative advantages and the token-level clipped objective.

Shapes
------
rewards       [N]                 N = prompts_per_step * G
group_size    G
logp          [M]                 selected assistant tokens
old_logp      [M]                 same positions, detached
advantages    [M]                 the rollout's scalar advantage, expanded
mask          [M] bool
ref_logp      [M]                 optional reference policy

The loss is returned as per-token summands; the trainer divides the sum by the
global number of supervised tokens across ranks (the same exact-normalization
scheme as the SFT run).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class GRPOStats:
    loss_sum: float
    n_tokens: int
    approx_kl: float
    clip_fraction: float
    ratio_mean: float


def group_advantages(rewards: torch.Tensor, group_size: int, eps: float = 1e-6) -> torch.Tensor:
    """Population-std group normalization; an all-equal group gets zero."""
    if rewards.numel() % group_size != 0:
        raise ValueError(f"rewards={rewards.numel()} not divisible by G={group_size}")
    r = rewards.reshape(-1, group_size).float()
    mean = r.mean(dim=1, keepdim=True)
    std = r.std(dim=1, unbiased=False, keepdim=True)
    adv = (r - mean) / (std + eps)
    adv = torch.where(std <= eps, torch.zeros_like(adv), adv)
    return adv.reshape(-1)


def token_advantages(advantages: torch.Tensor, token_rollout_index: torch.Tensor) -> torch.Tensor:
    """Expand one scalar advantage per rollout to every selected token."""
    return advantages[token_rollout_index]


def grpo_token_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    adv: torch.Tensor,
    mask: torch.Tensor,
    clip_eps: float = 0.2,
) -> torch.Tensor:
    """Per-token clipped surrogate summands (negative objective)."""
    ratio = torch.exp(logp - old_logp)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    loss = -torch.min(surr1, surr2)
    return loss * mask.float()


def k3_kl(logp: torch.Tensor, ref_logp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """K3 estimator, per-token; caller applies beta."""
    log_ratio = ref_logp - logp
    return (torch.exp(log_ratio) - log_ratio - 1.0) * mask.float()


def compute_stats(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    loss_sum: float,
    n_tokens: int,
    clip_eps: float = 0.2,
) -> GRPOStats:
    with torch.no_grad():
        ratio = torch.exp(logp - old_logp)
        approx_kl = float((old_logp - logp).mean().item()) if logp.numel() else 0.0
        clip_fraction = (
            float(((ratio - 1.0).abs() > clip_eps).float().mean().item()) if ratio.numel() else 0.0
        )
        ratio_mean = float(ratio.mean().item()) if ratio.numel() else 1.0
    return GRPOStats(
        loss_sum=float(loss_sum),
        n_tokens=int(n_tokens),
        approx_kl=approx_kl,
        clip_fraction=clip_fraction,
        ratio_mean=ratio_mean,
    )


def _self_test():
    torch.manual_seed(0)
    rewards = torch.tensor([1.0, 2.0, 3.0, 4.0, 0.5, 0.5, 0.5, 0.5])
    adv = group_advantages(rewards, 4)
    expected = torch.tensor([-1.3416, -0.4472, 0.4472, 1.3416, 0.0, 0.0, 0.0, 0.0])
    assert torch.allclose(adv, expected, atol=1e-3), adv
    # ratio == 1 -> loss is exactly -adv
    logp = torch.zeros(4)
    old = torch.zeros(4)
    token_adv = torch.tensor([-1.0, 0.0, 1.0, 0.5])
    mask = torch.ones(4, dtype=torch.bool)
    loss = grpo_token_loss(logp, old, token_adv, mask, clip_eps=0.2)
    assert torch.allclose(loss, torch.tensor([1.0, 0.0, -1.0, -0.5])), loss
    # clipped branch: ratio 2, adv +1 -> min(2, 1.2) = 1.2; loss -1.2
    logp2 = torch.tensor([0.6931])
    old2 = torch.tensor([0.0])
    loss2 = grpo_token_loss(logp2, old2, torch.tensor([1.0]), torch.ones(1, dtype=torch.bool))
    assert abs(float(loss2.item()) + 1.2) < 1e-2, loss2
    # KL zero when equal
    kl = k3_kl(torch.zeros(3), torch.zeros(3), torch.ones(3, dtype=torch.bool))
    assert float(kl.abs().sum()) < 1e-6
    print("grpo self-test OK")
    print("advantages:", [round(float(x), 4) for x in adv])


if __name__ == "__main__":
    _self_test()
