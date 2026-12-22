"""AutoLithium: two-phase self-adapting optimizer.

AutoLithium folds the Akumi v3 recipe into one optimizer:

* settle phase: AdamW with a launch-LR warmup followed by cosine decay to a
  near-zero floor (the recipe's stable first pass);
* explore phase: a fresh Automagic5-style optimizer at a reset LR, with the
  Householder-rotated Adafactor preconditioner, 1-buffer momentum and pooled
  cosine-SNR LR control (the recipe's detail pass).

The handover happens once at ``settle_fraction`` of the known step budget.
Settle optimizer state is discarded at the handover, matching a fresh stage-2
optimizer. The explore LR is bounded to ``max_explore_multiplier`` times the
launch LR so the adaptive controller cannot repeat the long-run weight
over-travel that Automagic5 showed in same-settings A/B runs.

The explore phase reuses the vendored Automagic5 implementation (MIT,
Copyright (c) 2024 Ostris, LLC, vendored from ostris/ai-toolkit). The phase
controller around it is Anima Studio's.
"""

import logging
import math
from typing import Any

import torch

from library.automagic5 import Automagic5

logger = logging.getLogger(__name__)


def _validate_schedule(
    *,
    total_steps: int,
    settle_fraction: float,
    warmup_fraction: float,
    settle_min_ratio: float,
    explore_lr_scale: float,
    max_explore_multiplier: float,
    adam_beta1: float,
    adam_beta2: float,
    adam_eps: float,
) -> None:
    if (
        isinstance(total_steps, bool)
        or not isinstance(total_steps, int)
        or total_steps < 1
    ):
        raise ValueError(f"total_steps ({total_steps}) must be a positive integer")
    if not 0.0 < settle_fraction < 1.0:
        raise ValueError(f"settle_fraction ({settle_fraction}) must be in (0, 1)")
    if not 0.0 <= warmup_fraction <= 1.0:
        raise ValueError(f"warmup_fraction ({warmup_fraction}) must be in [0, 1]")
    if not 0.0 <= settle_min_ratio <= 1.0:
        raise ValueError(f"settle_min_ratio ({settle_min_ratio}) must be in [0, 1]")
    if explore_lr_scale <= 0.0:
        raise ValueError(f"explore_lr_scale ({explore_lr_scale}) must be > 0")
    if max_explore_multiplier < explore_lr_scale:
        raise ValueError(
            f"max_explore_multiplier ({max_explore_multiplier}) must be >= "
            f"explore_lr_scale ({explore_lr_scale})"
        )
    for name, beta in (("adam_beta1", adam_beta1), ("adam_beta2", adam_beta2)):
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"{name} ({beta}) must be in [0, 1)")
    if adam_eps <= 0.0:
        raise ValueError(f"adam_eps ({adam_eps}) must be > 0")


class AutoLithium(Automagic5):
    """AdamW settle phase followed by a fresh Automagic5-style detail phase.

    The step budget is supplied by kohya's ``args.max_train_steps`` (the
    factory injects it as ``total_steps``). The handover occurs after
    ``round(total_steps * settle_fraction)`` optimizer steps, clamped so both
    phases get at least one step whenever the budget is at least two.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-6,
        min_lr: float = 1e-8,
        total_steps: int = 500,
        settle_fraction: float = 0.6,
        warmup_fraction: float = 0.04,
        settle_min_ratio: float = 0.0002,
        explore_lr_scale: float = 1.0,
        max_explore_multiplier: float = 3.0,
        adam_beta1: float = 0.9,
        adam_beta2: float = 0.999,
        adam_eps: float = 1e-8,
        **explore_options,
    ):
        fused = explore_options.pop("fused", False)
        if fused:
            raise ValueError(
                "AutoLithium always applies updates in step(); fused=True bypasses "
                "the trainer's grad clipping and the settle phase's state handling"
            )
        self._configure_phase_schedule(
            total_steps=total_steps,
            settle_fraction=settle_fraction,
            warmup_fraction=warmup_fraction,
            settle_min_ratio=settle_min_ratio,
            explore_lr_scale=explore_lr_scale,
            max_explore_multiplier=max_explore_multiplier,
            adam_beta1=adam_beta1,
            adam_beta2=adam_beta2,
            adam_eps=adam_eps,
        )
        super().__init__(
            params,
            lr=lr,
            min_lr=min_lr,
            max_lr=lr * self.max_explore_multiplier,
            fused=False,
            **explore_options,
        )
        self._init_group_learning_rates()
        logger.info(
            "AutoLithium: %d steps = %d settle (warmup %d) + %d explore; "
            "explore LR reset x%.3g, growth cap x%.3g",
            self.total_steps,
            self.settle_steps,
            self.warmup_steps,
            self.explore_steps,
            self.explore_lr_scale,
            self.max_explore_multiplier,
        )

    def _configure_phase_schedule(
        self,
        *,
        total_steps: int,
        settle_fraction: float,
        warmup_fraction: float,
        settle_min_ratio: float,
        explore_lr_scale: float,
        max_explore_multiplier: float,
        adam_beta1: float,
        adam_beta2: float,
        adam_eps: float,
    ) -> None:
        _validate_schedule(
            total_steps=total_steps,
            settle_fraction=settle_fraction,
            warmup_fraction=warmup_fraction,
            settle_min_ratio=settle_min_ratio,
            explore_lr_scale=explore_lr_scale,
            max_explore_multiplier=max_explore_multiplier,
            adam_beta1=adam_beta1,
            adam_beta2=adam_beta2,
            adam_eps=adam_eps,
        )
        self.total_steps = total_steps
        self.settle_fraction = float(settle_fraction)
        self.warmup_fraction = float(warmup_fraction)
        self.settle_min_ratio = float(settle_min_ratio)
        self.explore_lr_scale = float(explore_lr_scale)
        self.max_explore_multiplier = float(max_explore_multiplier)
        self.adam_beta1 = float(adam_beta1)
        self.adam_beta2 = float(adam_beta2)
        self.adam_eps = float(adam_eps)
        if total_steps == 1:
            self.settle_steps = 1
        else:
            planned = int(round(total_steps * self.settle_fraction))
            self.settle_steps = min(max(planned, 1), total_steps - 1)
        self.explore_steps = total_steps - self.settle_steps
        self.warmup_steps = min(
            self.settle_steps,
            max(0, int(round(total_steps * self.warmup_fraction))),
        )
        self.phase = "settle"
        self.settle_step = 0

    def _init_group_learning_rates(self) -> None:
        for group in self.param_groups:
            launch_lr = float(group["lr"])
            group["autolithium_launch_lr"] = launch_lr
            group["max_lr"] = launch_lr * self.max_explore_multiplier
            group["lr"] = self._settle_lr(launch_lr, 0)

    # -------------------------------------------------------------- schedule

    def _settle_lr(self, launch_lr: float, t: int) -> float:
        """LR for settle step ``t`` (0-based): linear warmup, cosine to floor."""
        if self.warmup_steps and t < self.warmup_steps:
            return launch_lr * (t + 1) / self.warmup_steps
        floor = launch_lr * self.settle_min_ratio
        span = self.settle_steps - self.warmup_steps - 1
        if span <= 0:
            progress = 0.0
        else:
            progress = min(1.0, (t - self.warmup_steps) / span)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return floor + (launch_lr - floor) * cosine

    # -------------------------------------------------------------- per-param

    @torch.no_grad()
    def _settle_update(self, p: torch.Tensor, group: dict) -> None:
        if p.grad is None:
            return
        if p.grad.is_sparse:
            raise RuntimeError("AutoLithium does not support sparse gradients.")
        grad = p.grad.detach()
        grad = grad.to(torch.float32) if grad.dtype != torch.float32 else grad.clone()
        grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

        state = self.state[p]
        if "exp_avg" not in state:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
            state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
        state["step"] += 1
        step = state["step"]
        m = state["exp_avg"]
        v = state["exp_avg_sq"]
        m.mul_(self.adam_beta1).add_(grad, alpha=1.0 - self.adam_beta1)
        v.mul_(self.adam_beta2).addcmul_(grad, grad, value=1.0 - self.adam_beta2)
        m_hat = m / (1.0 - self.adam_beta1**step)
        v_hat = v / (1.0 - self.adam_beta2**step)
        update = m_hat / (v_hat.sqrt() + self.adam_eps)

        launch_lr = float(group["autolithium_launch_lr"])
        lr = self._settle_lr(launch_lr, self.settle_step)
        p_fp32 = p.to(torch.float32) if p.dtype != torch.float32 else p
        weight_decay = group["weight_decay"]
        if weight_decay != 0.0:
            update.add_(p_fp32, alpha=weight_decay)
        if p.dtype == torch.float32:
            p.add_(update, alpha=-lr)
        else:
            p.copy_((p_fp32 + update * (-lr)).to(p.dtype))
        p.grad = None

    @torch.no_grad()
    def _update_param(self, p: torch.Tensor, group: dict) -> None:
        if self.phase == "settle":
            self._settle_update(p, group)
        else:
            super()._update_param(p, group)

    # ------------------------------------------------------------ phase votes

    def _apply_group_votes(self) -> None:
        if self.phase == "explore":
            super()._apply_group_votes()
            return
        self.settle_step += 1
        if self.settle_step < self.settle_steps:
            for group in self.param_groups:
                launch_lr = float(group["autolithium_launch_lr"])
                group["lr"] = self._settle_lr(launch_lr, self.settle_step)
            return
        self._start_explore()

    def _start_explore(self) -> None:
        self.phase = "explore"
        self.state.clear()
        for group in self.param_groups:
            launch_lr = float(group["autolithium_launch_lr"])
            group["lr"] = launch_lr * self.explore_lr_scale
            group["max_lr"] = launch_lr * self.max_explore_multiplier
        logger.info(
            "AutoLithium: settle complete at step %d; starting fresh explore phase "
            "at LR %.6g",
            self.settle_step,
            self.param_groups[0]["lr"] if self.param_groups else 0.0,
        )

    # ---------------------------------------------------------------- state

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        sd["autolithium"] = {
            "phase": self.phase,
            "settle_step": self.settle_step,
        }
        return sd

    def _restore_group_bounds(self) -> None:
        for group in self.param_groups:
            launch_lr = float(group.get("autolithium_launch_lr", group["lr"]))
            group["autolithium_launch_lr"] = launch_lr
            group["max_lr"] = launch_lr * self.max_explore_multiplier

    def _load_settle_state(self, state_dict: dict[str, Any]) -> None:
        torch.optim.Optimizer.load_state_dict(self, state_dict)
        for state in self.state.values():
            for key in ("exp_avg", "exp_avg_sq"):
                value = state.get(key)
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(torch.float32)
        self._rebuild_group_index()

    @staticmethod
    def _saved_phase(state_dict: dict[str, Any]) -> tuple[str, int | None]:
        meta = state_dict.get("autolithium")
        if isinstance(meta, dict):
            phase = meta.get("phase")
            if phase in ("settle", "explore"):
                settle_step = meta.get("settle_step")
                return phase, settle_step if isinstance(settle_step, int) else None
        states = state_dict.get("state", {})
        if any(isinstance(s, dict) and "recent_move" in s for s in states.values()):
            return "explore", None
        return "settle", None

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        phase, settle_step = self._saved_phase(state_dict)
        if phase == "explore":
            super().load_state_dict(state_dict)
        else:
            self._load_settle_state(state_dict)
        self.phase = phase
        if settle_step is not None:
            self.settle_step = settle_step
        elif phase == "explore":
            self.settle_step = self.settle_steps
        else:
            steps = [
                s.get("step")
                for s in self.state.values()
                if isinstance(s, dict) and isinstance(s.get("step"), int)
            ]
            self.settle_step = max(steps) if steps else 0
        self._restore_group_bounds()
