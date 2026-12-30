"""Training and validation."""

import logging
import os
from copy import deepcopy
from typing import Any, Optional

import numpy as np
import torch
import wandb
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from torch import Tensor, autocast
from torch import distributed as dist
from torch import nn
from torch.amp import GradScaler
from torch.nn.utils import clip_grad_norm_

from architecture.attention import get_subsequent_mask
from utils import (
    _StepLogRichHandler,
    broadcast_stop_flag,
    end_timer_and_log,
    get_batch,
    load_checkpoint,
    save_checkpoint,
    start_timer,
)


def train_and_validate(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    num_steps: int,
    batch_size: int,
    train_data: Tensor,
    val_data: Tensor,
    block_size: int,
    rank: int | torch.device,
    use_amp: bool,
    saving_dir_cp: str,
    resume_checkpoint: dict[str, Any] | None = None,
    lr_scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    log_freq_loss: int = 100,
    checkpoint_freq: Optional[int] = None,
    max_norm: Optional[float] = None,
    wandb_logging: bool = False,
    early_stopping_steps: Optional[int] = None,
) -> None:
    """
    Train and validate the model.

    Args:
        model: Model to train.
        optimizer: Optimizer to use.
        num_steps: Number of iterations to train.
        batch_size: Batch size.
        train_data: Training data.
        val_data: Validation data.
        block_size: Maximum context length.
        rank: Device on which the code is executed.
        use_amp: Whether to use automatic mixed precision.
        saving_dir_cp: Saving dir for the checkpoint.
        resume_checkpoint: Checkpoint from which training resumes.
        lr_scheduler: Learning rate scheduler.
        log_freq_loss: Frequency at which to log the loss.
        checkpoint_freq: Save an additional checkpoint
            "cp_step_<step>.pt" every this many steps, independently of
            logging; None disables it (only the best-val "cp.pt" is saved).
        max_norm: Maximum norm of the gradients.
        wandb_logging: API key for Weights & Biases.
        early_stopping_steps: Stop training if the mean val loss has not
            improved over the best (min) val loss within this many steps;
            None disables early stopping. The decision is made on rank 0
            (or the single process) and broadcast to all ranks in DDP.
    """
    train_losses, val_losses = [], []
    stop_now = False
    if resume_checkpoint is None:
        min_val_loss = float("inf")
        steps_since_improvement = 0
        start_step = 0
        last_val_loss = None
    else:
        min_val_loss = resume_checkpoint["min_val_loss"]
        steps_since_improvement = resume_checkpoint["steps_since_improvement"]
        start_step = resume_checkpoint["step"]
        last_val_loss = resume_checkpoint["val_loss"]
        logging.info(
            f"Resuming training from step {start_step}: Training will be performed "
            f"until step {num_steps}."
        )
    initial_min_val_loss = min_val_loss
    train_loss = 0.0
    checkpoint: dict[str, Any] | None = None

    console = Console()
    show_progress = rank in [0, torch.device("cpu")]
    if show_progress:
        console.print(
            Panel(
                f"steps={num_steps}  batch={batch_size}  block={block_size}",
                title="training run",
                border_style="blue",
            )
        )
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]training[/]"),
        BarColumn(bar_width=30, complete_style="red", finished_style="red"),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        disable=not show_progress,
    )
    progress.start()
    if show_progress and console.is_terminal:
        # replace the plain console handler with a rich one bound to the same
        # console as the bar, so log lines are rendered above the live bar:
        root_logger = logging.getLogger()
        for handler in [
            h
            for h in root_logger.handlers
            if isinstance(h, logging.StreamHandler)
            and not isinstance(h, logging.FileHandler)
        ]:
            root_logger.removeHandler(handler)
        root_logger.addHandler(
            _StepLogRichHandler(
                console=console, show_path=False, omit_repeated_times=False
            )
        )
    task_id = progress.add_task(
        "training", completed=start_step, total=num_steps
    )

    cce_mean = nn.CrossEntropyLoss(reduction="mean")
    scaler = GradScaler(device="cuda", enabled=use_amp)
    start_time = start_timer(device=rank)
    for step in range(start_step, num_steps):
        model.train()

        x, y = get_batch(
            data=train_data,
            batch_size=batch_size,
            block_size=block_size,
            device=rank,
        )  # x: `[N, block_size]`, y: `[N, block_size]`
        mask = get_subsequent_mask(size=x.shape[1], rank=rank)

        optimizer.zero_grad()

        with autocast(
            device_type=x.device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            output = model(x, mask=mask)  # `[N, block_size, vocab_size]`
            loss = cce_mean(
                output.reshape(-1, output.shape[-1]), y.reshape(-1)
            )

        scaler.scale(loss).backward()
        if max_norm is not None:
            scaler.unscale_(optimizer)
            for param_group in optimizer.param_groups:
                clip_grad_norm_(param_group["params"], max_norm=max_norm)
        scaler.step(optimizer)
        scaler.update()
        if lr_scheduler is not None:
            lr_scheduler.step()

        train_losses.append(loss.item())

        # validation stuff:
        model.eval()
        with torch.no_grad():
            x, y = get_batch(
                data=val_data,
                batch_size=batch_size,
                block_size=block_size,
                device=rank,
            )
            mask = get_subsequent_mask(size=x.shape[1], rank=rank)

            with autocast(
                device_type=x.device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                val_output = model(x, mask=mask)
                val_loss = cce_mean(
                    val_output.reshape(-1, val_output.shape[-1]),
                    y.reshape(-1),
                )
            val_losses.append(val_loss.item())

        progress.update(task_id, advance=1)

        # plain Python floats (not numpy scalars), so that checkpoints
        # contain only tensors and primitives and can be loaded with
        # `torch.load(..., weights_only=True)`:
        if (step + 1) % log_freq_loss == 0 and rank in [
            0,
            torch.device("cpu"),
        ]:
            train_loss = float(np.mean(train_losses))
            val_loss = float(np.mean(val_losses))
            last_val_loss = val_loss

        # log train and val losses:
        if rank in [0, torch.device("cpu")]:
            if (step + 1) % log_freq_loss == 0:
                # repaint the bar in place at each log step:
                progress.update(task_id, refresh=True)
                # green on a meaningfully new best (min) val loss, red if
                # meaningfully worse, neutral if (nearly) unchanged; the first
                # logged value has no baseline -> neutral:
                tol = 1e-4
                if (
                    min_val_loss == float("inf")
                    or abs(val_loss - min_val_loss) <= tol
                ):
                    log_color = None
                elif val_loss < min_val_loss:
                    log_color = "green"
                else:
                    log_color = "red"
                logging.info(
                    f"step {step + 1}: train={train_loss:.4f}, val={val_loss:.4f}, "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}",
                    extra={"log_color": log_color},
                )
                # log to Weights & Biases
                if wandb_logging:
                    wandb.log(
                        {
                            "train_loss": train_loss,
                            "val_loss": val_loss,
                            "step": step + 1,
                        },
                        step=step + 1,
                    )

                if val_loss < min_val_loss:
                    min_val_loss = val_loss
                    steps_since_improvement = 0
                    checkpoint = {
                        "state_dict": deepcopy(model.state_dict()),
                        "optimizer": deepcopy(optimizer.state_dict()),
                        "lr_scheduler": (
                            deepcopy(lr_scheduler.state_dict())
                            if lr_scheduler is not None
                            else None
                        ),
                        "val_loss": val_loss,
                        "log_freq_loss": log_freq_loss,
                        "min_val_loss": min_val_loss,
                        "step": step + 1,
                        "steps_since_improvement": steps_since_improvement,
                    }
                else:
                    steps_since_improvement += log_freq_loss
                stop_now = (
                    early_stopping_steps is not None
                    and steps_since_improvement >= early_stopping_steps
                )

            # save an additional checkpoint
            if (
                checkpoint_freq is not None
                and (step + 1) % checkpoint_freq == 0
            ):
                save_checkpoint(
                    state={
                        "state_dict": deepcopy(model.state_dict()),
                        "optimizer": deepcopy(optimizer.state_dict()),
                        "lr_scheduler": (
                            deepcopy(lr_scheduler.state_dict())
                            if lr_scheduler is not None
                            else None
                        ),
                        "val_loss": last_val_loss,
                        "log_freq_loss": log_freq_loss,
                        "min_val_loss": min_val_loss,
                        "step": step + 1,
                        "steps_since_improvement": steps_since_improvement,
                    },
                    filename=os.path.join(
                        saving_dir_cp, f"cp_step_{step + 1}.pt"
                    ),
                )

        if (step + 1) % log_freq_loss == 0:
            # reset losses on all ranks:
            train_losses, val_losses = [], []

            # broadcast the decision so that all DDP ranks stop together:
            if early_stopping_steps is not None and dist.is_initialized():
                stop_now = broadcast_stop_flag(stop_now=stop_now, rank=rank)

            if stop_now:
                if rank in [0, torch.device("cpu")]:
                    logging.info(
                        f"Early stopping at step {step + 1}: the mean val loss "
                        f"has not improved over the best val loss "
                        f"({min_val_loss:.4f}) for the last "
                        f"{steps_since_improvement} steps "
                        f"(early_stopping_steps={early_stopping_steps})."
                    )
                break

    if not stop_now:
        progress.update(task_id, completed=num_steps)
    progress.stop()
    if rank in [0, torch.device("cpu")]:
        end_timer_and_log(
            start_time=start_time,
            device=rank,
        )
        if min_val_loss < initial_min_val_loss:
            assert checkpoint is not None
            save_checkpoint(
                state=checkpoint,
                filename=os.path.join(
                    saving_dir_cp,
                    f"cp__min_val_loss_step_{checkpoint['step']}.pt",
                ),
            )
        else:
            if resume_checkpoint is None:
                # `min_val_loss` was not computed, as `num_steps < log_freq_loss`
                logging.warning(
                    f"Please double-check the values for `cfg.training.num_steps` "
                    f"({num_steps}) and `cfg.training.log_freq_loss` ({log_freq_loss})"
                    f", it seems the former is smaller than the latter. Hence, no "
                    f"checkpoint was saved."
                )
            else:
                # `min_val_loss` did not improve during resumed training
                logging.warning(
                    "Validation loss did not improve from previous best. No checkpoint "
                    "for minimum validation loss was saved."
                )
            checkpoint = resume_checkpoint

        if checkpoint is not None:
            # Load checkpoint with lowest validation loss for subsequent text generation
            # if a checkpoint is available. A checkpoint is unavailable if
            # `resume_checkpoint = None` (i.e. no checkpoint is provided to resume
            # training from) and `num_steps < log_freq_loss`. The device does not need
            # to be specified, since the checkpoint will be loaded on the CPU or GPU
            # with ID 0 depending on where the checkpoint was saved.
            load_checkpoint(model=model, checkpoint=checkpoint)
