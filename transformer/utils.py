"""Utility functions and classes."""
import gc
import json
import logging
import os
import re
import shutil
import subprocess
import urllib
from copy import deepcopy
from math import ceil
from time import perf_counter
from typing import Dict, Iterator, List, Optional, Tuple, Union

import datasets
import numpy as np
import tiktoken
import torch
import wandb
from omegaconf import DictConfig
from prettytable import PrettyTable
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.text import Text
from torch import Tensor, autocast
from torch import distributed as dist
from torch import nn
from torch.cuda.amp import GradScaler
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, DistributedSampler, IterableDataset

from architecture.attention import get_subsequent_mask
from data import decode, encode


def total_norm__grads(model: nn.Module) -> float:
    """
    Calculate total norm of gradients.

    Args:
        model: Model for which we want to check whether gradient clipping is
            necessary.
    """
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)  # in case 2-norm is clipped
            total_norm += param_norm.item() ** 2
    total_norm = total_norm**0.5

    return total_norm


def cleanup():
    """
    Cleanup the distributed environment.
    """
    dist.destroy_process_group()


def setup(rank: int, world_size: int, backend: str = "nccl"):
    """
    Initialize the distributed environment.

    Args:
        rank: Rank of the current process.
        world_size: Number of processes participating in the job.
        backend: Backend to use.
    """

    os.environ["MASTER_ADDR"] = "localhost"  # NOTE: might have to be adjusted
    os.environ["MASTER_PORT"] = "12355"

    # initialize the process group
    dist.init_process_group(
        backend=backend,
        rank=rank,
        world_size=world_size,
    )


def use_compact_log_format() -> None:
    """Write Hydra's `run.log` in a compact layout, e.g.
    `[2026-12-05 00:01:59] INFO - step 10: train=3.8396, val=3.6955, lr=5.59e-02`
    instead of `[2026-12-05 00:01:59,595][root][INFO] - ...`."""
    formatter = logging.Formatter(
        fmt="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    for handler in logging.getLogger().handlers:
        if isinstance(handler, logging.FileHandler):
            handler.setFormatter(formatter)


class _StepLogRichHandler(RichHandler):
    """RichHandler that colors only the `val=...` token of the message via the
    record's `log_color` attribute (green on a new min val loss, red otherwise),
    leaving the rest of the line and the plain-text `run.log` untouched."""

    def render_message(self, record: logging.LogRecord, message: str) -> Text:
        text = super().render_message(record, message)
        color = getattr(record, "log_color", None)
        if color is not None:
            match = re.search(r"val=[0-9.eE+-]+", text.plain)
            if match:
                text.stylize(color, match.start(), match.end())
        return text


def check_train_evaluation_options(cfg: DictConfig) -> None:
    """
    Check provided config flags for training and/or evaluation.

    Args:
        cfg: configuration from Hydra containing keys and values.
    """
    if not 0 <= cfg.model.dropout_rate <= 1:
        raise ValueError(
            f"Invalid amount of dropout ({cfg.model.dropout_rate}) specified. "
            f"Dropout rate should be between `0` and `1`, inclusive."
        )
    if not isinstance(cfg.generation.prompt, str):
        raise ValueError(
            "'cfg.generation.prompt' must be a string, but is "
            f"{cfg.generation.prompt!r}."
        )
    if cfg.training.compile_mode not in [
        None,
        "default",
        "reduce-overhead",
        "max-autotune",
    ]:
        raise ValueError(
            f"``{cfg.training.compile_mode}`` is not a valid compile mode in "
            "``torch.compile()``."
        )
    if cfg.training.pin_memory and cfg.training.num_workers <= 0:
        raise ValueError(
            "With pinned memory, ``training.num_workers > 0`` should be "
            "chosen, cf. "
            "https://stackoverflow.com/questions/55563376/pytorch-how"
            "-does-pin-memory-work-in-dataloader"
        )
    if not 0 <= cfg.model.dropout_rate < 1:
        raise ValueError(
            "``model.dropout_rate`` should be chosen between 0 (inclusive) and 1 "
            f"(exclusive), but is {cfg.model.dropout_rate}."
        )
    if cfg.training.train:
        if cfg.optim.warmup_steps < 0:
            raise ValueError(
                f"The number of warmup steps cannot be {cfg.optim.warmup_steps}!"
            )
        if (
            cfg.training.checkpoint_freq is not None
            and cfg.training.checkpoint_freq <= 0
        ):
            raise ValueError(
                "'training.checkpoint_freq' must be a positive integer or "
                f"null, but is {cfg.training.checkpoint_freq}."
            )
        if cfg.training.num_steps <= 0:
            raise ValueError(
                "Number of steps should be greater than 0 when training."
            )
        if cfg.training.early_stopping_steps is not None and (
            cfg.training.early_stopping_steps <= 0
        ):
            raise ValueError(
                "'training.early_stopping_steps' must be a positive integer "
                f"or null, but is {cfg.training.early_stopping_steps}."
            )
    else:
        if cfg.training.num_steps > 0:
            logging.warning(
                "'training.train' is false, but 'training.num_steps' > 0 is "
                "set. Training will NOT be performed."
            )
        if cfg.model.loading_path is None:
            raise ValueError(
                "'training.train' is false, so please provide a "
                "'model.loading_path' to load the model from."
            )


def check_data_prep_options(cfg: DictConfig) -> None:
    """
    Check the provided config flags for data preparation.

    Args:
        cfg: configuration from Hydra containing keys and values.
    """
    if not 0 < cfg.train_split < 1:
        raise ValueError(
            f"Train split should be > 0 and < 1, but is instead {cfg.train_split}"
        )
    if cfg.dataset_name not in [
        "shakespeare",
        "openweb",
    ]:
        raise ValueError(
            "Dataset should be 'shakespeare' or 'openweb', but is "
            f"'{cfg.dataset_name}'."
        )
    if cfg.dataset_name == "shakespeare" and cfg.num_proc is not None:
        logging.warning(
            "The key `cfg.num_proc` is ignored for the preparation of the Shakespeare "
            "dataset."
        )


def load_datasets(
    dataset: str,
) -> Tuple[Tensor, Tensor, int, Optional[List[str]]]:
    """
    Load Shakespeare or OpenWebText dataset.

    Args:
        dataset: Dataset to load. Should be 'shakespeare' or 'openweb'.

    Returns:
        Train and validation data, vocabulary, and vocabulary size.
        For the openwebtext dataset, the vocabulary is `None`.
    """
    if dataset == "shakespeare":
        # `data.py` saves numpy arrays (`.npy`); load them zero-copy as
        # tensors (`.npy` is preferred over `torch.save` because it is not
        # pickle-based and can be memory-mapped for large datasets)
        train_data = torch.from_numpy(
            np.load(
                "train_data_shakespeare.npy", mmap_mode="r", allow_pickle=False
            )
        )
        val_data = torch.from_numpy(
            np.load(
                "val_data_shakespeare.npy", mmap_mode="r", allow_pickle=False
            )
        )
        with open("meta.json", "r") as f:
            meta_data = json.load(f)
        vocab_size = meta_data["vocab_size"]
        vocab = meta_data["vocab"]

    elif dataset == "openweb":
        bpe_tokenizer = tiktoken.get_encoding("gpt2")

        # memory-map the (potentially huge) `.npy` files saved by `data.py`;
        # `torch.from_numpy` shares memory with the memmap (zero-copy)
        train_data = torch.from_numpy(
            np.load(
                "train_data_openweb.npy", mmap_mode="r", allow_pickle=False
            )
        )
        val_data = torch.from_numpy(
            np.load("val_data_openweb.npy", mmap_mode="r", allow_pickle=False)
        )
        vocab_size = bpe_tokenizer.n_vocab
        vocab = None

    else:
        raise NotImplementedError(
            f"Dataset '{dataset}' not recognized. Please choose either "
            "'shakespeare' or 'openweb'."
        )

    return train_data, val_data, vocab_size, vocab


def get_batch(
    data: Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device | str | int = "cpu",
) -> Tuple[Tensor, Tensor]:
    """
    Get batch of data.

    Args:
        data: Train or validation data.
        batch_size: Batch size.
        block_size: Maximum context length.
        device: Device on which the code is executed.

    Returns:
        Batch of input in shape `(batch_size, block_size)` and target tensors in shape
        `(batch_size, block_size)`.
    """
    indices = torch.randint(
        low=0, high=len(data) - block_size, size=(batch_size,)
    )

    input_data = torch.stack(
        [data[idx : idx + block_size] for idx in indices], dim=0
    )
    target_data = torch.stack(
        [data[idx + 1 : idx + block_size + 1] for idx in indices], dim=0
    )

    return input_data.to(device), target_data.to(device)


def broadcast_stop_flag(stop_now: bool, rank: int | torch.device) -> bool:
    """
    Broadcast the early-stopping decision from rank 0 to all ranks.

    In DDP each rank handles a different part of the batch, so local val
    losses (and hence local stop decisions) can differ; rank 0 decides and
    the flag is broadcast so all ranks stop at the same step.

    Args:
        stop_now: Local stop decision (only relevant on rank 0).
        rank: Device on which the code is executed.

    Returns:
        Stop decision of rank 0.
    """
    flag = torch.tensor([int(stop_now)], dtype=torch.int64, device=rank)
    dist.broadcast(flag, src=0)

    return bool(flag.item())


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
    resume_checkpoint: Dict | None = None,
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

    # loss function:
    cce_mean = nn.CrossEntropyLoss(reduction="mean")

    # auxiliary variables:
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

    # for automatic mixed precision (AMP):
    scaler = GradScaler(enabled=use_amp)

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

    start_time = start_timer(device=rank)
    for step in range(start_step, num_steps):
        model.train()

        X, Y = get_batch(
            data=train_data,
            batch_size=batch_size,
            block_size=block_size,
            device=rank,
        )  # X: `[N, block_size]`, Y: `[N, block_size]`
        mask = get_subsequent_mask(size=X.shape[1], rank=rank)

        optimizer.zero_grad()

        with autocast(
            device_type=X.device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            output = model(X, mask=mask)  # `[N, block_size, vocab_size]`
            loss = cce_mean(
                output.reshape(-1, output.shape[-1]), Y.reshape(-1)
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
            X, Y = get_batch(
                data=val_data,
                batch_size=batch_size,
                block_size=block_size,
                device=rank,
            )
            mask = get_subsequent_mask(size=X.shape[1], rank=rank)

            with autocast(
                device_type=X.device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                val_output = model(X, mask=mask)
                val_loss = cce_mean(
                    val_output.reshape(-1, val_output.shape[-1]),
                    Y.reshape(-1),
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
                        "lr_scheduler": deepcopy(lr_scheduler.state_dict()),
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
                        "lr_scheduler": deepcopy(lr_scheduler.state_dict()),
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


def start_timer(device: torch.device | int) -> float:
    """
    Start the timer.

    Args:
        device: Device on which the code is executed. Can also be an int
            representing the GPU ID.

    Returns:
        Time at which the training started.
    """
    gc.collect()

    # check if device is a ``torch.device`` object; if not, assume it's an
    # int and convert it
    if not isinstance(device, torch.device):
        device = torch.device(
            f"cuda:{device}" if isinstance(device, int) else "cpu"
        )

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_max_memory_allocated()
        torch.cuda.synchronize()

    return perf_counter()


def end_timer_and_log(
    start_time: float, device: torch.device | int, log: bool = True
) -> float:
    """
    End the timer and print the time it took to execute the code as well as the
    maximum memory used by tensors.

    Args:
        start_time: Time at which the training started.
        device: Device on which the code was executed. Can also be an int
            representing the GPU ID.
        log: Whether to log the execution time and the maximum memory used by
            tensors. Default: `True`.

    Returns:
        Time it took to execute the code.
    """

    # check if device is a ``torch.device`` object; if not, assume it's an
    # int and convert it
    if not isinstance(device, torch.device):
        device = torch.device(
            f"cuda:{device}" if isinstance(device, int) else "cpu"
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    time_diff = perf_counter() - start_time

    if log:
        logging.info(f"Total execution time = {time_diff:.3f} [sec]")
        if device.type == "cuda":
            logging.info(
                f"Max memory used by tensors = "
                f"{torch.cuda.max_memory_allocated(device=device) / 1024**2:.3f} "
                "[MB]"
            )

    return time_diff


def load_checkpoint(
    model: nn.Module,
    checkpoint: dict,
    optimizer: Optional[torch.optim.Optimizer] = None,
    lr_scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
) -> None:
    """Load an existing checkpoint of the model to continue training.

    Args:
        model: NN for which state dict is loaded.
        checkpoint: Checkpoint dictionary.
        lr_scheduler: Learning rate scheduler.
        optimizer: Optimizer for which state dict is loaded.
    """
    model.load_state_dict(state_dict=checkpoint["state_dict"])
    if lr_scheduler is not None:
        # load state dict of scheduler prior to that of the optimizer, see
        # https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.load_state_dict.html
        lr_scheduler.load_state_dict(state_dict=checkpoint["lr_scheduler"])
    if optimizer is not None:
        optimizer.load_state_dict(state_dict=checkpoint["optimizer"])

    loading_msg = "=> Checkpoint loaded."
    if "epoch" in checkpoint:
        loading_msg += f" It had been saved at epoch {checkpoint['epoch']}."
    elif "step" in checkpoint:
        loading_msg += f" It had been saved at step {checkpoint['step']}."

    if "val_loss" in checkpoint:
        loading_msg += f" Validation loss: {checkpoint['val_loss']:.4f}"
    if "log_freq_loss" in checkpoint:
        loading_msg += (
            " (the mean over the last "
            f"{checkpoint['log_freq_loss']} validation batches)"
        )
    logging.info(loading_msg)


def save_checkpoint(state: Dict, filename: str = "my_checkpoint.pt") -> None:
    """Creates a model checkpoint to save and load a model.

    Params:
        state: State of model and optimizer in a dictionary.
        filename: The name of the checkpoint.
    """
    log_msg = f"=> Saving checkpoint '{filename}' "
    if "val_loss" in state:
        log_msg += (
            f"corresponding to a validation loss of {state['val_loss']:.4f} "
        )
    if "val_acc" in state:
        log_msg += (
            f"and a validation accuracy of {100 * state['val_acc']:.2f} % "
        )
    if "epoch" in state:
        log_msg += f"at epoch {state['epoch']}."
    logging.info(log_msg)

    torch.save(state, filename)


def log_parameter_table(model: nn.Module) -> None:
    """Log the number of parameters per module.

    Args:
        model: Model for which we want the total number of parameters.
    """
    table = PrettyTable(["Modules", "Parameters"])
    total_params = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        param = parameter.numel()
        table.add_row([name, param])
        total_params += param
    logging.info(f"{table}\nTotal trainable params: {total_params}")


@torch.no_grad()
def generate_text(
    model: nn.Module,
    max_new_tokens: int,
    block_size: int,
    use_amp: bool,
    vocab: Optional[List[str]],
    rank: str | int | torch.device,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    prompt: str = "\n",
) -> None:
    """
    Generate text from the model.

    Args:
        model: Transformer.
        max_new_tokens: Maximum number of tokens to generate.
        block_size: Maximum context length for predictions.
        use_amp: Whether to use automatic mixed precision.
        vocab: Vocabulary. If not provided, GPT2 encoding is used.
        rank: Device on which the code is executed.
        temperature: Temperature for sampling. For `temperature > 1`,
            predictions will be more diverse, for `temperature < 1`,
            predictions will be more conservative.
        top_k: Top-k sampling.
        prompt: Conditioning prompt to start generation from.
    """
    model.eval()

    if vocab is not None:
        start_ids = encode(prompt, vocab=vocab)
    else:
        # assume GPT-2 encoding
        tokenizer = tiktoken.get_encoding("gpt2")
        start_ids = tokenizer.encode(
            text=prompt, allowed_special={"<|endoftext|>"}
        )
    x = torch.tensor(start_ids, dtype=torch.long, device=rank).unsqueeze(dim=0)

    start_time = start_timer(rank)
    with autocast(
        device_type=x.device.type,
        dtype=torch.float16,
        enabled=use_amp,
    ):
        gen_tok = model.generate(
            x,
            max_new_tokens=max_new_tokens,
            block_size=block_size,
            temperature=temperature,
            top_k=top_k,
        )
    elapsed = end_timer_and_log(start_time, rank, log=False)
    num_new_tokens = gen_tok.shape[1] - x.shape[1]

    if vocab is not None:
        generated_text = decode(gen_tok.squeeze(dim=0).tolist(), vocab=vocab)
    else:
        generated_text = tokenizer.decode(
            tokens=gen_tok.squeeze(dim=0).tolist()
        )
    logging.info(f"Generated text:\n\n{generated_text}")
    logging.info(
        f"Generated {num_new_tokens} tokens in {elapsed:.2f} s "
        f"({num_new_tokens / elapsed:.2f} tokens/s)"
    )


def get_git_info() -> Tuple[str, str] | None:
    """
    Return the git branch name and commit SHA of the running code.

    Returns:
        A (branch, commit) tuple, or None if git info could not be retrieved.
    """
    try:
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            timeout=10,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            timeout=10,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        branch.check_returncode()
        sha.check_returncode()
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
        logging.warning(f"Git info not found: {e}")
        return None
    return branch.stdout.decode().strip(), sha.stdout.decode().strip()
