"""Utility functions and classes."""

import gc
import json
import logging
import os
import re
import subprocess
from time import perf_counter
from typing import Callable, Dict, List, Optional, Tuple, cast

import numpy as np
import tiktoken
import torch
from omegaconf import DictConfig
from prettytable import PrettyTable
from rich.logging import RichHandler
from rich.text import Text
from torch import Tensor, autocast
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

lazy from data import decode, encode
from architecture.models import Transformer


def get_total_norm_grads(model: nn.Module) -> float:
    """
    Calculate total norm of gradients.

    Args:
        model: Gradient norms are calculated for the parameters of this model.

    Returns:
        L2 norm of gradients of the model.
    """
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)  # in case 2-norm is clipped
            total_norm += param_norm.item() ** 2
    total_norm = total_norm**0.5

    return total_norm


def unwrap_ddp(model: nn.Module) -> nn.Module:
    """
    Unwrap a DistributedDataParallel (DDP) model. This is a helper function for the
    saving and loading of checkpoints of a model wrapped in DDP.

    Args:
        model: Model to unwrap.

    Returns:
        The underlying module if `model` is DDP-wrapped, otherwise the
        original model.
    """
    if isinstance(model, DDP):
        return model.module
    return model


def cleanup():
    """
    Cleanup the distributed environment.
    """
    dist.destroy_process_group()


def setup_ddp(rank: int, world_size: int, backend: str = "nccl"):
    """
    Initialize the distributed environment.

    Args:
        rank: Rank of the current process.
        world_size: Number of processes participating in the job.
        backend: Backend to use.
    """
    os.environ["MASTER_ADDR"] = "localhost"  # NOTE: might have to be adjusted
    os.environ["MASTER_PORT"] = "12355"
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend=backend,
        rank=rank,
        world_size=world_size,
    )


def setup_logging(output_dir: str) -> None:
    """
    Write Hydra's `run.log` in a compact layout, e.g.
    `[2026-12-05 00:01:59] INFO` instead of `[2026-12-05 00:01:59,595][root][INFO]`.

    Args:
        output_directory: Directory in which log file is written.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(f"{output_dir}/run.log"),
            logging.StreamHandler(),
        ],
        force=True,
    )


class _StepLogRichHandler(RichHandler):
    """RichHandler that colors only the `val=...` token of the message via the
    record's `log_color` attribute (green on a new min val loss, red otherwise),
    leaving the rest of the line and the plain-text `run.log` untouched."""

    def render_message(self, record: logging.LogRecord, message: str) -> Text:
        text = cast(Text, super().render_message(record, message))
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
    model = unwrap_ddp(model)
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
    """
    Save a checkpoint.

    Args:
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
    model: Transformer,
    max_new_tokens: int,
    block_size: int,
    use_amp: bool,
    vocab: Optional[List[str]],
    rank: int | torch.device,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    prompt: str = "\n",
    compile_dynamic: bool = False,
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
        compile_dynamic: A/B experiment flag. If `True`, the forward pass used
            inside `generate` is compiled with `torch.compile(dynamic=True)`
            (which handles the growing sequence length).

    In both modes a warmup generation runs before the timed run, covering
    every forward shape of the timed run (including the cropped regime beyond
    `block_size`); its time is logged separately and excluded from the tokens/s
    measurement, and the RNG state is restored afterwards so that the timed
    run samples the same tokens as a run without warmup with the same seed.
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

    forward_fn: Optional[Callable[..., torch.Tensor]] = None
    if compile_dynamic:
        # NB: compiling the outer model alone would not affect `generate`,
        # which calls the eager forward; the compiled module must be passed
        # in explicitly as `forward_fn`
        forward_fn = torch.compile(model, dynamic=True)

    with autocast(
        device_type=x.device.type,
        dtype=torch.float16,
        enabled=use_amp,
    ):
        # warmup run in both modes, under the same autocast settings as the
        # timed run, so that one-time costs (CUDA/cuBLAS initialization for
        # eager; compilation for compiled) are excluded from the timed
        # measurement; it covers every forward shape of the timed run,
        # including the cropped regime beyond `block_size`, and the RNG state
        # is restored afterwards so that the timed run samples the same
        # tokens as a run without warmup
        cpu_rng_state = torch.random.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state_all() if x.is_cuda else None
        warmup_start = start_timer(rank)
        model.generate(
            x,
            max_new_tokens=min(max_new_tokens, block_size),
            block_size=block_size,
            temperature=temperature,
            top_k=top_k,
            forward_fn=forward_fn,
        )
        warmup_elapsed = end_timer_and_log(warmup_start, rank, log=False)
        torch.random.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
        mode = "compiled, dynamic=True" if compile_dynamic else "eager"
        logging.info(
            f"Generation warmup time ({mode}) = {warmup_elapsed:.2f} s "
            "(excluded from the tokens/s measurement below)"
        )

        start_time = start_timer(rank)
        gen_tok = model.generate(
            x,
            max_new_tokens=max_new_tokens,
            block_size=block_size,
            temperature=temperature,
            top_k=top_k,
            forward_fn=forward_fn,
        )
    elapsed = end_timer_and_log(start_time, rank, log=False)
    num_new_tokens = gen_tok.shape[1] - x.shape[1]

    if vocab is not None:
        generated_text = decode(gen_tok.squeeze(dim=0).tolist(), vocab=vocab)
    else:
        generated_text = tokenizer.decode(
            tokens=gen_tok.squeeze(dim=0).tolist()
        )
    logging.info(f"Generated text:\n{generated_text}")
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
