"""
Command-line interface.

There is a single CLI option, `--config`, pointing to a JSON file that holds
*all* settings (hyperparameters, paths, mode flags). There are no
per-option CLI flags anymore; edit the JSON config file instead.
"""
import argparse
import json
import os
from argparse import Namespace

# All supported configuration keys with their default values. The JSON config
# file may override any of these; unknown keys in the config file are rejected.
DEFAULTS: dict = {
    # data preparation
    "dataset": "shakespeare",  # 'shakespeare' or 'openweb'
    "train_split": 0.8,
    "num_proc": None,  # multiprocessing for the openweb dataset; None = off
    # run mode
    "train": False,  # if False, `loading_path` must point to a checkpoint
    "loading_path": None,
    # model architecture
    "num__decoder_layers": 6,
    "embedding_dim": 512,
    "num_heads": 8,
    "dim_feedfwd": 2048,
    "dropout_rate": 0.0,
    "block_size": 512,
    "vocab_size": 37000,
    # training
    "batch_size": 1024,
    "num_steps": 10,
    "warmup_steps": 4000,
    "lr_multiplier": 1.0,
    "beta_1": 0.9,  # ADAM(W) betas
    "beta_2": 0.999,
    "eps": 1e-8,  # ADAM(W) epsilon
    "max_norm": None,  # max norm for gradient clipping; None = no clipping
    "use_amp": False,  # automatic mixed precision
    "use_ddp": False,  # distributed data parallel
    "pin_memory": False,
    "num_workers": 0,
    "seed_number": None,  # RNG seed; None = no explicit seeding
    "compile_mode": None,  # mode for torch.compile; None = no compilation
    "log_freq_loss": 1,
    "saving_path": "outputs",
    "wandb__api_key": None,  # W&B API key; None = no W&B logging
    # generation
    "max_new_tokens": 100,
    "temperature": 1.0,
    "top_k": None,
}


def config_to_namespace(config_path: str) -> Namespace:
    """
    Load a JSON config file into a Namespace, merged over `DEFAULTS`.
    Unknown keys in the config file are rejected.

    Args:
        config_path: path to the JSON config file

    Returns:
        Namespace with one attribute per supported configuration key.
    """
    if not os.path.exists(config_path):
        raise ValueError(f"Config file '{config_path}' not found.")
    assert config_path.endswith(
        ".json"
    ), f"Config file should be a JSON file, but is a '{config_path}' file."
    with open(config_path, "r") as f:
        config_args = json.load(f)  # type: dict

    unknown_args = set(config_args) - set(DEFAULTS)
    if unknown_args:
        raise ValueError(f"Unknown argument(s) in JSON config: {unknown_args}")

    return Namespace(**{**DEFAULTS, **config_args})


def get_parser() -> argparse.ArgumentParser:
    """
    Get parser for command line arguments. The only argument is `--config`,
    the path to the JSON file holding all settings.

    Returns:
        parser for command line arguments
    """
    parser = argparse.ArgumentParser(
        description=(
            "All settings are read from a JSON config file; the only CLI "
            "option is the path to that file."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/conf.json",
        help="Path to the JSON config file with all settings.",
    )
    return parser
