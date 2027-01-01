"""
Run transformer.

Configuration is done with Hydra: settings live in
`configs/train_evaluate.yaml` and can be overridden from the CLI, e.g.
`uv run --no-project transformer/run.py training.batch_size=64`.
"""

import logging
from datetime import datetime as dt

import hydra
import torch
import wandb
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from torch import multiprocessing as mp
from torch import nn, optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import lr_scheduler

from architecture.models import Transformer
from train import train_and_validate
from utils import (
    check_train_evaluation_options,
    cleanup,
    generate_text,
    get_git_info,
    load_checkpoint,
    load_datasets,
    log_parameter_table,
    setup,
    use_compact_log_format,
)


def run(
    rank: int | torch.device,
    world_size: int,
    cfg: DictConfig,
    output_dir: str,
) -> None:
    """
    Main function.

    Args:
        rank: rank of the current process
        world_size: number of processes
        cfg: configuration from Hydra containing keys and values
        output_dir: Hydra's per-run output directory (checkpoints are saved
            there, next to `run.log`)
    """
    if rank in [0, torch.device("cpu")]:
        if cfg.training.use_ddp:
            # each rank has its own Python interpreter; hence, for rank 0 and CPU,
            # logging is configured separately (the other ranks do not log)
            logging.basicConfig(
                level=logging.INFO,
                handlers=[
                    logging.FileHandler(f"{output_dir}/rank_0.log"),
                    logging.StreamHandler(),
                ],
                force=True,
            )

    if cfg.training.seed_number is not None:
        seed_number = cfg.training.seed_number
        if isinstance(rank, int):
            seed_number += rank  # for DDP setup
        torch.manual_seed(seed_number)

    if cfg.training.use_ddp:
        setup(
            rank=rank,  # pyright: ignore[reportArgumentType]
            world_size=world_size,
        )

    # load datasets (`vocab` can be `None`)
    train_data, val_data, vocab_size, vocab = load_datasets(
        dataset=cfg.training.dataset_name
    )

    # define transformer
    model: nn.Module = Transformer(
        num_layers=cfg.model.num_layers,
        embedding_dim=cfg.model.embedding_dim,
        num_heads=cfg.model.num_heads,
        vocab_size=vocab_size,
        dim_feedfwd=cfg.model.dim_feedfwd,
        dropout_rate=cfg.model.dropout_rate,
    )
    model.to(rank)
    if cfg.training.use_ddp:
        model = DDP(model, device_ids=[rank])

    # setup Weights & Biases, print # data and log parameter table
    if rank in [0, torch.device("cpu")]:
        wandb_logging = (
            cfg.training.wandb__api_key is not None and cfg.training.train
        )
        if wandb_logging:
            wandb.login(key=cfg.training.wandb__api_key)
            wandb.init(
                project="transformer",
                name=dt.now().strftime("%dp%mp%Y_%Hp%M"),
                config=OmegaConf.to_container(cfg, resolve=True),
            )

        log_parameter_table(model)
    else:
        wandb_logging = False

    # compile model if specified
    if cfg.training.compile_mode is not None:
        logging.info(f"Compiling model in {cfg.training.compile_mode} mode...")
        model = torch.compile(
            model, mode=cfg.training.compile_mode, fullgraph=False
        )  # pyright: ignore[reportAssignmentType]

    # Optimizer: weight decay on all params EXCEPT those of nn.Embedding / nn.LayerNorm
    # modules (their weights and biases are exempt); identity-based grouping
    # so tied weights (`embedding.weight` is `pre_softmax_linear.weight`) work:
    no_decay_params = []
    for module in model.modules():
        if isinstance(module, (nn.Embedding, nn.LayerNorm)):
            no_decay_params.extend(module.parameters())
    no_decay_ids = {id(p) for p in no_decay_params}
    decay_params = [p for p in model.parameters() if id(p) not in no_decay_ids]
    optimizer = optim.AdamW(
        params=[
            {"params": decay_params, "weight_decay": cfg.optim.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.optim.lr,
        betas=(cfg.optim.beta_1, cfg.optim.beta_2),
        eps=cfg.optim.eps,
    )

    if cfg.training.train:
        # Initialize scheduler before state dict of optimizer is potentially called, see
        # the warning on
        # https://docs.pytorch.org/docs/2.15/generated/torch.optim.lr_scheduler.LRScheduler.html
        if cfg.optim.warmup_steps == 0:
            logging.info("Skipping linear warmup of the learning rate.")
        warmup_scheduler = lr_scheduler.LinearLR(
            optimizer=optimizer,
            start_factor=cfg.optim.warmup_start_factor,
            total_iters=cfg.optim.warmup_steps,
        )
        cosine_scheduler = lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer,
            T_max=cfg.training.num_steps - cfg.optim.warmup_steps,
            eta_min=cfg.optim.min_lr,
        )
        scheduler = lr_scheduler.SequentialLR(
            optimizer=optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[cfg.optim.warmup_steps],
        )
    else:
        scheduler = None

    # Set network to train mode:
    model.train()

    if cfg.model.loading_path is None:
        loaded_checkpoint = None
    else:
        if rank == torch.device("cpu"):
            map_location = {"cuda:0": "cpu"}
        else:
            map_location = {"cuda:0": f"cuda:{rank}"}

        loaded_checkpoint = torch.load(
            cfg.model.loading_path, map_location=map_location
        )
        load_checkpoint(
            model=model,
            lr_scheduler=scheduler,
            optimizer=optimizer,
            checkpoint=loaded_checkpoint,
        )

    if cfg.training.train:
        train_and_validate(
            model=model,
            optimizer=optimizer,
            resume_checkpoint=loaded_checkpoint,
            num_steps=cfg.training.num_steps,
            batch_size=cfg.training.batch_size,
            train_data=train_data,
            val_data=val_data,
            block_size=cfg.model.block_size,
            rank=rank,
            use_amp=cfg.training.use_amp,
            saving_dir_cp=output_dir,
            lr_scheduler=scheduler,
            log_freq_loss=cfg.training.log_freq_loss,
            max_norm=cfg.optim.max_norm,
            wandb_logging=wandb_logging,
            early_stopping_steps=cfg.training.early_stopping_steps,
            checkpoint_freq=cfg.training.checkpoint_freq,
        )

    # destroy process group if DDP was used (for clean exit)
    if cfg.training.use_ddp:
        cleanup()

    if rank in [0, torch.device("cpu")]:
        if wandb_logging:
            wandb.finish()
        model.eval()
        generate_text(
            model=model,
            vocab=vocab,
            block_size=cfg.model.block_size,
            use_amp=cfg.training.use_amp,
            max_new_tokens=cfg.generation.max_new_tokens,
            rank=rank,
            temperature=cfg.generation.temperature,
            top_k=cfg.generation.top_k,
            prompt=cfg.generation.prompt,
        )


@hydra.main(
    version_base="1.3", config_path="../configs", config_name="train_evaluate"
)
def main(cfg: DictConfig) -> None:
    """
    Entry point: check the config, set up logging, and (optionally) spawn one
    process per GPU for DDP.

    Args:
        cfg: configuration from Hydra containing keys and values
    """
    check_train_evaluation_options(cfg)
    use_compact_log_format()

    # Hydra's per-run output dir (contains `run.log`, which captures the root
    # logger); checkpoints are saved there as well
    output_dir = HydraConfig.get().runtime.output_dir

    # define world size (number of GPUs)
    world_size = torch.cuda.device_count()

    if torch.cuda.is_available():
        list_gpus = [torch.cuda.get_device_name(i) for i in range(world_size)]
        logging.info(f"GPU(s): {list_gpus}\n")

    git_info = get_git_info()
    if git_info is not None:
        git_branch, git_sha = git_info
        logging.info(f"Git branch: {git_branch}, commit: {git_sha}")

    if cfg.training.use_ddp and world_size > 1:
        # When using a single GPU per process and per
        # DistributedDataParallel, we need to divide the batch size
        # ourselves based on the total number of GPUs of the current node.
        cfg.training.batch_size = int(cfg.training.batch_size / world_size)
        mp.spawn(run, args=(world_size, cfg, output_dir), nprocs=world_size)
    else:
        cfg.training.use_ddp = False
        run(
            rank=0 if world_size >= 1 else torch.device("cpu"),
            world_size=1,
            cfg=cfg,
            output_dir=output_dir,
        )


if __name__ == "__main__":
    main()
