"""
Run transformer.

Configuration is done with Hydra: all settings live in `configs/config.yaml`
and can be overridden from the CLI, e.g.
`uv run --no-project transformer/run.py training.batch_size=64`.
"""
import logging
import os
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
from utils import (
    check_options,
    cleanup,
    generate_text,
    load_checkpoint,
    load_datasets,
    log_parameter_table,
    save_checkpoint,
    setup,
    train_and_validate,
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

    if cfg.training.seed_number is not None:
        torch.manual_seed(cfg.training.seed_number)

    if cfg.training.use_ddp:
        setup(
            rank=rank,
            world_size=world_size,
        )

    # load datasets (`vocab` can be `None`)
    train_data, val_data, vocab_size, vocab = load_datasets(
        dataset=cfg.dataset.name
    )

    # define transformer
    model = Transformer(
        num__decoder_layers=cfg.model.num__decoder_layers,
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
        )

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

    # Set network to train mode:
    model.train()

    if cfg.model.loading_path is not None:
        if rank == torch.device("cpu"):
            map_location = {"cuda:0": "cpu"}
        else:
            map_location = {"cuda:0": f"cuda:{rank}"}

        load_checkpoint(
            model=model,
            optimizer=optimizer,
            checkpoint=torch.load(
                cfg.model.loading_path, map_location=map_location
            ),
        )

    if cfg.training.train:
        warmup_scheduler = lr_scheduler.LinearLR(
            optimizer=optimizer,
            start_factor=cfg.optim.warmup_start_factor,
            total_iters=cfg.optim.warmup_steps,
        )
        tail_steps = (
            0 if cfg.optim.tail_steps is None else cfg.optim.tail_steps
        )
        cosine_scheduler = lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer,
            T_max=cfg.training.num_steps - cfg.optim.warmup_steps - tail_steps,
            eta_min=cfg.optim.min_lr,
        )
        schedulers = [warmup_scheduler, cosine_scheduler]
        milestones = [cfg.optim.warmup_steps]
        if tail_steps > 0:
            # NOTE: CosineAnnealingLR rises again past T_max, so T_max is
            # shortened by tail_steps and the tail is handled separately
            if cfg.optim.tail_mode == "linear":
                tail_scheduler = lr_scheduler.LinearLR(
                    optimizer=optimizer,
                    start_factor=1.0,
                    end_factor=0.0,
                    total_iters=tail_steps,
                )
            else:
                tail_scheduler = lr_scheduler.ConstantLR(
                    optimizer=optimizer,
                    factor=1.0,
                    total_iters=tail_steps,
                )
            # anchor the tail at min_lr (SequentialLR does not re-anchor
            # base_lrs at milestones):
            tail_scheduler.base_lrs = [cfg.optim.min_lr] * len(
                optimizer.param_groups
            )
            schedulers.append(tail_scheduler)
            milestones.append(cfg.training.num_steps - tail_steps)
        scheduler = lr_scheduler.SequentialLR(
            optimizer=optimizer,
            schedulers=schedulers,
            milestones=milestones,
        )
        checkpoint = train_and_validate(
            model=model,
            optimizer=optimizer,
            num_steps=cfg.training.num_steps,
            batch_size=cfg.training.batch_size,
            train_data=train_data,
            val_data=val_data,
            block_size=cfg.model.block_size,
            rank=rank,
            use_amp=cfg.training.use_amp,
            lr_scheduler=scheduler,
            log_freq_loss=cfg.training.log_freq_loss,
            max_norm=cfg.optim.max_norm,
            wandb_logging=wandb_logging,
            early_stopping_steps=cfg.training.early_stopping_steps,
        )

        if rank in [0, torch.device("cpu")]:
            # save model and optimizer state dicts
            save_checkpoint(
                state=checkpoint,
                filename=os.path.join(
                    output_dir,
                    "cp.pt",
                ),
            )

    # destroy process group if DDP was used (for clean exit)
    if cfg.training.use_ddp:
        cleanup()

    if rank in [0, torch.device("cpu")]:
        if wandb_logging:
            wandb.finish()

        if cfg.training.train:
            # load checkpoint with lowest validation loss for final evaluation;
            # device does not need to be specified, since the checkpoint will
            # be loaded on the CPU or GPU with ID 0 depending on where the
            # checkpoint was saved
            load_checkpoint(model=model, checkpoint=checkpoint)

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
        )


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """
    Entry point: check the config, set up logging, and (optionally) spawn one
    process per GPU for DDP.

    Args:
        cfg: configuration from Hydra containing keys and values
    """
    check_options(cfg)
    use_compact_log_format()

    # Hydra's per-run output dir (contains `run.log`, which captures the root
    # logger); checkpoints are saved there as well
    output_dir = HydraConfig.get().runtime.output_dir

    # define world size (number of GPUs)
    world_size = torch.cuda.device_count()

    if torch.cuda.is_available():
        list_gpus = [torch.cuda.get_device_name(i) for i in range(world_size)]
        logging.info(f"GPU(s): {list_gpus}\n")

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
