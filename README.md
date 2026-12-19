# Language Model for Shakespeare
A language model to generate Shakespearish text.

## Tokenizer
Note that the tokenizer `bpe_tokenizer_37k.json` used here was obtained by training on the training, validation and test data of the IWSLT2017 DE-EN data. This is the same data that the transformer sees. However, in this [video](https://www.youtube.com/watch?v=zduSFxRajkE), Karpathy recommends to use different data, so you might want to do that.

Also, please note that the BPE tokenizer was first trained specifying the special tokens `[UNK]`, `[CLS]`, `[SEP]`, `[PAD]` and `MASK`. Later, I modified my code such that only `[UNK]` and `[PAD]` are special tokens appearing in the vocabulary, and added `[SOS]` as a start of sentence token. To avoid having to retrain the tokenizer for about two days on a consumer-grade CPU, I modified the used vocabulary [`bpe_tokenizer_37k.json`](transformer/bpe_tokenizer_37k.json) by removing the special token `[CLS]` and usnig `[SOS]` instead. This modification happened in-place.

## Run
First build the docker container,
```
docker build -f Dockerfile -t transformers:1.0.0 .
```
The `docker run` commands below run the container as your host user (`--user $(id -u):$(id -g)`), so that files written to the mounted directory (datasets, checkpoints, `meta.json`) are owned by you and not by root.

Configuration is done with [Hydra](https://hydra.cc/). Dataset preparation settings live in [`configs/data_prep.yaml`](configs/data_prep.yaml); training and evaluation settings live in [`configs/train_evaluate.yaml`](configs/train_evaluate.yaml). Values can be overridden from the command line, e.g. `train_split=0.9` for data preparation or `training.batch_size=64 training.num_steps=2500` for training/evaluation. To check all available config keys, look at the relevant file. `dataset_name` is present in both files (top-level in `data_prep.yaml` and under `training` in `train_evaluate.yaml`) and must be set consistently when preparing data and running training/evaluation. For a hyperparameter sweep, add `hydra.mode=MULTIRUN` and comma-separated values, e.g. `hydra.mode=MULTIRUN training.num_steps=100,1000`.

### Shakespeare
To run the preprocessing for the Shakespeare dataset, run
```
docker run \
    --shm-size 512m \
    --rm \
    --user $(id -u):$(id -g) \
    -v $(pwd):/app \
    --gpus all \
    -it transformers:1.0.0 \
    uv run --no-project /app/transformer/data.py dataset_name=shakespeare train_split=0.9
```
This saves two tensor files and one `.json` file containing the metadata. Note that for the Shakespeare dataset, a character-level tokenization is chosen, i.e. one token is one character.

Then to run the training,
```
docker run \
    --shm-size 512m \
    --rm \
    --user $(id -u):$(id -g) \
    -v $(pwd):/app \
    --gpus all \
    -it transformers:1.0.0 \
    uv run --no-project /app/transformer/run.py
```
Checkpoints and the log file (`run.log`) are written to Hydra's per-run output dir `outputs/<date>/<time>/`; load a checkpoint from there via `model.loading_path=outputs/<date>/<time>/cp_....pt`.

I achieved a mean min validation loss of $1.4708 \pm 0.0051$ across 4 runs with different seed numbers (`training.seed_number`) with the following config:
```
docker run \
    --shm-size 512m \
    --rm \
    --user "$(id -u):$(id -g)" \
    -v "$(pwd):/app" \
    --gpus all \
    -it transformers:1.0.0 \
    uv run --no-project /app/transformer/run.py \
        model.dropout_rate=0.2 \
        optim.lr=1e-3 \
        optim.min_lr=1e-4 \
        optim.beta_2=0.999 \
        optim.weight_decay=0.1 \
        optim.warmup_steps=225 \
        training.num_steps=2250 \
        training.seed_number=0 \
        training.early_stopping_steps=600 \
        model.embedding_dim=384 \
        model.num_heads=6 \
        model.dim_feedfwd=1536 \
        training.batch_size=32 \
        model.block_size=1024 \
        generation.max_new_tokens=100 \
        training.log_freq_loss=100
```
I achieved the lowest min val loss ($1.4636$) with seed $128$ after $1,800$ steps. Sampling from this model with the prompt `JULIET` yields the following generated text:
```
JULIET:
There else I mischarge: Emilia, that raised them;
Therefore we shall have too late the earth;
And when the matter?

JULIET:
Go, nurse! thy sways are unto your husband.

Nurse:
Will you not; thine as this crown your husband.

JULIET:
Why, my lord! which that do your grace
May we desert call our vows, back even invery drayance?

Nurse:
To-morrow?  straight is grief: we have spoken!
Think you are nurse to craved you.

JULIET:
Bid that will be gone?

Nurse:
Faith, in blessed better your knit to him.

JULIET:
I beseech your uncle, give us forfeits your grace.

Nurse:
You will join but hide with your business,
Of the build noble lend at your hands.

JULIET:
Good morrow! bad! look you, that mark you took.
I pray thee--
Well you now, man, daughter me in discreetion,
And beat leisure in lawful means,
Are in the times, bad, might forgettion,
So I will be sorrow'd in her to envy.

JULIET:
Well I joys of you to come again,
And your last third give me need my daughter.

Nurse:
Well, well day?
```

### OpenWebText
To run the preprocessing for the OpenWebText dataset, run
```
docker run \
    --shm-size 512m \
    --rm \
    --user $(id -u):$(id -g) \
    -v $(pwd):/app \
    --gpus all \
    -it transformers:1.0.0 \
    uv run --no-project /app/transformer/data.py dataset_name=openweb train_split=0.9 num_proc=4
```
This saves two tensor files. Note that the GPT2 tokenizer is used, which uses BPE.
```
docker run \
    --shm-size 512m \
    --rm \
    --user $(id -u):$(id -g) \
    -v $(pwd):/app \
    --gpus all \
    -it transformers:1.0.0 \
    uv run --no-project /app/transformer/run.py training.dataset_name=openweb
```
In order to generate text from a pre-trained model, run
```
docker run \
    --shm-size 512m \
    --rm \
    --user $(id -u):$(id -g) \
    -v $(pwd):/app \
    --gpus all \
    -it transformers:1.0.0 \
    uv run --no-project /app/transformer/run.py training.dataset_name=openweb training.train=false model.loading_path=<loading_path>
```

### Resume training
To resume training, pass `model.loading_path=<path>`.

Currently, when loading a checkpoint, the learning rate scheduler (linear warmup + cosine annealing) sets `T_max` to the value from the checkpoint.
Thus, do not increase the number of steps when continuing training.

### Checkpoints
During training, the checkpoint `cp.pt` corresponding to the lowest validation loss is saved (rank 0 only). Additionally, with `training.checkpoint_freq=N`, a checkpoint `cp_step_<step>.pt` is saved every `N` steps, independently of logging (`null`, the default, disables it). Every checkpoint stores the model, optimizer, lr scheduler and step/early-stopping state, so any of them can be used to resume training via `model.loading_path`.

The stored validation loss is the mean over the last `log_freq_loss` validation batches (one validation batch per step); for a `cp_step_<step>.pt` saved before the first log step, it is `null`.

### Optimization
The code uses a linear warmup of the learning rate to `cfg.optim.lr` in `cfg.optim.warmup_steps` with `cfg.warmup_start_factor`, and then cosine anneals it to `cfg.optim.min_lr`.

Weight decay in [AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html) is used only for the non-embedding and non-LayerNorm layers.

### W&B
If you want to log some metrics to [Weights & Biases](https://wandb.ai/), append `training.wandb__api_key=<api_key>` to the `uv run` command (e.g. `training.wandb__api_key=2fru...`).

## Positional Encoding
For an embedding dimension of $48$ and a sequence length of $96$, the following two plots are visualizations of the positional encoding:

<div style="display: flex; justify-content: center;">
    <img src="visualiz/positional_encoding_all_embedding_dims.png" alt="Description" width="600"/>
</div>
<br>

<div style="display: flex; justify-content: center;">
    <img src="visualiz/positional_encoding_few_embedding_dims.png" alt="Description" width="600"/>
</div>
<br>

## Pre-commit
Run
```
pre-commit run --all-files
```
Also take a look at [.pre-commit-config.yaml](.pre-commit-config.yaml)

For the chosen BPE tokenizer, the total number of *train* tokens is `8.8`M.
