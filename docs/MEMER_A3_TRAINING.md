# Memer A3: independent training

A3 adds a new NumPy-based decoder-only Transformer to the existing Memer
repository. It does not send prompts or data to another model or require API keys.
The legacy A2 JSON checkpoints use a different architecture and remain supported
by the original trainer; A3 starts from its own random weights.

## Set up on Debian

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[train]'
export OPENBLAS_NUM_THREADS=2
bash scripts/train-memer-a3.sh
```

Training is performed on your chosen compute, not on dedicated ChatGPT Business
GPUs. For CUDA, install the CuPy distribution that matches your NVIDIA driver
and CUDA runtime, then pass `--device cuda`. That optional device path is not
validated on hardware in the initial development run.

## Profiles

| Profile | Layers | Width | Heads | Context | Parameters with 4096 actual tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| tiny | 2 | 64 | 4 | 64 | 366,336 |
| laptop | 4 | 128 | 4 | 128 | 1,334,016 |
| base | 6 | 384 | 6 | 1024 | 12,613,632 |
| large | 8 | 640 | 10 | 1024 | 42,666,240 |

Actual counts depend on the learned vocabulary. Use the startup JSON or
`memer trainer inspect` for the exact number. AdamW holds two FP32 moment
tensors in addition to the FP32 weights; temporary gradients and attention
activations increase RAM/VRAM further. Start with tiny on a low-end system.

## Train with your own data

`memer trainer train` accepts multiple UTF-8 .txt or .jsonl corpora. Text
documents are one line each unless formatted as the existing A2 dialogue,
which groups consecutive role lines into a complete turn. JSONL records can
contain a `text` string or `messages` with user, assistant and system roles.
Keep a distinct validation file, or allow a deterministic document-level 10%
holdout. Exact duplicate documents are removed and train/validation overlap is
rejected. The BPE tokenizer learns only from training documents. Checkpoint
metadata records corpus SHA-256 fingerprints and document counts. Retain the
source, license and version of every additional dataset; don't scrape private
chats, keys, copyrighted books or unlicensed code.

```sh
memer trainer train data/train.jsonl --validation data/validation.jsonl \
  --preset base --vocab-size 4096 --steps 5000 --batch-size 1 --accumulate 8 \
  --output checkpoints/base-train.npz --export checkpoints/base-seed.npz
```

Both corpora need more tokens than the context size. The current A2 dataset
is too small for a meaningful 1024-token training run. Do not confuse
parameter count or lower validation loss with assistant capability. For
general-purpose training, build a much larger, licensed bilingual corpus and
evaluate contamination, factual accuracy, and held-out natural language tasks.

## Resume, evaluate, generate and serve

```sh
# --steps is a total target, not additional steps.
memer trainer train datasets/memer-es-train.txt --validation datasets/memer-es-validation.txt \
  --resume checkpoints/memer-a3-train.npz --steps 500 \
  --output checkpoints/memer-a3-train.npz --export checkpoints/memer-a3-seed.npz

memer trainer inspect checkpoints/memer-a3-seed.npz
memer trainer evaluate checkpoints/memer-a3-seed.npz datasets/memer-es-validation.txt
memer generate checkpoints/memer-a3-seed.npz --prompt $'Usuario: Hola.\nMemer:'
memer checkpoint validate checkpoints/memer-a3-seed.npz
MEMER_PROVIDER=native MEMER_MODEL_NAME=memer-a3 \
  MEMER_CHECKPOINT_PATH=checkpoints/memer-a3-seed.npz memer serve
```

Resume requires the exact same corpus, batch size, gradient accumulation, seed,
learning rate and weight decay. It restores Adam moments, step and NumPy random
generator state. Checkpoints are atomic NPZ files without pickle. Use
`--export` for a smaller weights-only inference file; this file cannot resume
training. Keep training files private if they contain potentially sensitive
learned text. Only load checkpoints from trusted sources.

Memer Core's existing authentication and concurrency limits remain in effect.
The accelerated provider currently performs CPU inference with full context
recomputation (no KV cache or streaming). The existing API response schema is
unchanged.

## Development tests

```sh
OPENBLAS_NUM_THREADS=2 python -m unittest discover -s tests -p test_accelerated_training.py -v
```

Tests cover causality, tied embeddings, gradients against finite differences,
training loss decrease, exact optimizer resume, UTF-8 and corpus leakage.
CI also smoke-trains, resumes, validates and generates.

## Initial measured training (December 24, 2026)

Both runs started with random weights on CPU and used the existing Spanish
A2 train/validation files: 4,075 training tokens and 704 held-out tokens
after learning a 512-token BPE vocabulary.

| Run | Parameters | Steps | Tokens processed | Initial validation loss | Final validation loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| tiny (first run) | 136,960 | 350 | 89,600 | 6.2361 | 3.1300 |
| tiny (resumed) | 136,960 | 500 total | 128,000 total | 6.2361 | 3.1889 |
| base (context 128) | 10,893,312 | 40 | 5,120 | 6.4210 | 3.9156 |

The tiny model's validation worsened slightly from step 350 to step 500;
this is evidence that more repeats are not necessarily useful. The base model
has many more parameters but has seen fewer training tokens. Neither is a
general-purpose assistant. The immediate next step is more licensed training
data and a meaningful held-out task suite, not more repetitions of this corpus.
