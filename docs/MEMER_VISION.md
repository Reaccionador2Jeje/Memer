# Memer Vision — independent AtDev image models

Memer Vision is a text-conditioned pixel diffusion baseline. It initializes
random weights; training learns to predict clean pixel data from random noise,
captions and a cosine noise schedule. Inference starts from seeded Gaussian
noise and iteratively denoises using DDIM-style updates and classifier-free
guidance. It **never invokes the synthetic dataset renderer during inference**,
an external diffusion service, or a pretrained model.

The network is a small residual MLP, not a convolutional U-Net or high-resolution
latent diffusion transformer. The released checkpoints know a narrow vocabulary
of geometric shapes or stylized icon objects. They cannot generate arbitrary
photographs, people, or scenes. Actual resolution is 16 or 32 pixels. Enlarging
for display adds no detail.

## Install and train

On Debian or Linux:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[vision]'
export OPENBLAS_NUM_THREADS=4
memer image train --preset tiny --steps 2500 --examples 3000 \
  --output checkpoints/memer-vision-tiny-train.npz \
  --export checkpoints/memer-vision-tiny.npz
memer image train --preset base --steps 2500 --batch-size 24 --examples 3000 \
  --output checkpoints/memer-vision-base-train.npz \
  --export checkpoints/memer-vision-base.npz
memer image train --preset icons --benchmark icons --steps 2200 --batch-size 24 --examples 3500 \
  --output checkpoints/memer-vision-icons-train.npz \
  --export checkpoints/memer-vision-icons.npz
```

Both synthetic benchmarks produce original pairs deterministically from a seed,
with distinct train and validation seeds. The geometry benchmark depicts circles,
squares, triangles, diamonds and crosses in six colors on white or black.
The icon benchmark depicts rockets, houses, robots, trees, flowers, cars, boats
and mountains. The caption encoder maps common Spanish words to English tokens.
It does not understand arbitrary language. A bag-of-words encoder also does not
preserve complex relationships or word order.

The **large** profile (64×64, width 768) is defined but not trained in the
initial release. CUDA support uses optional CuPy and requires a supported
NVIDIA system; it is untested on GPU. The measured runs used CPU.

## Use the weights

```bash
memer image inspect checkpoints/memer-vision-base.npz
memer image generate checkpoints/memer-vision-base.npz \
  --prompt "triángulo verde sobre fondo blanco" --seed 43 --steps 40 \
  --guidance 2.3 --upscale 8 --output triangle.png
memer image generate checkpoints/memer-vision-icons.npz \
  --prompt "cohete rojo sobre fondo negro" --seed 43 --output rocket.png
```

The generator reports unknown caption tokens and rejects captions containing no
known words. Use the original model's vocabulary for meaningful output. The
upscale switch is an optional nearest-neighbor display enlargement.

Resume from the full training file using the same data and hyperparameters,
with a greater **total** step target. Weights-only export cannot resume AdamW.

## Train from a real licensed image dataset

Create a local directory with images and a UTF-8 JSONL manifest:

```json
{"image":"images/example1.png","caption":"a red house in a snowy forest"}
{"image":"images/example2.jpg","caption":"a blue mountain at dusk"}
```

Run:

```bash
memer image train --preset base --manifest data/captions.jsonl \
  --examples 5000 --steps 10000 --output checkpoints/custom-train.npz
```

The loader reads local images only, rejects path escapes and oversized inputs,
deduplicates identical files, center crops, resizes and creates a deterministic
10% validation split by image. Captions are part of the checkpoint's dataset
fingerprint. Use images whose licenses permit training; document the original
sources and do not include private or sensitive content. A truly general
generator needs a far larger, diverse dataset, much more computation, stronger
spatial architecture and substantial evaluation.

## Memer Core tool

```bash
MEMER_IMAGE_CHECKPOINT=checkpoints/memer-vision-icons.npz \
MEMER_IMAGE_MODEL_NAME=memer-vision-icons \
memer serve --host 127.0.0.1 --port 8000
```

```bash
curl http://127.0.0.1:8000/v1/images/models
curl -X POST http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"memer-vision-icons","prompt":"cohete rojo sobre fondo negro","seed":43,"steps":40}'
```

This returns a base64-encoded PNG with the actual dimensions, model name and any
unknown caption tokens. The image API shares existing authentication and
bounded inference concurrency with the text API. Production requires a valid
Memer API key. Configure allowed CORS origins with `MEMER_CORS_ORIGINS`.
The existing text API continues working separately. This is a real tool API;
the small A3 language model does not yet autonomously call it. The Cloudflare
web playground is a separate pending step, as Python/NumPy inference needs
a compatible runtime or a JavaScript/WASM port.

## Validation

Tests numerically compare backward gradients, verify decreasing denoising loss,
deterministic sampling, caption conditioning, exact optimizer resume and the
authenticated HTTP image endpoint.

## Actual initial CPU training results

Measured on December 24, 2026, from random parameters. The two geometry models
resumed their first training checkpoints, retaining optimizer and RNG state.

| Model | Parameters | Native resolution | Total steps | Training pairs | Held-out pairs | Validation MSE start → final |
|---|---:|---:|---:|---:|---:|---:|
| Vision Tiny | 449,856 | 16×16 | 2,500 | 3,000 | 128 | 0.61953 → 0.02161 |
| Vision Base | 2,965,632 | 32×32 | 2,500 | 3,000 | 128 | 0.62278 → 0.02901 |
| Vision Icons | 1,847,808 | 32×32 | 2,200 | 3,500 | 128 | 0.60648 → 0.03501 |

The validation includes different random renderings and noise, not unseen
object categories. MSE measures denoising, not general artistic quality or
factual understanding. Representative seeded generations demonstrate learned
shapes and objects; boundaries and colors sometimes blur or deviate from
captions. All images are tiny native resolution.
