# SZU OpenCLIP ViT-B/32 Image Encoder (NumPy)

A course project that implements the **image-tower forward pass** of the supplied OpenCLIP ViT-B/32 checkpoint using NumPy. The implementation is intended to reproduce the supplied FP32 reference outputs; it does **not** train or update model parameters.

Repository: https://github.com/XING12488/SZU-OpenCLIP-ViT-B32-NumPy

## 1. Project goal

Implement the six assessed parts in `image_encoder.py`:

1. `ImageEncoder.patchify`: split each 224×224 RGB image into 49 patches.
2. `MultiHeadAttention.split_heads`: arrange features as 12 attention heads.
3. `MultiHeadAttention.__call__`: calculate Q/K/V attention, merge heads and project.
4. `TransformerBlock.__call__`: perform attention, the two residual paths and the MLP.
5. `ImageEncoder.embed`: project patches, prepend CLS and add positional embeddings.
6. `ImageEncoder.__call__`: select CLS, apply post-LayerNorm and projection, then unit-normalize the 512-dimensional output.

The implementation uses NumPy operations. The model weights are fixed; no learning, fine-tuning or optimizer is used.

## 2. Model configuration

| Item | Value |
|---|---:|
| Model | OpenCLIP ViT-B-32 (course-finetuned checkpoint) |
| Input | `[B, 3, 224, 224]`, float32 |
| Patch size | 32×32 |
| Number of patches | 49 |
| CLS + patch tokens | 50 |
| Transformer width | 768 |
| Transformer blocks | 12 |
| Attention heads | 12 (64 dimensions per head) |
| MLP width | 3072 |
| Output | `[B, 512]`, float32, unit-normalized |
| Activation | GELU (erf form) |
| LayerNorm epsilon | `1e-5` |

## 3. Repository structure

```text
.
├── image_encoder.py              # six assessed NumPy implementation tasks
├── helpers.py                    # supplied LayerNorm, GELU, attention and normalization helpers
├── preprocess_image.py           # supplied image preprocessing
├── runtime.py                    # loads images and checkpoint arrays
├── run.py                        # command-line encoder
├── check.py                      # staged numerical checks against course references
├── transformer_steps.py           # small illustrative Transformer calculation
├── README.md                     # project documentation
├── .gitignore                    # local data and generated file exclusions
├── manifest.json                 # course checkpoint manifest
├── config.json                   # fixed model configuration
├── requirements.txt              # Python dependencies
├── weights/
│   └── manifest.json             # checkpoint tensor names, shapes and fingerprints
├── assets/
│   ├── images/                    # ten supplied test images
│   ├── images.json               # image IDs and metadata
│   └── manifest.json             # reference-data fingerprint metadata
├── docs/
│   ├── numerical_checks_pass.png # actual numerical-check screenshot
│   └── run_output_10x512.png     # actual encoder run screenshot
└── SOURCE-MANIFEST.json           # source/provenance manifest from the course package
```

The model checkpoint and numerical reference arrays are intentionally not committed to this public repository. See [Data and checkpoint setup](#5-data-and-checkpoint-setup).

## 4. Environment and installation

- Python 3.9 or later
- NumPy
- Pillow
- `imageio` is included for the classroom image example; it is not needed by the main encoder path.
- No GPU, PyTorch, OpenCLIP Python package or network access is needed at runtime once the course files are in place.

Clone the repository and enter its root directory:

```bash
git clone https://github.com/XING12488/SZU-OpenCLIP-ViT-B32-NumPy.git
cd SZU-OpenCLIP-ViT-B32-NumPy
```

Create and activate a virtual environment if desired, then install:

```bash
python -m pip install -r requirements.txt
```

## 5. Data and checkpoint setup

The course distributes the learned visual checkpoint and reference arrays separately from this source repository. They are omitted here because they are large course-provided binary files, not source code.

Obtain the original course attachment through the course platform / instructor-provided distribution. Keep the supplied files unchanged and place them at these exact paths:

```text
weights/image_encoder.npz
assets/reference_outputs.npz
```

The repository already contains `weights/manifest.json` and `assets/manifest.json`. Do not replace or edit these manifests. They allow `check.py` to verify that the supplied checkpoint, tensors, images and reference arrays are the expected course files.

- `run.py` requires `weights/image_encoder.npz`.
- `check.py --stage all` requires both `weights/image_encoder.npz` and `assets/reference_outputs.npz`.
- The ten test images are included under `assets/images/`.

Do not upload the course checkpoint or reference arrays to this repository unless the instructor explicitly authorizes redistribution.

## 6. Run the encoder

From the repository root:

```bash
python run.py --output output_tokens.npz
```

The default run processes the ten supplied images and saves their IDs and output vectors in `output_tokens.npz`.

To process other images:

```bash
python run.py --images path/to/image_a.jpg path/to/image_b.png --output my_tokens.npz
```

Expected terminal message for the supplied ten-image run:

```text
Saved (10, 512) to output_tokens.npz
```

The output file contains:
- `ids`: image IDs in input order
- `output_tokens`: float32 array with shape `[B, 512]`

`output_tokens.npz` is generated output and is ignored by Git.

## 7. Numerical validation

After placing the two course-provided NPZ files at the paths above, run:

```bash
python check.py --stage all
```

The staged checks cover:

- `assets`: checkpoint tensor names, shapes, hashes, images and reference-file integrity
- `preprocess`: image preprocessing
- `patches`: patch extraction
- `tokens`: patch projection, CLS and positional embeddings
- `block0`: first Transformer block
- `last_tokens`: final 50×768 token sequence
- `output`: final 512-dimensional image output
- `batch`: reordered and duplicated batch inputs

The following results were recorded in a local Windows CMD run and reproduced in the reorganized project directory. All eight checks passed.

| Stage | Output shape | Max absolute error | Mean absolute error | Result |
|---|---|---:|---:|---|
| assets | 152 visual tensors; 10 image/reference pairs | — | — | PASS |
| preprocess | `(10, 3, 224, 224)` | 0 | 0 | PASS |
| patches | `(2, 49, 3072)` | 0 | 0 | PASS |
| tokens | `(2, 50, 768)` | 4.005e-05 | 1.289e-06 | PASS |
| block0 | `(2, 50, 768)` | 7.063e-06 | 3.250e-07 | PASS |
| last_tokens | `(2, 50, 768)` | 4.768e-05 | 2.696e-06 | PASS |
| output | `(10, 512)` | 5.439e-07 | 8.311e-08 | PASS |
| batch | `(3, 512)` | 4.619e-07 | 7.632e-08 | PASS |

The checks use `abs(actual - reference) <= atol + rtol * abs(reference)`, with `rtol=2e-4`, preprocessing `atol=2e-6`, intermediate token/patch `atol=2e-4`, and output/batch `atol=2e-5`. Reference arrays are used only for verification, never as encoder inputs.

The final output error is small relative to the absolute tolerance, and the batch check confirms numerical agreement for reordered and duplicated inputs. These checks establish agreement on the supplied cases, not performance on every possible input.

**Numerical checks:**

![Numerical validation](docs/numerical_checks_pass.png)

**Encoder run:**

![Encoder output](docs/run_output_10x512.png)

These are numerical-equivalence checks against the course's independent FP32 references, not image-compression metrics such as PSNR, SSIM or compression ratio.

## 8. Implementation notes

- Patch vectors preserve the required channel-height-width flattening order.
- Q/K/V and MLP weights stored as `[out, in]` are multiplied using their transposes.
- Attention tensors are reshaped to `[B, H, N, D/H]`; only the last two axes of keys are exchanged for the score calculation.
- The image Transformer block uses two residual additions.
- The visual output projection is stored as `[768, 512]` (`[in, out]`) and is not transposed.
- The final vector is normalized to unit length.

## 9. Scope and limitations

This project reproduces the image encoder forward calculation for the supplied fixed checkpoint. It does not train the model, implement the text tower, provide a tokenizer, or reproduce the complete multimodal CLIP application. The checkpoint is image-only and must not be substituted for the final project's full image/text checkpoint.

## 10. Credits and assistance

The assignment scaffold, checkpoint, test images, reference outputs, helper functions, runtime utilities, classroom examples and course documents are course-provided materials. The assessed implementation work is in `image_encoder.py` and covers the six tasks listed in Section 1. `SOURCE-MANIFEST.json` records the original course package provenance. Classroom examples, practice materials and the original assignment instructions are not included in this repository; they remain available through the original course distribution.

Generative AI (ChatGPT) was used to review the completed code, interpret the numerical checks, organize the repository and README, and assist with report preparation and Git troubleshooting. The recorded numerical results were produced by local execution of the project.

## 11. References

- SZU Python Project 1: original assignment attachment and lecture materials, distributed through the course platform / instructor.
- OpenCLIP ViT-B/32 model architecture and the course-supplied fixed visual checkpoint.
