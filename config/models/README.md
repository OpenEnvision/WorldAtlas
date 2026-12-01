# Model configurations

The public integrations are scoped to models appearing in at least one of the
published image-static, image-dynamic, 60-second memory or 30-second memory
leaderboards (snapshot checked on 2026-10-08). Unlisted model families and their
standalone configurations are excluded. Shared runtime and metric dependencies
remain where a retained model needs them.

A published score does not imply an in-tree generation adapter: AC3D, Astra and
CogVideo results were imported, and their generation integrations are not bundled.
Generic adapter contracts and the HTTP API template remain available for adding a
new model. Configuration availability is not a claim of GPU reproduction.

Each model family has its own directory, matching the grouping in
`worldatlas/models/adapters/`. Variants such as Base/Fast, checkpoint sizes,
and Memory durations stay together and keep their existing filenames.

```text
config/models/
├── lingbot_world/
│   ├── lingbot_world.yaml
│   ├── lingbot_world_fast.yaml
│   ├── lingbot_world_fast_memory.yaml
│   └── lingbot_world_fast_memory_30s.yaml
├── solarwm/
│   ├── solarwm.yaml
│   └── solarwm_h3.yaml
└── worldcrafter/
    ├── worldcrafter_fast.yaml
    └── worldcrafter_fast_memory.yaml
```

Pass the grouped path to commands, for example
`--model-config config/models/lingbot_world/lingbot_world_fast.yaml`.
API configuration templates (`*.yaml.example`) also live in their model directory.

The model config loader still accepts old flat paths such as
`config/models/lingbot_world_fast.yaml` when the filename uniquely identifies a
config. Existing files, including frozen job snapshots, take precedence.
New scripts should use the grouped paths; Python consumers of roster basenames
can use `worldatlas.models.config.find_model_config(config_dir, filename)`.

Public configurations use `python_bin: python` from the active environment,
`thirdparty/<name>` for source, and `ckpt/<name>` for weights. Install the selected
upstream environment before generation. To keep inference separate from metric
evaluation, copy the configuration to `<name>_local.yaml` and set `python_bin` to
that inference environment's absolute interpreter path. Local configurations
are ignored by Git and excluded from source distributions.

Memory variants are shipped as complete YAML files and can be edited directly.
Their durations, source pools and trajectory settings must match the evaluation
protocol. When enumerating public model configs, use `rglob("*.yaml")` and exclude
local/debug overrides. See [Getting Started](https://worldatlas.worldatlas-site.workers.dev/doc/getting-started/) for a complete run.

## Shared backbone checkpoints

Several model adapters and metrics share canonical Hugging Face subdirectories
under `ckpt/` (or `$WORLDATLAS_CHECKPOINT_ROOT`), defined in
`HF_REPO_SUBPATHS` inside [`worldatlas/common/checkpoints.py`](../../worldatlas/common/checkpoints.py).
Downloading each shared backbone once avoids duplicate copies across models:

| Hugging Face Repo ID | Canonical Local Directory under `ckpt/` |
| --- | --- |
| `Wan-AI/Wan2.1-T2V-1.3B` | `ckpt/Wan2.1-T2V-1.3B` |
| `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | `ckpt/Wan2.2-TI2V-5B-Diffusers` |
| `google/umt5-xxl` | `ckpt/google/umt5-xxl` |
| `google-t5/t5-11b` | `ckpt/t5-11b` |
| `nvidia/Cosmos-Tokenize1-CV8x8x8-720p` | `ckpt/Cosmos-Tokenize1-CV8x8x8-720p` |
| `depth-anything/DA3-GIANT` (`DA3-GIANT-1.1`) | `ckpt/DA3-GIANT` |
| `depth-anything/DA3NESTED-GIANT-LARGE-1.1` | `ckpt/depth-anything--DA3NESTED-GIANT-LARGE` |
| `facebook/dinov2-base` | `ckpt/models--facebook--dinov2-base` |
| `mhamilton723/FeatUp` | `ckpt/mhamilton723--FeatUp` |
| `openai/clip-vit-base-patch16` | `ckpt/huggingface/hub/models--openai--clip-vit-base-patch16` |
| `openai/clip-vit-base-patch32` | `ckpt/openai--clip-vit-base-patch32` |
