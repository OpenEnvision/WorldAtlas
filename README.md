<p align="center">
  <img src="assets/logo.png" width="640" alt="WorldAtlas"/>
</p>

<h1 align="center">
  WorldAtlas: A Unified Large-Scale Benchmark for<br>World Generation toward World Intelligence
</h1>

<p align="center">
  <a href="https://openenvision.github.io/index.html"><b>OpenEnvision</b></a>
</p>

<p align="center">
  <a href="https://github.com/OpenEnvision/WorldAtlas"><img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/></a>
  <a href="https://worldatlas.worldatlas-site.workers.dev/"><img src="https://img.shields.io/badge/Homepage-blue?style=for-the-badge&logo=google-chrome&logoColor=white" alt="Homepage"/></a>
  <a href="https://worldatlas.worldatlas-site.workers.dev/doc/benchmark/"><img src="https://img.shields.io/badge/Docs-4B8BBE?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Docs"/></a>
  <a href="https://worldatlas.worldatlas-site.workers.dev/doc/zh/"><img src="https://img.shields.io/badge/中文文档-07C160?style=for-the-badge" alt="中文文档"/></a>
  <a href="https://worldatlas.worldatlas-site.workers.dev/leaderboard/"><img src="https://img.shields.io/badge/Leaderboard-32CD32?style=for-the-badge&logo=google-chrome&logoColor=white" alt="Leaderboard"/></a>
  <a href="https://huggingface.co/datasets/OpenEnvisionLab/WorldAtlas"><img src="https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Dataset"/></a>
  <a href="https://modelscope.cn/datasets/OpenEnvision/WorldAtlas"><img src="https://img.shields.io/badge/Dataset-ModelScope-624AFF?style=for-the-badge&logoColor=white" alt="ModelScope Dataset"/></a>
  <a href="https://worldatlas.worldatlas-site.workers.dev/uncertain/"><img src="https://img.shields.io/badge/Dataset%20Gallery-8A2BE2?style=for-the-badge&logo=google-chrome&logoColor=white" alt="Dataset Gallery"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="MIT"/></a>
</p>

<p align="center"><em>Is your world model a consistent, controllable, and physically plausible scene renderer?</em></p>

---

<p align="center"><b>TL;DR</b> — WorldAtlas evaluates the published world-model integrations on image-conditioned generation (<code>image_static</code>, <code>image_dynamic</code>, plus a closed-loop memory track at 60s and 30s) across 5 dimensions.</p>

## 📢 News

- **[2026/12/08]** 🔒 WorldAtlas is now split into a **35% Public Evaluation Split** and a **65% Private Verification Split** to keep the leaderboard fair and prevent benchmark contamination. The public split (1,750 annotated images: 1,180 static + 570 dynamic with object masks, plus 336 closed-loop memory cases: 168 × 30s + 168 × 60s) is available on [Hugging Face](https://huggingface.co/datasets/OpenEnvisionLab/WorldAtlas) for self-evaluation, adapter development, and ablations. The private split and the reference video corpus (used for `JEDi` / `FVMD`) are held by the organizers for official verification. See the [Submission guide](https://worldatlas.worldatlas-site.workers.dev/doc/submission/) to get official results.
- **[2026/10/15]** 🚀 WorldAtlas is now open-sourcing as a preview! Released the dataset, evaluation code, model weights, leaderboard, and dataset gallery. 🌐

## ✨ Contributions

- **Unified Evaluation Protocol for World Generation.** We introduce WorldAtlas, the largest unified benchmark to date for video, 3D, 4D, and interactive world generation, which formulates the task as next-state generation and maps a single world specification onto each system's native interface, comparing heterogeneous models on task semantics rather than on a shared representation. 
- **Large-scale Diagnostic Suite for World Generation.** We curate 10,000 image and video evaluation instances spanning diverse scenes, viewpoint transformations, temporal dynamics, physical interactions, and action-conditioned transitions. The suite assesses whether a system can faithfully render a world, preserve its state across viewpoints and time, simulate plausible dynamics, and make targeted changes in response to interventions, enabling capability-specific diagnosis beyond aggregate perceptual scores.
- **Unified Evaluation of World Generation Paradigms.** We evaluate representative video, 3D, 4D, and interactive systems under a common capability framework, revealing a tradeoff between scalable visual synthesis and persistent world state. Visual fidelity does not establish a coherent, controllable world: state must persist across views and time, evolve plausibly, and change selectively in response to interventions.

## 🏆 Leaderboard

You're welcome to explore the latest results on our [hosted leaderboard](https://worldatlas.worldatlas-site.workers.dev/leaderboard/).

To submit your model, see the [Submission guide](https://worldatlas.worldatlas-site.workers.dev/doc/submission/) ([中文](https://worldatlas.worldatlas-site.workers.dev/doc/zh/submission/)).

## 🚀 Quick Start

Full hosted documentation is available in [Getting Started](https://worldatlas.worldatlas-site.workers.dev/doc/getting-started/) ([中文](https://worldatlas.worldatlas-site.workers.dev/doc/zh/getting-started/)). The essential in-repo steps are summarized below.

### 1. Prerequisites & Environments

- **System tools:** Linux with NVIDIA GPU, Python `>= 3.10`, `ffmpeg` + `ffprobe`, `git`, `git-lfs`, `wget`, `unzip`, and CUDA Toolkit (`nvcc` + C++ compiler) for compiled metric extensions.
- **Keep environments decoupled:** The main GPU evaluation environment (`numpy<2`), JAX distribution/trajectory overlay (`requirements/metrics-cu121.txt`), MegaSAM (`MEGASAM_PYTHON`), ViPE (`memory_loop`), and each generative model adapter run best in separate Python environments.

```bash
# Main GPU evaluation environment (install matching PyTorch CUDA wheels first)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements/eval-gpu.txt -e .

# Optional: JAX + V-JEPA overlay for fvmd, jedi, and trajan
# (use a --system-site-packages venv on top of your numpy<2 GPU eval env)
pip install -c requirements/metrics-cu121.txt jax jaxlib flax optax dm-haiku einops vjepa
```

### 2. Download Dataset & Build Manifests

Download the benchmark dataset (~73 GB, Apache-2.0) from [Hugging Face](https://huggingface.co/datasets/OpenEnvisionLab/WorldAtlas) (accept the dataset terms and run `huggingface-cli login` first) or [ModelScope](https://modelscope.cn/datasets/OpenEnvision/WorldAtlas) directly into `data/`:

```bash
# Download the full dataset into data/
huggingface-cli download OpenEnvisionLab/WorldAtlas \
  --repo-type dataset \
  --local-dir data

# Or download only a subset (e.g. image_static + its reference videos)
huggingface-cli download OpenEnvisionLab/WorldAtlas \
  --repo-type dataset \
  --local-dir data \
  --include "image/image_annotations.json" \
  --include "image/static/*" \
  --include "video/static/*"
```

Resulting layout under `data/` (matching `config/benchmark.yaml`):

```text
data/
├── image/
│   ├── image_annotations.json          # annotations for all 5,000 static & dynamic images
│   ├── static/                         # 3,372 images
│   │   └── <style>/<environment>/<scene>/<image>.{jpg,jpeg,png}
│   ├── dynamic/                        # 1,628 images + object masks
│   │   └── <style>/
│   │       ├── images/<motion_category>/<image>.{jpg,jpeg,png}
│   │       └── masks/<motion_category>/<stem>/{*.png,meta.json}
│   └── memory/
│       ├── 30s/                        # 480 initial images (.png) + cases.jsonl + name_mapping.csv + selection.json
│       └── 60s/                        # 480 initial images (.png) + cases.jsonl + name_mapping.csv + selection.json
└── video/                              # 4,961 real reference videos (benchmark.reference_corpus for jedi & fvmd)
    ├── static/                         # 4,000 videos (duration buckets: 0-5s, 5-10s, 10-20s)
    │   └── <style>/<environment>/<scene>/<duration_bucket>/<video>.mp4
    └── dynamic/                        # 961 videos
        └── videos/<motion_category>/<video>.mp4
```

```bash
# Build evaluation manifest (use --memory-duration-seconds 30 or 60 to select memory pool)
worldatlas build-manifest --config config/benchmark.yaml

# Index real reference videos for suite-level distribution metrics (jedi, fvmd)
worldatlas build-reference-corpus --config config/benchmark.yaml
```

### 3. Check Out Metric Sources & Download Checkpoints

```bash
# Check out pinned metric repos + apply runtime patches (or pass --suite image_static|image_dynamic|memory_loop)
python scripts/checkout_dependencies.py --metrics

# Download complete offline metric checkpoints for one suite or all suites into ckpt/
bash scripts/download_metric_checkpoints.sh --suite image_static
# Or download everything across image_static, image_dynamic, and memory_loop:
bash scripts/download_metric_checkpoints.sh --all

# Validate CLI and model configs (pass --model-config <yaml> to check one adapter's layout)
python scripts/check_installation.py
```

Metrics with compiled CUDA extensions (`DROID-SLAM`, `mega-sam/base`, `sam2`, `GroundingDINO`, `FeatUp`, `VFIMamba`, `vipe`) are documented in [`thirdparty/README.md`](thirdparty/README.md). Shared model backbone paths (`Wan2.1`, `umt5-xxl`, `t5-11b`, `Cosmos-Tokenize1`, `DA3-GIANT`) are documented in [`config/models/README.md`](config/models/README.md).

### Key Environment Variables

| Variable | Purpose | Default |
| --- | --- | --- |
| `WORLDATLAS_CHECKPOINT_ROOT` | Shared checkpoint root (redirects `ckpt/`, HF cache, Torch Hub cache) | `<repo>/ckpt` |
| `WORLDATLAS_PROJECT_ROOT` | Explicit repo root when installed as a non-editable wheel | Auto-detected |
| `MEGASAM_PYTHON` | Python interpreter of the dedicated `mega_sam` env for `camera_error` | Active `python` |
| `WORLDATLAS_HPSV3_BATCH_SIZE` | Frame batch size for `hpsv3_norm` (lower on `<80 GB` GPUs, e.g. `4`) | `20` |
| `WORLDATLAS_QUALITY_BATCH_SIZE` | Frame batch size for `pyiqa` (`clipiqa+`, `laion_aes`, `musiq`) | `8` |
| `WORLDATLAS_LOCAL_CHECKPOINT_CACHE` | Node-local fast scratch directory for staging large weights off NFS | `/dev/shm` → `$TMPDIR` |
| `WORLDATLAS_SKIP_LOCAL_CHECKPOINT_COPY` | Set to `1` to read directly from `ckpt/` without node-local staging | Unset |

## 🎮 Evaluate Your Model

1. Complete the setup in [Getting Started](https://worldatlas.worldatlas-site.workers.dev/doc/getting-started/).
2. Generate videos and score their content-bound evaluation manifest:

```bash
# End-to-end (generate + evaluate)
worldatlas run-model \
  --config config/benchmark.yaml \
  --model-config config/models/lingbot_world/lingbot_world.yaml \
  --suites image_static

# Evaluate a completed WorldAtlas generation run
worldatlas evaluate \
  --config config/benchmark.yaml \
  --manifest artifacts/predictions/my-model/evaluation_manifest.jsonl \
  --predictions-root artifacts/predictions/my-model \
  --model-name my_custom_model

# Sharded multi-GPU evaluation
python scripts/run_eval_shards.py --help
```

Reports land in `artifacts/benchmark/reports/<model>/` (`per_sample_scores.jsonl`, `per_metric_summary.json`, `per_dimension_summary.json`, `leaderboard.csv`).

**Generation suites** (what models produce and what the leaderboard scores)

| Suite | Conditioning | Typical control |
| --- | --- | --- |
| `image_static` | Single image | Camera path / pose, text prompt |
| `image_dynamic` | Image + mask / motion label | Dynamic prompt, object motion |
| `memory_loop` | Still image (interactive models) | Closed-loop 60s (`*_memory.yaml`) or 30s (`*_memory_30s.yaml`) rollout → long sequence |

**Reference video corpus**

| Collection | Role |
| --- | --- |
| `data/video/static` | Real-video reference corpus for `image_static` distribution metrics (`jedi`) |
| `data/video/dynamic` | Real-video reference corpus for `image_dynamic` distribution metrics (`jedi`, `fvmd`) |

These clips live under `data/video` and are indexed solely as `benchmark.reference_corpus` (not as evaluation suites). Image-conditioned predictions are scored *against* that corpus.

**Dimensions** (headline official metrics; full list on each dimension page)

| Dimension | Representative metrics |
| --- | --- |
| [Action control](https://worldatlas.worldatlas-site.workers.dev/doc/benchmark/metrics/dimensions/action-control/) | prompt alignment, camera error, motion accuracy, keystroke action / trajectory |
| [3D/4D consistency](https://worldatlas.worldatlas-site.workers.dev/doc/benchmark/metrics/dimensions/consistency-3d-4d/) | MEt3R consistency, reprojection error, optical flow AEPE, geometric consistency, photometric consistency, FVMD, JEDi |
| [Physics](https://worldatlas.worldatlas-site.workers.dev/doc/benchmark/metrics/dimensions/physics/) | motion magnitude, motion smoothness, physical FPS error, physical FPS percent error, intra-video FPS variation, TRAJAN |
| [Quality](https://worldatlas.worldatlas-site.workers.dev/doc/benchmark/metrics/dimensions/quality/) | perceptual quality, style consistency, image quality, HPSv3 norm, background consistency, segment continuity |
| [Long sequence / memory](https://worldatlas.worldatlas-site.workers.dev/doc/benchmark/metrics/dimensions/long-sequence/) | long-sequence metrics, object permanence, scene memory F1, closed-loop memory family |

`experimental` is a supplemental slice and does **not** enter formal headline aggregates.

## 🔌 Implement Your Model

WorldAtlas supports several control interfaces through the same YAML adapter contract:

| Type | Input | Suites | Status |
| --- | --- | --- | --- |
| **Image-conditioned** | Reference image + prompt | `image_static`, `image_dynamic` | ✅ Adapters in `config/models/` |
| **Camera-conditioned** | First frame + camera path / 6-DoF pose | `image_static` | ✅ e.g. RealCam-I2V, LingBot-World |
| **Action-conditioned** | First frame + discrete action / keystroke | `image_static` | ✅ e.g. MatrixGame, AlayaWorld |
| **Interactive / memory** | Closed-loop rollout from a still image | `memory_loop` | ✅ `*_memory.yaml` (60s), `*_memory_30s.yaml` (30s) |

**Steps**

1. Place upstream code under `thirdparty/<Name>/` (or set `repo_root`).
2. Download weights to `ckpt/<name>/`.
3. Add `config/models/<family>/<name>.yaml`.
4. Implement or extend an adapter in `worldatlas/models/adapters/` and register it in `worldatlas/models/registry.py`.

Minimal local-repo template:

```yaml
model:
  name: my-world-model
  family: my_world_model
  repo_root: thirdparty/MyModel
  checkpoint_dir: ckpt/my-model
  python_bin: python          # or a dedicated env interpreter
  entrypoint: infer.py
  output_ext: .mp4
  supported_suites: [image_static, image_dynamic]
  prompt_mode: prompt_target
  reference_mode: first_frame
  generation: { num_frames: 81, fps: 24 }
```

HTTP API template: [`config/models/video_api/template_video_api.yaml.example`](config/models/video_api/template_video_api.yaml.example). Adapter contracts: [Getting Started](https://worldatlas.worldatlas-site.workers.dev/doc/getting-started/).

## 📝 Citation

If you use WorldAtlas in your research, please cite:

```bibtex
@article{worldatlas2026,
  title   = {WorldAtlas: A Unified Large-Scale Benchmark for World Generation toward World Intelligence},
  author  = {OpenEnvision},
  year    = {2026},
  url     = {https://github.com/OpenEnvision/WorldAtlas}
}
```

## 🙏 Acknowledgement

This project builds upon the following excellent works:

- [MEt3R](https://arxiv.org/abs/2501.06336) — multi-view consistency
- [Depth Anything 3](https://github.com/DepthAnything/Depth-Anything-V3) — geometric / photometric reconstruction
- [FVMD](https://github.com/DSL-Lab/FVMD-frechet-video-motion-distance) — Fréchet video motion distance
- [JEDi](https://github.com/oooolga/JEDi) — video distributional similarity
- [TRAJAN](https://github.com/google-deepmind/tapnet) / BootsTAPIR — trajectory reconstruction
- [MegaSAM](https://github.com/mega-sam/mega-sam) / DROID-SLAM — camera and reprojection
- [HPSv3](https://github.com/MizzenAI/HPSv3) — human preference score
- [SAM 2](https://github.com/facebookresearch/sam2) / [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) — motion-region supervision
- [RAFT](https://github.com/princeton-vl/RAFT) / SEA-RAFT — optical flow
- [TransNetV2](https://github.com/soCzech/TransNetV2) — scene-boundary detection
- [AMT](https://github.com/MCG-NKU/AMT) / VFIMamba — temporal interpolation
- … and the upstream world-model repositories listed under [`thirdparty/`](thirdparty/README.md)

## 📧 Contact

Open an [Issue](https://github.com/OpenEnvision/WorldAtlas/issues) or Pull Request, or email `jiadonghou3@gmail.com`.

## 📄 License

- **Code in this repository:** [MIT License](LICENSE)
- **Model weights:** subject to each upstream project's license
- **Benchmark media:** subject to the dataset license under which you obtained the assets

---

**WorldAtlas** · [Homepage](https://worldatlas.worldatlas-site.workers.dev/) · [GitHub](https://github.com/OpenEnvision/WorldAtlas) · [Documentation](https://worldatlas.worldatlas-site.workers.dev/doc/benchmark/)
