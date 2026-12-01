# Third-party dependencies

WorldAtlas uses pinned upstream repositories under `thirdparty/`. The authoritative
source list is [`sources.lock.json`](sources.lock.json), including full commit IDs
and SHA-256 checksums for runtime patches.

```bash
# List all pinned sources with [metric], [shared], or [model] tags
python scripts/checkout_dependencies.py --list

# Check out all pinned benchmark metric sources (recommended for evaluation)
python scripts/checkout_dependencies.py --metrics

# Or check out only the metric sources needed for a single suite
python scripts/checkout_dependencies.py --suite image_static
python scripts/checkout_dependencies.py --suite image_dynamic
python scripts/checkout_dependencies.py --suite memory_loop

# Check out a specific model adapter source and verify revision + patch checksums
python scripts/checkout_dependencies.py lingbot-world
python scripts/checkout_dependencies.py lingbot-world --check
```

The installer initializes nested submodules and applies recorded patches (see
[`patches/README.md`](patches/README.md)). It refuses to reset existing checkouts
at another revision. Use `--all` only if you need every model and metric source.

`.gitmodules` registers the 16 dependencies stored as Git submodules. Additional
sources are installed explicitly by the same helper. Recursive cloning alone
does not prepare every model. The tables below describe their roles; the lock
file, including additional model variants, controls the actual revisions.

## Model sources

Only dependencies of retained leaderboard integrations are listed below.

| Source | Upstream | Configurations |
| --- | --- | --- |
| `ABot-World` | [amap-cvlab/ABot-World](https://github.com/amap-cvlab/ABot-World.git) | [abot_world/](../config/models/abot_world/) |
| `AlayaWorld` | [AlayaLab/AlayaWorld](https://github.com/AlayaLab/AlayaWorld.git) | [alayaworld/](../config/models/alayaworld/) |
| `AlayaWorld-v1.1` | [AlayaLab/AlayaWorld](https://github.com/AlayaLab/AlayaWorld.git) | [alayaworld/](../config/models/alayaworld/) |
| `Astronex-World` | [Astronex-Robotics/Astronex-World](https://github.com/Astronex-Robotics/Astronex-World.git) | [astronex_world/](../config/models/astronex_world/) |
| `DreamX-World` | [AMAP-ML/DreamX-World](https://github.com/AMAP-ML/DreamX-World.git) | [dreamx_world/](../config/models/dreamx_world/) |
| `Evoke` | [AlayaLab/Evoke](https://github.com/AlayaLab/Evoke.git) | [evoke/](../config/models/evoke/) |
| `FlashWorld` | [imlixinyang/FlashWorld](https://github.com/imlixinyang/FlashWorld.git) | [flashworld/](../config/models/flashworld/) |
| `GEN3C` | [nv-tlabs/Gen3C](https://github.com/nv-tlabs/Gen3C.git) | [gen3c/](../config/models/gen3c/) |
| `HY-WorldPlay` | [Tencent-Hunyuan/HY-WorldPlay](https://github.com/Tencent-Hunyuan/HY-WorldPlay.git) | [hy_worldplay/](../config/models/hy_worldplay/) |
| `Helios` | [PKU-YuanGroup/Helios](https://github.com/PKU-YuanGroup/Helios.git) | [helios/](../config/models/helios/) |
| `Infinite-World` | [MeiGen-AI/Infinite-World](https://github.com/MeiGen-AI/Infinite-World.git) | [infinite_world/](../config/models/infinite_world/) |
| `JoyAI-Echo` | [jd-opensource/JoyAI-Echo](https://github.com/jd-opensource/JoyAI-Echo.git) | [echo_wm/](../config/models/echo_wm/) |
| `LTX-2.5` | [Lightricks/LTX-2](https://github.com/Lightricks/LTX-2.git) | [ltx25/](../config/models/ltx25/) |
| `LongCat-Video` | [meituan-longcat/LongCat-Video](https://github.com/meituan-longcat/LongCat-Video.git) | [longcat_video/](../config/models/longcat_video/) |
| `LucidDreamer` | [luciddreamer-cvlab/LucidDreamer](https://github.com/luciddreamer-cvlab/LucidDreamer.git) | [luciddreamer/](../config/models/luciddreamer/) |
| `Lyra-2` | [nv-tlabs/lyra](https://github.com/nv-tlabs/lyra.git) | [lyra2/](../config/models/lyra2/) |
| `Matrix-Game` | [SkyworkAI/Matrix-Game](https://github.com/SkyworkAI/Matrix-Game.git) | [matrix_game/](../config/models/matrix_game/) |
| `Matrix-Game-3.5` | [Riemann-Dynamics/Matrix-Game-3.5](https://github.com/Riemann-Dynamics/Matrix-Game-3.5.git) | [matrix_game/](../config/models/matrix_game/) |
| `RealCam-I2V` | [ZGCTroy/RealCam-I2V](https://github.com/ZGCTroy/RealCam-I2V.git) | [realcam_i2v/](../config/models/realcam_i2v/) |
| `Sana` | [NVlabs/Sana](https://github.com/NVlabs/Sana.git) | [sana_wm/](../config/models/sana_wm/) |
| `SolarWM` | [Junchao-cs/SolarWM](https://github.com/Junchao-cs/SolarWM.git) | [solarwm/](../config/models/solarwm/) |
| `SolarWM-H3` | [Junchao-cs/SolarWM](https://github.com/Junchao-cs/SolarWM.git) | [solarwm/](../config/models/solarwm/) |
| `Wan2.2` | [Wan-Video/Wan2.2](https://github.com/Wan-Video/Wan2.2.git) | [wan22/](../config/models/wan22/) |
| `Warp-as-History` | [yyfz/Warp-as-History](https://github.com/yyfz/Warp-as-History.git) | [warp_as_history/](../config/models/warp_as_history/) |
| `WorldCrafter` | [TencentARC/WorldCrafter](https://github.com/TencentARC/WorldCrafter.git) | [worldcrafter/](../config/models/worldcrafter/) |
| `YUME` | [stdstu12/YUME](https://github.com/stdstu12/YUME.git) | [yume/](../config/models/yume/) |
| `cosmos-framework` | [NVIDIA/cosmos-framework](https://github.com/NVIDIA/cosmos-framework.git) | [cosmos3/](../config/models/cosmos3/) |
| `lingbot-video` | [Robbyant/lingbot-video](https://github.com/Robbyant/lingbot-video.git) | [lingbot_video/](../config/models/lingbot_video/) |
| `lingbot-world` | [Robbyant/lingbot-world](https://github.com/Robbyant/lingbot-world.git) | [lingbot_world/](../config/models/lingbot_world/) |
| `lingbot-world-v2` | [Robbyant/lingbot-world-v2](https://github.com/Robbyant/lingbot-world-v2.git) | [lingbot_world/](../config/models/lingbot_world/) |
| `ltx2.3` | [Lightricks/LTX-2](https://github.com/Lightricks/LTX-2.git) | [ltx23/](../config/models/ltx23/) |
| `sglang` | [sgl-project/sglang](https://github.com/sgl-project/sglang.git) | [minimax_h3/](../config/models/minimax_h3/) |
| `stable-virtual-camera` | [Stability-AI/stable-virtual-camera](https://github.com/Stability-AI/stable-virtual-camera.git) | [stable_virtual_camera/](../config/models/stable_virtual_camera/) |
| `zing-world-model` | [seedleap/zing-world-model](https://github.com/seedleap/zing-world-model.git) | [zing_world/](../config/models/zing_world/) |

## Metric and shared runtime sources

These pinned sources support benchmark evaluation (selected via `--metrics` or
`--suite <image_static|image_dynamic|memory_loop>`) or are shared across adapters.

| Source | Suite(s) | Metric(s) | Build / Runtime Notes |
| --- | --- | --- | --- |
| `Depth-Anything-3` ([upstream](https://github.com/ByteDance-Seed/Depth-Anything-3.git)) | `image_static` | `geometric_consistency`, `photometric_consistency` | Pure Python (`thirdparty/Depth-Anything-3/src`); weights at `ckpt/DA3-GIANT` |
| `DROID-SLAM` ([upstream](https://github.com/princeton-vl/DROID-SLAM.git)) | `image_static` | `reprojection_error` | **Compile CUDA ext**: `cd thirdparty/DROID-SLAM && python setup.py install` (needs `torch-scatter`; `DROID-SLAM.patch` adds Ampere/Hopper targets). Weights: `ckpt/official_metrics/droid.pth` |
| `mega-sam` ([upstream](https://github.com/mega-sam/mega-sam.git)) | `image_static` | `camera_error` (only supported backend) | **Compile CUDA ext** in a dedicated env: `cd thirdparty/mega-sam/base && python setup.py install` (set `MEGASAM_PYTHON`). Uses `checkpoints/megasam_final.pth`, `Depth-Anything/checkpoints/depth_anything_vitl14.pth`, and HF `lpiccinelli/unidepth-v2-vitl14` rev `1d0d3c52f60b5164629d279bb9a7546458e6dcc4` |
| `met3r` ([upstream](https://github.com/mohammadasim98/met3r.git)) | `image_static` | `met3r_consistency` | Nested `mast3r`/`dust3r` submodules initialized automatically. Also requires **compiling FeatUp CUDA ops** under `ckpt/mhamilton723--FeatUp` (see below), HF `naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt`, `ckpt/torch/hub/checkpoints/dino16_jbu_stack_cocostuff.ckpt`, and `facebookresearch/dino:main` (`dino_deitsmall16`) |
| `SEA-RAFT` ([upstream](https://github.com/princeton-vl/SEA-RAFT.git)) | `image_static`, `image_dynamic` | `optical_flow_aepe`, `motion_magnitude`, `motion_accuracy` | Pure Python; weights: `ckpt/official_metrics/Tartan-C-T-TSKH-spring540x960-M.pth` |
| `HPSv3` ([upstream](https://github.com/MizzenAI/HPSv3.git)) | `image_static`, `image_dynamic` | `hpsv3_norm` | Pure Python loaded directly from `thirdparty/HPSv3` (requires `accelerate`, `peft`, `qwen-vl-utils`, `trl` from `requirements/eval-gpu.txt`); weights: `ckpt/HPSv3/{HPSv3.safetensors,HPSv3_7B_local.yaml}` + `ckpt/Qwen2-VL-7B-Instruct` |
| `JEDi` ([upstream](https://github.com/oooolga/JEDi)) | `image_static`, `image_dynamic` | `jedi` | Needs JAX/V-JEPA overlay (`requirements/metrics-cu121.txt`) + `worldatlas build-reference-corpus`; weights: `ckpt/JEDi/{vith16,ssv2-probe}.pth.tar` |
| `FVMD-frechet-video-motion-distance` ([upstream](https://github.com/DSL-Lab/FVMD-frechet-video-motion-distance)) | `image_dynamic` | `fvmd` | Needs `requirements/metrics-cu121.txt` + `reference_corpus` (`data/video/dynamic`); weights: `ckpt/torch/hub/checkpoints/pips2_weights.pth` |
| `tapnet` ([upstream](https://github.com/google-deepmind/tapnet)) | `image_dynamic` | `trajan` | Needs JAX overlay (`requirements/metrics-cu121.txt`); does not use `reference_corpus`. Weights: `ckpt/TRAJAN/{bootstapir_checkpoint_v2.npy,track_autoencoder_ckpt.npz}` |
| `sam2` ([upstream](https://github.com/haoyi-duan/sam2.git)) | `image_dynamic` | `motion_accuracy` | **Install / compile**: `pip install --no-build-isolation -e thirdparty/sam2`; weights: `ckpt/official_metrics/sam2.1_hiera_base_plus.pt` |
| `GroundingDINO` ([upstream](https://github.com/IDEA-Research/GroundingDINO.git)) | `image_dynamic` | `motion_accuracy` | **Compile CUDA op**: `pip install --no-build-isolation -e thirdparty/GroundingDINO`; weights: `ckpt/official_metrics/groundingdino_swint_ogc.pth`, `ckpt/official_metrics/bert-base-uncased` |
| `Grounded-Segment-Anything` ([upstream](https://github.com/IDEA-Research/Grounded-Segment-Anything.git)) | `image_dynamic` | `motion_accuracy` | Provides SAM helper modules; weights: `ckpt/official_metrics/sam_vit_h_4b8939.pth` |
| `VFIMamba` ([upstream](https://github.com/MCG-NJU/VFIMamba.git)) | `image_dynamic` | `motion_smoothness` | Requires `mamba-ssm` + `causal-conv1d` matching PyTorch/CUDA; weights: `ckpt/official_metrics/{VFIMamba.pkl,alexnet-owt-7be5be79.pth}` |
| `Pulse-of-Motion` ([upstream](https://github.com/taco-group/Pulse-of-Motion.git)) | `image_dynamic` | `physical_fps_*` | Pure Python; weights: `ckpt/Pulse-of-Motion/vc_common_10_60fps.ckpt` |
| `vipe` ([upstream](https://github.com/nv-tlabs/vipe.git)) | `memory_loop` | `memory_*`, `keystroke_*` sidecars | **Compile / install**: `pip install --no-build-isolation -e thirdparty/vipe` (`vipe_ext`), `OpenEXR`, `geocalib`; weights: `ckpt/vipe/{droid.pth,geocalib-pinhole.tar}` |
| `UniDepth` ([upstream](https://github.com/lpiccinelli-eth/UniDepth.git)) | `memory_loop` | ViPE depth sidecar | Offline checkout loaded by ViPE; weights: HF `lpiccinelli/unidepth-v2-vitl14` **Feb 2025 rev `52b349b514bd8b47642f67ac78cb7b5dc5c51dd9`** |
| `Video-Depth-Anything` ([upstream](https://github.com/DepthAnything/Video-Depth-Anything.git)) | `memory_loop` | ViPE depth sidecar | Weights: `ckpt/Video-Depth-Anything-Small/video_depth_anything_vits.pth` |
| `Prior-Depth-Anything` ([upstream](https://github.com/SpatialVision/Prior-Depth-Anything.git)) | `memory_loop` | ViPE depth sidecar | Weights: `ckpt/Prior-Depth-Anything/{depth_anything_v2_vitb.pth,prior_depth_anything_vitb.pth}` |
| `AMT` ([upstream](https://github.com/MCG-NKU/AMT.git)) | `memory_loop` | `long_sequence_motion_smoothness` | Pure Python; weights: `ckpt/amt_model/amt-s.pth` |
| `RAFT` ([upstream](https://github.com/princeton-vl/RAFT.git)) | `memory_loop` | `long_sequence_dynamic_degree` | Pure Python; weights: `ckpt/raft_model/models/raft-things.pth` |
| `TransNetV2` ([upstream](https://github.com/soCzech/TransNetV2.git)) | `memory_loop` | `segment_continuity` | Requires `git-lfs` (`git -C thirdparty/TransNetV2 lfs pull`) for TF weights; optional PyTorch conversion in a `tensorflow==2.1` env -> `ckpt/TransNetV2/transnetv2-pytorch-weights.pth` |
| `flash-attention` ([upstream](https://github.com/Dao-AILab/flash-attention.git)) | Shared (optional) | Model adapters & optional acceleration | Tagged `[shared]` in `--list`; install prebuilt wheel or build from source as needed |

### Additional offline weights & cached builds

- **`met3r_consistency` FeatUp CUDA extension** (`image_static`): `download_metric_checkpoints.sh` checks out [mhamilton723/FeatUp](https://github.com/mhamilton723/FeatUp) (`6b5a6c0e91f75e69194807128dcbc39c3084a30d`) into `ckpt/mhamilton723--FeatUp`. Build its native ops once in your GPU eval environment:
  ```bash
  pip install --no-build-isolation -e ckpt/mhamilton723--FeatUp
  ```
- **Quality / style / CLIP / DINOv2 weights**: `download_metric_checkpoints.sh` stages offline weights for `prompt_alignment` (`openai/clip-vit-base-patch16`), `background_consistency` (`ckpt/openai--clip-vit-base-patch32`), `style_consistency` & `memory_rendering_recovery` (`ckpt/torch/hub/checkpoints/vgg19-dcbb9e9d.pth`), `image_quality` & `long_sequence_imaging_quality` (`ckpt/musiq/musiq_spaq_ckpt-358bb6af.pth`), `perceptual_quality` & `long_sequence_aesthetic_quality` (`ckpt/torch/hub/clip/{RN50.pt,ViT-L-14.pt}` and `ckpt/torch/hub/pyiqa/{CLIP-IQA+_learned_prompts-603f3273.pth,sac+logos+ava1-l14-linearMSE.pth}`), and `memory_revisit_fidelity` (`facebook/dinov2-base`).

### Memory-track ViPE offline layout

Memory-track ViPE sidecars run official NVIDIA ViPE from `thirdparty/vipe`.
UniDepth / Video-Depth-Anything / Prior-Depth-Anything load only from these
WorldAtlas checkouts for offline evaluation:

```bash
python scripts/checkout_dependencies.py --suite memory_loop
```

Weights stay under `ckpt/`:
- HF `lpiccinelli/unidepth-v2-vitl14` **Feb 2025 revision `52b349b514bd8b47642f67ac78cb7b5dc5c51dd9`** (note: MegaSAM `camera_error` separately uses the June 2024 revision `1d0d3c52f60b5164629d279bb9a7546458e6dcc4`)
- `ckpt/Video-Depth-Anything-Small/video_depth_anything_vits.pth`
- `ckpt/Prior-Depth-Anything/{depth_anything_v2_vitb.pth,prior_depth_anything_vitb.pth}`
- `ckpt/vipe/{droid.pth,geocalib-pinhole.tar}`

## Per-model checkout

```bash
# Example: only LingBot-World
python scripts/checkout_dependencies.py lingbot-world

# Example: Matrix-Game 1/2/3 from one upstream repo
python scripts/checkout_dependencies.py Matrix-Game
```

Each model still needs its **own Python environment** and weights under `ckpt/`. Follow the upstream README in each `thirdparty/<Name>/` checkout. See [Getting Started](https://worldatlas.worldatlas-site.workers.dev/doc/getting-started/) for setup and validation scope.
