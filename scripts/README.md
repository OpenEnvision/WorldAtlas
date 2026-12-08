# Scripts

Small helpers around the `worldatlas` CLI. Most workflows use the CLI directly; see [`README.md`](../README.md).

| Script | Purpose |
|--------|---------|
| [`check_installation.py`](check_installation.py) | Validate CLI and configuration imports; optionally check a model runtime layout |
| [`check_public_evaluation.py`](check_public_evaluation.py) | Smoke-test public report generation without reference videos or metric weights |
| [`checkout_dependencies.py`](checkout_dependencies.py) | Fetch pinned source revisions and apply recorded runtime patches (`--metrics`, `--suite`, `--all`, `--check`) |
| [`download_metric_checkpoints.sh`](download_metric_checkpoints.sh) | Download offline benchmark metric weights into `ckpt/` (`--suite`, `--hf-cache`, `--all`, `--force`, `--dry-run`) |
| [`run_eval_shards.py`](run_eval_shards.py) | Multi-GPU sharded `worldatlas evaluate` |
| [`run_megasam_video.py`](run_megasam_video.py) | Three-stage MegaSAM camera tracking wrapper invoked by `camera_error` |

```bash
python scripts/check_installation.py

# Inspect pinned sources and check out only metric repos (or a single suite)
python scripts/checkout_dependencies.py --list
python scripts/checkout_dependencies.py --metrics
python scripts/checkout_dependencies.py --suite image_static

# Download metric checkpoints for one suite, preview with --dry-run, or fetch all suites
bash scripts/download_metric_checkpoints.sh --suite image_static --dry-run
bash scripts/download_metric_checkpoints.sh --suite image_static
bash scripts/download_metric_checkpoints.sh --all

python scripts/run_eval_shards.py \
  --config config/benchmark_public.yaml \
  --manifest artifacts/public-eval/predictions/my-model/evaluation_manifest.jsonl \
  --predictions-root artifacts/public-eval/predictions/my-model \
  --output-dir artifacts/public-eval/reports/my-model-sharded \
  --suites image_static
```

Generation sharding is built into the CLI:

```bash
worldatlas generate --num-shards 8 --shard-index 0 ...
```
