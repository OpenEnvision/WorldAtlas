"""Weight-free regression check for the public image evaluation preset."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from worldatlas.benchmark.sample_identity import (
    SOURCE_FILENAME_POLICY,
    file_sha256,
    image_sample_id,
)
from worldatlas.benchmark.schemas import BenchmarkSample
from worldatlas.cli import main

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def check_config() -> None:
    organizer = yaml.safe_load((CONFIG_DIR / "benchmark.yaml").read_text(encoding="utf-8"))
    public = yaml.safe_load((CONFIG_DIR / "benchmark_public.yaml").read_text(encoding="utf-8"))
    assert public["paths"] == {
        "image_root": "data/public/image",
        "video_root": "data/public/video",
        "inventory_dir": "artifacts/public-eval/inventory",
        "manifest_dir": "artifacts/public-eval/manifest",
        "predictions_dir": "artifacts/public-eval/predictions",
        "reports_dir": "artifacts/public-eval/reports",
        "cache_dir": ".cache/worldatlas/public-eval",
    }
    assert organizer["benchmark"]["reference_corpus"]["enabled"] is True
    expected = organizer["benchmark"]
    expected["snapshot_name"] = "worldatlas_public"
    expected["reference_corpus"].update(
        enabled=False,
        root="data/public/video",
        index_path="artifacts/public-eval/inventory/reference_corpus_index.json",
        cache_dir=".cache/worldatlas/public-eval/distribution_reference",
    )
    assert public["benchmark"] == expected, "Keep public and organizer scoring settings aligned"


def sample_for(suite: str, root: Path, predictions: Path) -> BenchmarkSample:
    source = root / suite / "001.png"
    source.parent.mkdir()
    source.write_bytes(b"synthetic source")
    category = "fixture"
    sample_id = image_sample_id(suite, "real", category, str(source))
    prediction = predictions / f"{sample_id}.mp4"
    prediction.write_bytes(b"synthetic prediction")
    return BenchmarkSample(
        sample_id=sample_id,
        suite=suite,
        split="test",
        asset_level=suite,
        modality="image",
        is_formal=True,
        eligible_for_official=True,
        category_path=category,
        path=str(source),
        relative_path=str(source.relative_to(root)),
        reference_path=str(source),
        prediction_stem=sample_id,
        conditioning_strategy="reference_image",
        prompt_current="",
        prompt_target="",
        style="real",
        environment="fixture",
        scene=category if suite == "image_static" else None,
        motion_category=category if suite == "image_dynamic" else None,
        source_name="fixture",
        source_type="synthetic",
        source_group_id=sample_id,
        license_bucket="fixture",
        sample_id_policy=SOURCE_FILENAME_POLICY,
        source_sha256=file_sha256(source),
        prediction_binding={
            "path": prediction.name,
            "sample_id": sample_id,
            "source_sha256": file_sha256(source),
            "prediction_sha256": file_sha256(prediction),
            "evidence": "synthetic smoke fixture",
        },
    )


def check_report() -> None:
    with TemporaryDirectory() as temp:
        root = Path(temp)
        config = root / "config" / "benchmark_public.yaml"
        config.parent.mkdir()
        shutil.copyfile(CONFIG_DIR / config.name, config)
        predictions = root / "predictions"
        predictions.mkdir()
        suites = {"image_static": ["jedi"], "image_dynamic": ["fvmd", "jedi"]}
        samples = [sample_for(suite, root, predictions) for suite in suites]
        manifest = root / "manifest.jsonl"
        manifest.write_text(
            "\n".join(json.dumps(sample.to_dict()) for sample in samples), encoding="utf-8"
        )
        # Exercise the CLI, content bindings, suite-metric dispatch, and report
        # writer without decoding the fixture bytes or loading metric weights.
        with patch("worldatlas.benchmark.runner.build_metrics", return_value=[]):
            code = main(
                [
                    "evaluate",
                    "--config",
                    str(config),
                    "--manifest",
                    str(manifest),
                    "--predictions-root",
                    str(predictions),
                    "--suites",
                    ",".join(suites),
                    "--model-name",
                    "smoke",
                ]
            )
        assert code == 0
        assert not (root / "data").exists()
        report_dir = root / "artifacts" / "public-eval" / "reports" / "smoke"
        report = json.loads((report_dir / "run_manifest.json").read_text(encoding="utf-8"))
        assert report["items"] == 2
        assert report["reference_corpus"] is None
        assert report["reported_not_applicable"] == suites
        assert report["reported_failures"] == {}
        per_metric = json.loads(
            (report_dir / "per_metric_summary.json").read_text(encoding="utf-8")
        )
        skipped = json.loads(
            (report_dir / "not_applicable_summary.json").read_text(encoding="utf-8")
        )
        for sample in samples:
            for name in suites[sample.suite]:
                assert name not in per_metric.get(sample.suite, {})
                assert skipped[sample.suite][name]["sample_ids"] == [sample.sample_id]


if __name__ == "__main__":
    check_config()
    check_report()
