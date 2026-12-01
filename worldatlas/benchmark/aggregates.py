"""Aggregate per-sample metric scores into suite and dimension summaries."""

from __future__ import annotations

import math
from collections import defaultdict
from functools import lru_cache
from typing import Any

from worldatlas.benchmark import hpsv3_leaderboard_scores
from worldatlas.benchmark.metrics.catalog import METRIC_DIMENSIONS
from worldatlas.benchmark.schemas import SampleScore
from worldatlas.common.checkpoints import project_root

_HPSV3_METRIC = hpsv3_leaderboard_scores.METRIC


@lru_cache(maxsize=1)
def _hpsv3_policy() -> dict[str, Any]:
    for root in (project_root(), hpsv3_leaderboard_scores.ROOT):
        candidate = root / hpsv3_leaderboard_scores.POLICY_FILE
        if candidate.is_file():
            return hpsv3_leaderboard_scores.read(candidate)
    return {
        "official_percentiles": [5.21, 8.66],
        "display_lower": -0.20,
        "display_upper": 0.55,
        "storage_decimals": 4,
    }


def _hpsv3_eligible_raw(output: Any) -> float | None:
    raw = getattr(output, "raw", None)
    if not hpsv3_leaderboard_scores.finite(raw) or not 0.0 <= float(raw) <= 1.0:
        return None
    percentiles = (getattr(output, "details", None) or {}).get("hpsv3_normalization_percentiles")
    expected = _hpsv3_policy().get("official_percentiles")
    if percentiles is not None and expected is not None and list(percentiles) != list(expected):
        return None
    return float(raw)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def _summarize_metric_bucket(
    metric_name: str,
    normalized_values: list[float],
    raw_values: list[float | None] | None = None,
) -> float | None:
    if (
        metric_name == _HPSV3_METRIC
        and raw_values is not None
        and len(raw_values) == len(normalized_values)
        and raw_values
        and all(value is not None for value in raw_values)
    ):
        mean_raw = math.fsum(raw_values) / len(raw_values)
        return hpsv3_leaderboard_scores.score_mean(mean_raw, _hpsv3_policy())
    return _mean(normalized_values)


def _flatten_metric_summary(
    per_metric_summary: dict[str, dict[str, float | None]],
) -> dict[str, float | None]:
    row: dict[str, float | None] = {}
    for suite_name in sorted(per_metric_summary):
        for metric_name in sorted(per_metric_summary[suite_name]):
            row[f"{suite_name}__{metric_name}"] = per_metric_summary[suite_name][metric_name]
    return row


def _flatten_dimension_summary(
    per_dimension_summary: dict[str, dict[str, float | None]],
) -> dict[str, float | None]:
    row: dict[str, float | None] = {}
    for suite_name in sorted(per_dimension_summary):
        for dimension_name in sorted(per_dimension_summary[suite_name]):
            row[f"{suite_name}__{dimension_name}"] = per_dimension_summary[suite_name][
                dimension_name
            ]
    return row


def _summarize_metric_values(
    metric_values: dict[str, dict[str, list[float]]],
    raw_values: dict[str, dict[str, list[float | None]]] | None = None,
) -> dict[str, dict[str, float | None]]:
    return {
        suite: {
            metric_name: _summarize_metric_bucket(
                metric_name,
                values,
                (raw_values or {}).get(suite, {}).get(metric_name),
            )
            for metric_name, values in metric_map.items()
        }
        for suite, metric_map in metric_values.items()
        if metric_map
    }


def _summarize_dimensions(
    per_metric_summary: dict[str, dict[str, float | None]],
) -> dict[str, dict[str, float | None]]:
    per_dimension_summary: dict[str, dict[str, float | None]] = {}
    for suite, metric_map in per_metric_summary.items():
        grouped: dict[str, list[float]] = defaultdict(list)
        for metric_name, value in metric_map.items():
            if value is None:
                continue
            dimension = METRIC_DIMENSIONS.get(metric_name)
            if dimension is not None:
                grouped[dimension].append(float(value))

        summary = {dimension: _mean(values) for dimension, values in grouped.items() if values}
        if summary:
            per_dimension_summary[suite] = {key: summary[key] for key in sorted(summary)}
    return per_dimension_summary


def aggregate_results(sample_scores: list[SampleScore]) -> dict[str, Any]:
    from worldatlas.benchmark.runtime_health import metric_output_failed

    revisions: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for sample in sample_scores:
        for metric_name, output in sample.metrics.items():
            revision = output.details.get("implementation_revision")
            # An unversioned infrastructure exception has no score to mix. An
            # old not-applicable result does affect coverage and must be checked.
            if (
                revision is None
                and output.normalized is None
                and output.eligibility_status != "not_applicable"
            ):
                continue
            revisions[sample.suite][metric_name].add(str(revision or "legacy_unversioned"))
    for suite, metrics in revisions.items():
        for metric_name, versions in metrics.items():
            if len(versions) > 1:
                raise ValueError(
                    f"mixed metric implementation revisions for {suite}/{metric_name}: "
                    f"{sorted(versions)}; rescore into a fresh report directory"
                )
    official_metric_values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    official_metric_raws: dict[str, dict[str, list[float | None]]] = defaultdict(
        lambda: defaultdict(list)
    )
    diagnostic_metric_values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    diagnostic_metric_raws: dict[str, dict[str, list[float | None]]] = defaultdict(
        lambda: defaultdict(list)
    )
    failure_values: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: defaultdict(
            lambda: {
                "failed_samples": 0,
                "errors": defaultdict(int),
                "eligibility_statuses": set(),
                "sample_ids": [],
            }
        )
    )
    not_applicable_values: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: defaultdict(
            lambda: {
                "samples": 0,
                "reasons": defaultdict(int),
                "sample_ids": [],
            }
        )
    )
    domain_values = {
        "style": defaultdict(lambda: defaultdict(lambda: defaultdict(list))),
        "environment": defaultdict(lambda: defaultdict(lambda: defaultdict(list))),
        "scene": defaultdict(lambda: defaultdict(lambda: defaultdict(list))),
        "motion_category": defaultdict(lambda: defaultdict(lambda: defaultdict(list))),
    }
    domain_raws = {
        "style": defaultdict(lambda: defaultdict(lambda: defaultdict(list))),
        "environment": defaultdict(lambda: defaultdict(lambda: defaultdict(list))),
        "scene": defaultdict(lambda: defaultdict(lambda: defaultdict(list))),
        "motion_category": defaultdict(lambda: defaultdict(lambda: defaultdict(list))),
    }

    for sample in sample_scores:
        for metric_name, output in sample.metrics.items():
            invalid = metric_output_failed(output.to_dict())
            if output.eligibility_status == "not_applicable" and not invalid:
                entry = not_applicable_values[sample.suite][metric_name]
                entry["samples"] += 1
                reason = output.error or "not applicable"
                entry["reasons"][reason] += 1
                if len(entry["sample_ids"]) < 5:
                    entry["sample_ids"].append(sample.sample_id)
                continue
            if invalid:
                failure_entry = failure_values[sample.suite][metric_name]
                failure_entry["failed_samples"] += 1
                failure_entry["eligibility_statuses"].add(output.eligibility_status)
                error_key = output.error or "score unavailable"
                failure_entry["errors"][error_key] += 1
                if len(failure_entry["sample_ids"]) < 5:
                    failure_entry["sample_ids"].append(sample.sample_id)
                continue
            hpsv3_raw = _hpsv3_eligible_raw(output) if metric_name == _HPSV3_METRIC else None
            if output.eligibility_status == "official":
                official_metric_values[sample.suite][metric_name].append(output.normalized)
                if metric_name == _HPSV3_METRIC:
                    official_metric_raws[sample.suite][metric_name].append(hpsv3_raw)
                for domain_key, domain_label in (
                    ("style", sample.style),
                    ("environment", sample.environment),
                    ("scene", sample.scene),
                    ("motion_category", sample.motion_category),
                ):
                    if domain_label:
                        domain_values[domain_key][domain_label][sample.suite][metric_name].append(
                            output.normalized
                        )
                        if metric_name == _HPSV3_METRIC:
                            domain_raws[domain_key][domain_label][sample.suite][metric_name].append(
                                hpsv3_raw
                            )
            else:
                diagnostic_metric_values[sample.suite][metric_name].append(output.normalized)
                if metric_name == _HPSV3_METRIC:
                    diagnostic_metric_raws[sample.suite][metric_name].append(hpsv3_raw)

    per_metric_summary = _summarize_metric_values(official_metric_values, official_metric_raws)
    diagnostic_metric_summary = _summarize_metric_values(
        diagnostic_metric_values, diagnostic_metric_raws
    )
    per_dimension_summary = _summarize_dimensions(per_metric_summary)
    domain_breakdown = {
        dimension: {
            label: {
                suite: {
                    metric_name: _summarize_metric_bucket(
                        metric_name,
                        values,
                        domain_raws[dimension][label][suite].get(metric_name),
                    )
                    for metric_name, values in metric_map.items()
                }
                for suite, metric_map in suite_map.items()
                if metric_map
            }
            for label, suite_map in buckets.items()
            if suite_map
        }
        for dimension, buckets in domain_values.items()
    }
    failure_summary = {
        suite: {
            metric_name: {
                "failed_samples": int(entry["failed_samples"]),
                "eligibility_statuses": sorted(
                    str(status) for status in entry["eligibility_statuses"]
                ),
                "sample_ids": list(entry["sample_ids"]),
                "errors": [
                    {"message": message, "count": count}
                    for message, count in sorted(
                        entry["errors"].items(),
                        key=lambda item: (-item[1], item[0]),
                    )
                ],
            }
            for metric_name, entry in metric_map.items()
        }
        for suite, metric_map in failure_values.items()
        if metric_map
    }
    not_applicable_summary = {
        suite: {
            metric_name: {
                "samples": int(entry["samples"]),
                "sample_ids": list(entry["sample_ids"]),
                "reasons": [
                    {"message": message, "count": count}
                    for message, count in sorted(
                        entry["reasons"].items(),
                        key=lambda item: (-item[1], item[0]),
                    )
                ],
            }
            for metric_name, entry in metric_map.items()
        }
        for suite, metric_map in not_applicable_values.items()
        if metric_map
    }

    return {
        "per_metric_summary": per_metric_summary,
        "metric_implementation_revisions": {
            suite: {
                metric: next(iter(versions))
                for metric, versions in metrics.items()
                if versions != {"legacy_unversioned"}
            }
            for suite, metrics in revisions.items()
            if any(versions != {"legacy_unversioned"} for versions in metrics.values())
        },
        "per_dimension_summary": per_dimension_summary,
        "diagnostic_metric_summary": diagnostic_metric_summary,
        "failure_summary": failure_summary,
        "not_applicable_summary": not_applicable_summary,
        "domain_breakdown": domain_breakdown,
        "leaderboard_row": _flatten_metric_summary(per_metric_summary),
        "leaderboard_dimension_row": _flatten_dimension_summary(per_dimension_summary),
    }


def refresh_aggregate_indexes(aggregate_payload: dict[str, Any]) -> dict[str, Any]:
    per_metric_summary = aggregate_payload.get("per_metric_summary", {})
    per_dimension_summary = _summarize_dimensions(per_metric_summary)
    aggregate_payload["per_dimension_summary"] = per_dimension_summary
    aggregate_payload["leaderboard_row"] = _flatten_metric_summary(per_metric_summary)
    aggregate_payload["leaderboard_dimension_row"] = _flatten_dimension_summary(
        per_dimension_summary
    )
    return aggregate_payload
