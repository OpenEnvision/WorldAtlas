"""Abstract base for remote API-backed world model adapters.

API adapters build a provider-specific request, submit it asynchronously,
poll until completion, and download the generated artifact into the predictions tree.
"""

from __future__ import annotations

import hashlib
from abc import abstractmethod
from pathlib import Path
from typing import Any

from worldatlas.benchmark.schemas import BenchmarkSample
from worldatlas.models.adapters.base import ModelAdapter, PreparedGenerationRequest
from worldatlas.models.adapters.common import run_sequential_generate_batch
from worldatlas.models.providers.base import ApiGenerationResult, ApiProvider

_DATA_URI_REDACT_MIN_CHARS = 256


def _redact_inline_data_uris(value: Any) -> Any:
    """Replace large base64 data URIs with a short digest placeholder before logging records."""
    if isinstance(value, str):
        if value.startswith("data:") and ";base64," in value:
            header, payload = value.split(";base64,", 1)
            if len(payload) >= _DATA_URI_REDACT_MIN_CHARS:
                digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
                return f"{header};base64,<redacted:{len(payload)}chars,sha256={digest}>"
        return value
    if isinstance(value, dict):
        return {key: _redact_inline_data_uris(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_inline_data_uris(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_inline_data_uris(item) for item in value]
    return value


class ApiModelAdapter(ModelAdapter):
    """Submit generation jobs to an external HTTP or SDK API instead of a local repo."""

    def __init__(self, config) -> None:
        super().__init__(config)
        if config.backend_type not in {"sdk_api", "http_api"}:
            raise ValueError(
                f"{type(self).__name__} requires an API backend, got {config.backend_type}"
            )

    @abstractmethod
    def build_provider(self) -> ApiProvider:
        raise NotImplementedError

    @abstractmethod
    def build_request(
        self,
        *,
        sample: BenchmarkSample,
        conditioning_image: Path,
        output_path: Path,
        prompt: str,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def supports_batch_generation(self) -> bool:
        return True

    def generate_batch(
        self,
        requests: list[PreparedGenerationRequest],
    ) -> dict[str, dict[str, Any]]:
        return run_sequential_generate_batch(self, requests)

    def generate(
        self,
        sample: BenchmarkSample,
        conditioning_image: Path,
        output_path: Path,
        prompt: str,
    ) -> dict[str, Any]:
        provider = self.build_provider()
        request = self.build_request(
            sample=sample,
            conditioning_image=conditioning_image,
            output_path=output_path,
            prompt=prompt,
        )
        handle = provider.submit(request)
        result = provider.wait(handle)
        artifact = provider.download(result, output_path)
        if not artifact.request:
            artifact.request = dict(request)
        return self._to_record(handle=handle, artifact=artifact)

    def _to_record(
        self,
        *,
        handle,
        artifact: ApiGenerationResult,
    ) -> dict[str, Any]:
        return {
            "prediction_path": str(artifact.artifact_path),
            "provider": artifact.provider,
            "job_id": handle.job_id,
            "submit_response": handle.raw,
            "request": _redact_inline_data_uris(artifact.request),
            "response": artifact.response,
            "metadata": artifact.metadata,
        }
