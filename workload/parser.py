from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, MutableMapping

from workload.fhe_operator import (
    KeySwitchConfig,
    WorkloadProgram,
    build_keyswitch_operator,
    build_workload_program,
)


def parse_workload_spec(spec: Mapping[str, Any]) -> WorkloadProgram:
    scheme = _parse_scheme(spec)
    operators_spec = _parse_operator_specs(spec)
    operators = [parse_operator_spec(op_spec, scheme=scheme) for op_spec in operators_spec]
    metadata = {"source": "spec_dict"}
    return build_workload_program(scheme=scheme, operators=operators, metadata=metadata)


def parse_workload_file(path: str | Path) -> WorkloadProgram:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Workload file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".json":
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Parsing YAML requires PyYAML. Install with: pip install pyyaml"
            ) from exc
        with file_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    else:
        raise ValueError(
            f"Unsupported workload file extension: {suffix}. "
            "Use .json, .yaml, or .yml."
        )

    if not isinstance(data, Mapping):
        raise TypeError("Workload file root must be a mapping/dict")

    program = parse_workload_spec(data)
    program_metadata: MutableMapping[str, Any] = dict(program.metadata)
    program_metadata["source"] = str(file_path)
    return WorkloadProgram(
        scheme=program.scheme,
        operators=program.operators,
        metadata=program_metadata,
    )


def parse_operator_spec(
    operator_spec: Mapping[str, Any], scheme: str = "ckks"
):
    op_name = _required_str(operator_spec, "operator").lower()
    if op_name != "keyswitch":
        raise ValueError(
            f"Unsupported operator '{op_name}'. Only 'keyswitch' is supported in MVP."
        )

    params = operator_spec.get("params", {})
    if not isinstance(params, Mapping):
        raise TypeError("operator.params must be a mapping/dict")

    config = KeySwitchConfig(
        L=_required_int(params, "L"),
        N=_required_int(params, "N"),
        word_bytes=int(params.get("word_bytes", 4)),
        scheme=scheme,
    )
    return build_keyswitch_operator(config)


def _parse_scheme(spec: Mapping[str, Any]) -> str:
    scheme = str(spec.get("scheme", "ckks")).lower()
    if scheme != "ckks":
        raise ValueError("Only CKKS scheme is supported in MVP")
    return scheme


def _parse_operator_specs(spec: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    if "operators" in spec:
        operators = spec["operators"]
        if not isinstance(operators, list) or not operators:
            raise TypeError("operators must be a non-empty list")
        if any(not isinstance(op, Mapping) for op in operators):
            raise TypeError("Each item in operators must be a mapping/dict")
        return list(operators)

    if "operator" in spec:
        return [spec]

    raise ValueError("Missing operator spec. Provide 'operator' or 'operators'.")


def _required_int(data: Mapping[str, Any], key: str) -> int:
    if key not in data:
        raise ValueError(f"Missing required field: {key}")
    value = data[key]
    if not isinstance(value, int):
        raise TypeError(f"Field '{key}' must be int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"Field '{key}' must be > 0")
    return value


def _required_str(data: Mapping[str, Any], key: str) -> str:
    if key not in data:
        raise ValueError(f"Missing required field: {key}")
    value = data[key]
    if not isinstance(value, str) or not value:
        raise TypeError(f"Field '{key}' must be a non-empty string")
    return value
