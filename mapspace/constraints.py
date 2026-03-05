from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

from hardware.architecture import HardwareArchitecture
from hardware.topology import TopologyGraph
from mapspace.dimensions import MappingPoint, PrimitiveOp, required_ops_from_workload
from workload.fhe_operator import OperatorWorkload, TensorRole


@dataclass(frozen=True)
class ConstraintViolation:
    rule: str
    message: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConstraintReport:
    is_valid: bool
    violations: Tuple[ConstraintViolation, ...]
    metrics: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        if self.is_valid:
            return "valid"
        return f"invalid ({len(self.violations)} violations)"


def validate_mapping_point(
    mapping: MappingPoint,
    workload: OperatorWorkload,
    arch: HardwareArchitecture,
    topology: TopologyGraph,
) -> ConstraintReport:
    violations: list[ConstraintViolation] = []
    metrics: Dict[str, Any] = {}

    # 0) Structural validation for F/P/S/B/C.
    for err in mapping.validate_structure(workload, arch):
        violations.append(
            ConstraintViolation(
                rule="structure",
                message=err,
            )
        )

    # 1) Topology sanity.
    for err in topology.validate_against_architecture(arch):
        violations.append(
            ConstraintViolation(
                rule="topology",
                message=err,
            )
        )

    if violations:
        return ConstraintReport(
            is_valid=False,
            violations=tuple(violations),
            metrics=metrics,
        )

    # Reusable names.
    level_names = [level.name for level in arch.sorted_levels]
    storage_levels = [level for level in arch.storage_levels]
    storage_level_names = [level.name for level in storage_levels]
    loop_dims = [dim.name for dim in workload.loop_dims]

    # 2) Spatial constraint: product of spatial factors per level must not exceed
    # available physical instances at that level.
    for level_name in level_names:
        spatial_product = mapping.spatial.spatial_product_at_level(
            level_name=level_name,
            loop_dims=loop_dims,
            factorization=mapping.factorization,
        )
        limit = arch.available_spatial_instances(level_name)
        metrics[f"spatial_product@{level_name}"] = spatial_product
        if spatial_product > limit:
            violations.append(
                ConstraintViolation(
                    rule="spatial_capacity",
                    message=(
                        f"Spatial factor product at level '{level_name}' exceeds "
                        f"hardware limit: {spatial_product} > {limit}"
                    ),
                    details={
                        "level": level_name,
                        "spatial_product": spatial_product,
                        "limit": limit,
                    },
                )
            )

    # 3) Bypass + physical dataflow constraints.
    outermost_storage = arch.outermost_storage_level().name
    innermost_storage = arch.innermost_storage_level().name

    for tensor_name, tensor in workload.tensors.items():
        kept_levels = [
            level_name
            for level_name in storage_level_names
            if mapping.bypass.is_kept(tensor_name, level_name)
        ]

        if not kept_levels:
            violations.append(
                ConstraintViolation(
                    rule="bypass",
                    message=f"Tensor '{tensor_name}' is bypassed at all storage levels",
                    details={"tensor": tensor_name},
                )
            )
            continue

        if tensor.role in (TensorRole.INPUT, TensorRole.PARAMETER):
            if outermost_storage not in kept_levels:
                violations.append(
                    ConstraintViolation(
                        rule="source_level",
                        message=(
                            f"Tensor '{tensor_name}' ({tensor.role.value}) must be kept "
                            f"at outermost storage '{outermost_storage}' to provide "
                            "a physical source."
                        ),
                        details={"tensor": tensor_name, "required_level": outermost_storage},
                    )
                )

        # Every tensor should be consumable by compute at the innermost level.
        if innermost_storage not in kept_levels:
            violations.append(
                ConstraintViolation(
                    rule="compute_feed",
                    message=(
                        f"Tensor '{tensor_name}' is not kept at innermost storage "
                        f"'{innermost_storage}', compute cannot consume/produce it."
                    ),
                    details={"tensor": tensor_name, "required_level": innermost_storage},
                )
            )

        kept_sorted = sorted(
            kept_levels, key=lambda name: arch.get_level(name).level_id
        )  # inner -> outer
        for i in range(len(kept_sorted) - 1):
            inner = kept_sorted[i]
            outer = kept_sorted[i + 1]
            path = topology.find_path(outer, inner, directed=False)
            if path is None:
                violations.append(
                    ConstraintViolation(
                        rule="topology_path",
                        message=(
                            f"No physical path between kept levels '{outer}' and "
                            f"'{inner}' for tensor '{tensor_name}'."
                        ),
                        details={"tensor": tensor_name, "outer": outer, "inner": inner},
                    )
                )
                continue
            path_errors = topology.validate_storage_path(path, arch)
            for err in path_errors:
                violations.append(
                    ConstraintViolation(
                        rule="topology_path",
                        message=f"Tensor '{tensor_name}' path invalid: {err}",
                        details={
                            "tensor": tensor_name,
                            "path": path,
                        },
                    )
                )

    # Interconnect levels are not storable.
    interconnect_level_names = [
        level.name for level in arch.sorted_levels if not level.is_storage
    ]
    for tensor_name in workload.tensors:
        for level_name in interconnect_level_names:
            if mapping.bypass.is_kept(tensor_name, level_name):
                violations.append(
                    ConstraintViolation(
                        rule="bypass_interconnect",
                        message=(
                            f"Tensor '{tensor_name}' cannot be kept at interconnect "
                            f"level '{level_name}'."
                        ),
                        details={"tensor": tensor_name, "level": level_name},
                    )
                )

    # 4) Storage capacity per instance.
    level_footprints: Dict[str, int] = {level.name: 0 for level in storage_levels}
    for tensor_name, tensor in workload.tensors.items():
        for level in storage_levels:
            if not mapping.bypass.is_kept(tensor_name, level.name):
                continue
            elements = mapping.tensor_tile_elements(
                tensor_name=tensor_name,
                level_name=level.name,
                workload=workload,
                arch=arch,
            )
            required_bytes = elements * tensor.bytes_per_element
            level_footprints[level.name] += required_bytes
            if required_bytes > level.capacity_bytes:
                violations.append(
                    ConstraintViolation(
                        rule="capacity_single_tensor",
                        message=(
                            f"Tensor '{tensor_name}' exceeds level '{level.name}' "
                            f"capacity: {required_bytes} > {level.capacity_bytes}"
                        ),
                        details={
                            "tensor": tensor_name,
                            "level": level.name,
                            "required_bytes": required_bytes,
                            "capacity_bytes": level.capacity_bytes,
                        },
                    )
                )

    for level in storage_levels:
        total_required = level_footprints[level.name]
        metrics[f"footprint_bytes@{level.name}"] = total_required
        if total_required > level.capacity_bytes:
            violations.append(
                ConstraintViolation(
                    rule="capacity_total_level",
                    message=(
                        f"Total kept footprint at level '{level.name}' exceeds capacity: "
                        f"{total_required} > {level.capacity_bytes}"
                    ),
                    details={
                        "level": level.name,
                        "required_bytes": total_required,
                        "capacity_bytes": level.capacity_bytes,
                    },
                )
            )

    # 5) Heterogeneous compute binding constraints.
    required_ops = required_ops_from_workload(workload)
    for op in required_ops:
        try:
            unit_type = mapping.compute_binding.get(op)
        except KeyError:
            violations.append(
                ConstraintViolation(
                    rule="compute_binding_missing",
                    message=f"Missing compute binding for op '{op.value}'",
                    details={"op": op.value},
                )
            )
            continue

        if not arch.has_compute_unit(unit_type):
            violations.append(
                ConstraintViolation(
                    rule="compute_binding_unit_absent",
                    message=(
                        f"Binding for op '{op.value}' points to unavailable unit "
                        f"'{unit_type.value}'"
                    ),
                    details={"op": op.value, "unit_type": unit_type.value},
                )
            )

    # Optional per-cluster compute-lane sanity at RF level.
    rf_spatial = mapping.spatial.spatial_product_at_level(
        level_name=innermost_storage,
        loop_dims=loop_dims,
        factorization=mapping.factorization,
    )
    for op in required_ops:
        if op == PrimitiveOp.AUT:
            continue
        try:
            unit_type = mapping.compute_binding.get(op)
        except KeyError:
            continue
        available = arch.compute_units_count(unit_type)
        metrics[f"compute_parallelism_need@{op.value}"] = rf_spatial
        metrics[f"compute_parallelism_avail@{op.value}"] = available
        if rf_spatial > available:
            violations.append(
                ConstraintViolation(
                    rule="compute_parallelism",
                    message=(
                        f"RF-level spatial parallelism ({rf_spatial}) exceeds "
                        f"available '{unit_type.value}' units ({available}) for op '{op.value}'"
                    ),
                    details={
                        "op": op.value,
                        "unit_type": unit_type.value,
                        "required_parallelism": rf_spatial,
                        "available_units": available,
                    },
                )
            )

    is_valid = len(violations) == 0
    return ConstraintReport(
        is_valid=is_valid,
        violations=tuple(violations),
        metrics=metrics,
    )


def assert_mapping_point_valid(
    mapping: MappingPoint,
    workload: OperatorWorkload,
    arch: HardwareArchitecture,
    topology: TopologyGraph,
) -> None:
    report = validate_mapping_point(mapping, workload, arch, topology)
    if report.is_valid:
        return
    messages = [f"- [{v.rule}] {v.message}" for v in report.violations]
    raise ValueError("Invalid mapping point:\n" + "\n".join(messages))
