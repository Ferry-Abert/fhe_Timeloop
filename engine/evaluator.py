from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Tuple

from hardware.architecture import ComputeUnitType, HardwareArchitecture, HardwareLevel
from hardware.topology import TopologyGraph
from mapspace.constraints import ConstraintViolation, validate_mapping_point
from mapspace.dimensions import MappingPoint, PrimitiveOp
from workload.fhe_operator import OperatorWorkload


@dataclass(frozen=True)
class ComputeOpMetadata:
    energy_per_op_pj: float
    cycles_per_op: float
    area_per_unit_um2: float = 0.0


@dataclass(frozen=True)
class InterconnectMetadata:
    energy_per_hop_pj_per_byte: float
    cycles_per_hop: float
    link_bandwidth_bytes_per_cycle: float


@dataclass(frozen=True)
class EvaluatorConfig:
    compute: Mapping[ComputeUnitType, ComputeOpMetadata] = field(
        default_factory=lambda: default_compute_metadata()
    )
    interconnect: InterconnectMetadata = field(
        default_factory=lambda: InterconnectMetadata(
            energy_per_hop_pj_per_byte=0.02,
            cycles_per_hop=1.0,
            link_bandwidth_bytes_per_cycle=256.0,
        )
    )
    assume_perfect_pipeline_overlap: bool = True
    raise_on_invalid_mapping: bool = False


@dataclass(frozen=True)
class EvaluationResult:
    valid_mapping: bool
    violations: Tuple[Dict[str, Any], ...]
    total_energy_pj: float
    total_cycles: int
    bottleneck: str
    energy_breakdown_pj: Mapping[str, float]
    cycles_breakdown: Mapping[str, float]
    memory_access: Mapping[str, Mapping[str, Mapping[str, float]]]
    network: Mapping[str, float]
    compute: Mapping[str, Mapping[str, float]]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid_mapping": self.valid_mapping,
            "violations": list(self.violations),
            "total_energy_pj": self.total_energy_pj,
            "total_cycles": self.total_cycles,
            "bottleneck": self.bottleneck,
            "energy_breakdown_pj": dict(self.energy_breakdown_pj),
            "cycles_breakdown": dict(self.cycles_breakdown),
            "memory_access": {
                level: {tensor: dict(stats) for tensor, stats in tensors.items()}
                for level, tensors in self.memory_access.items()
            },
            "network": dict(self.network),
            "compute": {op: dict(stats) for op, stats in self.compute.items()},
            "metadata": dict(self.metadata),
        }


class AnalyticalEvaluator:
    def __init__(self, config: EvaluatorConfig | None = None) -> None:
        self.config = config or EvaluatorConfig()

    def evaluate(
        self,
        workload: OperatorWorkload,
        mapping: MappingPoint,
        arch: HardwareArchitecture,
        topology: TopologyGraph,
    ) -> EvaluationResult:
        constraint_report = validate_mapping_point(mapping, workload, arch, topology)
        violations = tuple(_violation_to_dict(v) for v in constraint_report.violations)
        if not constraint_report.is_valid:
            if self.config.raise_on_invalid_mapping:
                messages = [f"[{v.rule}] {v.message}" for v in constraint_report.violations]
                raise ValueError("Invalid mapping:\n" + "\n".join(messages))
            return EvaluationResult(
                valid_mapping=False,
                violations=violations,
                total_energy_pj=0.0,
                total_cycles=0,
                bottleneck="invalid_mapping",
                energy_breakdown_pj={},
                cycles_breakdown={},
                memory_access={},
                network={},
                compute={},
                metadata={"constraint_metrics": constraint_report.metrics},
            )

        access_multiplicity = _access_multiplicity(workload)
        storage_levels = [level for level in arch.sorted_levels if level.is_storage]

        memory_access: Dict[str, Dict[str, Dict[str, float]]] = {
            level.name: {} for level in storage_levels
        }

        level_energy_pj: Dict[str, float] = {level.name: 0.0 for level in storage_levels}
        level_bytes: Dict[str, float] = {level.name: 0.0 for level in storage_levels}
        level_cycles: Dict[str, float] = {level.name: 0.0 for level in storage_levels}

        for level in storage_levels:
            for tensor_name, tensor in workload.tensors.items():
                kept = mapping.bypass.is_kept(tensor_name, level.name)
                if not kept:
                    memory_access[level.name][tensor_name] = {
                        "footprint_elements": 0.0,
                        "raw_read": 0.0,
                        "raw_write": 0.0,
                        "effective_read": 0.0,
                        "effective_write": 0.0,
                        "effective_bytes": 0.0,
                    }
                    continue

                footprint = float(
                    mapping.tensor_tile_elements(
                        tensor_name=tensor_name,
                        level_name=level.name,
                        workload=workload,
                        arch=arch,
                    )
                )
                outer_temporal_iters = float(
                    _outer_temporal_iterations(
                        mapping=mapping,
                        tensor_name=tensor_name,
                        workload=workload,
                        arch=arch,
                        level_name=level.name,
                    )
                )
                global_spatial_multiplier = float(
                    _global_spatial_multiplier(
                        mapping=mapping,
                        tensor_name=tensor_name,
                        workload=workload,
                        arch=arch,
                    )
                )

                read_mult = float(access_multiplicity[tensor_name]["read"])
                write_mult = float(access_multiplicity[tensor_name]["write"])

                raw_read = footprint * outer_temporal_iters * global_spatial_multiplier * read_mult
                raw_write = (
                    footprint * outer_temporal_iters * global_spatial_multiplier * write_mult
                )
                effective_read = raw_read
                effective_write = raw_write
                effective_bytes = (effective_read + effective_write) * tensor.bytes_per_element

                memory_access[level.name][tensor_name] = {
                    "footprint_elements": footprint,
                    "raw_read": raw_read,
                    "raw_write": raw_write,
                    "effective_read": effective_read,
                    "effective_write": effective_write,
                    "effective_bytes": effective_bytes,
                }

                e_read = _level_energy_read_pj(level)
                e_write = _level_energy_write_pj(level)
                level_energy_pj[level.name] += effective_read * e_read + effective_write * e_write
                level_bytes[level.name] += effective_bytes

            bw = level.bandwidth_bytes_per_cycle
            if bw <= 0:
                level_cycles[level.name] = math.inf if level_bytes[level.name] > 0 else 0.0
            else:
                level_cycles[level.name] = math.ceil(level_bytes[level.name] / bw)

        network_stats = self._evaluate_network(
            workload=workload,
            mapping=mapping,
            arch=arch,
            topology=topology,
            memory_access=memory_access,
        )
        network_energy_pj = network_stats["energy_pj"]
        network_cycles = network_stats["cycles"]

        compute_stats = self._evaluate_compute(
            workload=workload,
            mapping=mapping,
            arch=arch,
        )
        compute_energy_pj = compute_stats["total_energy_pj"]
        compute_cycles = compute_stats["total_cycles"]

        storage_energy_pj = sum(level_energy_pj.values())
        total_energy_pj = storage_energy_pj + network_energy_pj + compute_energy_pj

        memory_bound_cycles = max(level_cycles.values()) if level_cycles else 0.0
        total_cycles = int(max(compute_cycles, memory_bound_cycles, network_cycles))

        cycles_breakdown: Dict[str, float] = {
            "compute": float(compute_cycles),
            "network": float(network_cycles),
        }
        for level_name, cycles in level_cycles.items():
            cycles_breakdown[f"memory@{level_name}"] = float(cycles)

        bottleneck = _argmax_item(cycles_breakdown)

        energy_breakdown_pj: Dict[str, float] = {
            "storage_total": storage_energy_pj,
            "network_total": network_energy_pj,
            "compute_total": compute_energy_pj,
        }
        for level_name, e in level_energy_pj.items():
            energy_breakdown_pj[f"storage@{level_name}"] = e

        metadata = {
            "constraint_metrics": constraint_report.metrics,
            "assumptions": [
                "A_read/A_write derived from footprint x outer temporal iterations x access multiplicity.",
                "Bypass bit b[t,l]=0 directly zeros effective accesses at level l.",
                "Total cycles uses roofline-style max(compute, memory, network).",
            ],
        }

        return EvaluationResult(
            valid_mapping=True,
            violations=violations,
            total_energy_pj=total_energy_pj,
            total_cycles=total_cycles,
            bottleneck=bottleneck,
            energy_breakdown_pj=energy_breakdown_pj,
            cycles_breakdown=cycles_breakdown,
            memory_access=memory_access,
            network=network_stats,
            compute=compute_stats["per_op"],
            metadata=metadata,
        )

    def _evaluate_network(
        self,
        workload: OperatorWorkload,
        mapping: MappingPoint,
        arch: HardwareArchitecture,
        topology: TopologyGraph,
        memory_access: Mapping[str, Mapping[str, Mapping[str, float]]],
    ) -> Dict[str, float]:
        storage_levels = sorted(arch.storage_levels, key=lambda x: x.level_id)
        total_transfer_bytes = 0.0
        weighted_hops_by_bytes = 0.0
        transfer_count = 0.0

        for tensor_name, tensor in workload.tensors.items():
            kept = [
                level.name
                for level in storage_levels
                if mapping.bypass.is_kept(tensor_name, level.name)
            ]
            kept_sorted = sorted(kept, key=lambda name: arch.get_level(name).level_id)

            for idx in range(len(kept_sorted) - 1):
                inner = kept_sorted[idx]
                outer = kept_sorted[idx + 1]
                path = topology.find_path(outer, inner, directed=False)
                if path is None:
                    continue
                hops = max(0, len(path) - 1)

                inner_access = memory_access[inner][tensor_name]
                transfer_elements = (
                    inner_access["effective_read"] + inner_access["effective_write"]
                )
                transfer_bytes = transfer_elements * tensor.bytes_per_element

                total_transfer_bytes += transfer_bytes
                weighted_hops_by_bytes += transfer_bytes * hops
                transfer_count += transfer_elements

        avg_hops = 0.0
        if total_transfer_bytes > 0:
            avg_hops = weighted_hops_by_bytes / total_transfer_bytes

        noc_bw = self.config.interconnect.link_bandwidth_bytes_per_cycle
        bandwidth_cycles = (
            math.ceil(total_transfer_bytes / noc_bw) if noc_bw > 0 else math.inf
        )
        hop_cycles = math.ceil(avg_hops * self.config.interconnect.cycles_per_hop)
        total_cycles = bandwidth_cycles + hop_cycles

        energy_pj = weighted_hops_by_bytes * self.config.interconnect.energy_per_hop_pj_per_byte

        return {
            "transfer_bytes": float(total_transfer_bytes),
            "weighted_hop_bytes": float(weighted_hops_by_bytes),
            "avg_hops": float(avg_hops),
            "cycles": float(total_cycles),
            "energy_pj": float(energy_pj),
            "transfer_elements": float(transfer_count),
        }

    def _evaluate_compute(
        self,
        workload: OperatorWorkload,
        mapping: MappingPoint,
        arch: HardwareArchitecture,
    ) -> Dict[str, Any]:
        op_counts = _operation_counts(workload)
        per_op: Dict[str, Dict[str, float]] = {}

        noc_parallel = _safe_spatial_product(mapping, arch, level_name="noc")
        if noc_parallel <= 0:
            noc_parallel = 1
        active_clusters = max(1, min(arch.cluster_count, noc_parallel))

        op_cycles: Dict[str, float] = {}
        total_energy_pj = 0.0

        for op, count in op_counts.items():
            if count <= 0:
                continue

            bound_unit = mapping.compute_binding.get(op)
            unit_spec = arch.compute_unit_index.get(bound_unit)
            if unit_spec is None:
                continue

            op_meta = self.config.compute.get(bound_unit)
            if op_meta is None:
                op_meta = ComputeOpMetadata(energy_per_op_pj=1.0, cycles_per_op=1.0)

            units_per_cluster = max(1, unit_spec.count)
            throughput_per_unit = unit_spec.throughput_ops_per_cycle
            active_units = active_clusters * units_per_cluster
            effective_throughput = max(1e-9, active_units * throughput_per_unit)

            cycles = math.ceil((count * op_meta.cycles_per_op) / effective_throughput)
            energy_pj = count * op_meta.energy_per_op_pj
            total_energy_pj += energy_pj
            op_cycles[op.value] = float(cycles)

            per_op[op.value] = {
                "count": float(count),
                "unit_type": bound_unit.value,
                "active_clusters": float(active_clusters),
                "active_units": float(active_units),
                "energy_pj": float(energy_pj),
                "cycles": float(cycles),
            }

        if not op_cycles:
            total_cycles = 0.0
        elif self.config.assume_perfect_pipeline_overlap:
            total_cycles = max(op_cycles.values())
        else:
            total_cycles = sum(op_cycles.values())

        # Optional area accounting for bound unit types.
        used_unit_types = {
            mapping.compute_binding.get(op)
            for op, count in op_counts.items()
            if count > 0 and op in mapping.compute_binding.binding
        }
        area_um2 = 0.0
        for unit_type in used_unit_types:
            meta = self.config.compute.get(unit_type)
            unit_spec = arch.compute_unit_index.get(unit_type)
            if meta is None or unit_spec is None:
                continue
            area_um2 += meta.area_per_unit_um2 * unit_spec.count * arch.cluster_count

        return {
            "total_energy_pj": float(total_energy_pj),
            "total_cycles": float(total_cycles),
            "total_area_um2": float(area_um2),
            "per_op": per_op,
        }


def default_compute_metadata() -> Dict[ComputeUnitType, ComputeOpMetadata]:
    return {
        ComputeUnitType.MOD_ADD: ComputeOpMetadata(
            energy_per_op_pj=0.8,
            cycles_per_op=1.0,
            area_per_unit_um2=1200.0,
        ),
        ComputeUnitType.MOD_MUL: ComputeOpMetadata(
            energy_per_op_pj=3.5,
            cycles_per_op=1.0,
            area_per_unit_um2=3200.0,
        ),
        ComputeUnitType.NTT: ComputeOpMetadata(
            energy_per_op_pj=12.0,
            cycles_per_op=4.0,
            area_per_unit_um2=7800.0,
        ),
        ComputeUnitType.AUT: ComputeOpMetadata(
            energy_per_op_pj=6.0,
            cycles_per_op=2.0,
            area_per_unit_um2=4200.0,
        ),
    }


def _operation_counts(workload: OperatorWorkload) -> Dict[PrimitiveOp, int]:
    stats = workload.compute_stats
    return {
        PrimitiveOp.MOD_MUL: int(stats.get("mul_ops", 0)),
        PrimitiveOp.MOD_ADD: int(stats.get("add_ops", 0)),
        PrimitiveOp.NTT: int(stats.get("ntt_calls", 0)),
        PrimitiveOp.INTT: int(stats.get("intt_calls", 0)),
        PrimitiveOp.AUT: int(stats.get("aut_calls", 0)),
    }


def _access_multiplicity(workload: OperatorWorkload) -> Dict[str, Dict[str, int]]:
    multiplicity: Dict[str, Dict[str, int]] = {
        tensor_name: {"read": 0, "write": 0}
        for tensor_name in workload.tensors
    }
    for access in workload.accesses:
        if access.access_type.value in ("read", "read_write"):
            multiplicity[access.tensor]["read"] += 1
        if access.access_type.value in ("write", "read_write"):
            multiplicity[access.tensor]["write"] += 1
    return multiplicity


def _outer_temporal_iterations(
    mapping: MappingPoint,
    tensor_name: str,
    workload: OperatorWorkload,
    arch: HardwareArchitecture,
    level_name: str,
) -> int:
    tensor = workload.tensors[tensor_name]
    if tensor.axes is None:
        raise ValueError(f"Tensor '{tensor_name}' does not have axis annotations")
    level_names = [level.name for level in arch.sorted_levels]
    idx = level_names.index(level_name)
    outer_levels = level_names[idx + 1 :]

    total = 1
    for axis in tensor.axes:
        for outer_level in outer_levels:
            if mapping.spatial.get(axis, outer_level).value == "temporal":
                total *= mapping.factorization.get(axis, outer_level)
    return total


def _global_spatial_multiplier(
    mapping: MappingPoint,
    tensor_name: str,
    workload: OperatorWorkload,
    arch: HardwareArchitecture,
) -> int:
    tensor = workload.tensors[tensor_name]
    if tensor.axes is None:
        raise ValueError(f"Tensor '{tensor_name}' does not have axis annotations")
    level_names = [level.name for level in arch.sorted_levels]

    total = 1
    for axis in tensor.axes:
        axis_spatial = 1
        for level_name in level_names:
            if mapping.spatial.get(axis, level_name).value != "temporal":
                axis_spatial *= mapping.factorization.get(axis, level_name)
        total *= axis_spatial
    return total


def _safe_spatial_product(mapping: MappingPoint, arch: HardwareArchitecture, level_name: str) -> int:
    try:
        # Recover loop dims from factorization keys, preserving deterministic order.
        loop_dims = sorted({dim for dim, _ in mapping.factorization.factors.keys()})
        return int(
            mapping.spatial.spatial_product_at_level(
                level_name=level_name,
                loop_dims=loop_dims,
                factorization=mapping.factorization,
            )
        )
    except Exception:
        if level_name == "noc":
            return arch.cluster_count
        return 1


def _level_energy_read_pj(level: HardwareLevel) -> float:
    if hasattr(level, "energy_per_read_pj"):
        return float(getattr(level, "energy_per_read_pj"))
    return float(level.energy_per_access_pj)


def _level_energy_write_pj(level: HardwareLevel) -> float:
    if hasattr(level, "energy_per_write_pj"):
        return float(getattr(level, "energy_per_write_pj"))
    return float(level.energy_per_access_pj)


def _argmax_item(values: Mapping[str, float]) -> str:
    if not values:
        return "none"
    return max(values.items(), key=lambda kv: kv[1])[0]


def _violation_to_dict(violation: ConstraintViolation) -> Dict[str, Any]:
    return {
        "rule": violation.rule,
        "message": violation.message,
        "details": dict(violation.details),
    }
