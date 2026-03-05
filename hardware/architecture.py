from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Mapping, Tuple


class LevelType(str, Enum):
    STORAGE = "storage"
    INTERCONNECT = "interconnect"


class LevelScope(str, Enum):
    GLOBAL = "global"
    PER_CLUSTER = "per_cluster"


class ComputeUnitType(str, Enum):
    MOD_ADD = "mod_add"
    MOD_MUL = "mod_mul"
    NTT = "ntt"
    AUT = "aut"


@dataclass(frozen=True)
class HardwareLevel:
    name: str
    level_id: int
    level_type: LevelType
    scope: LevelScope
    capacity_bytes: int = 0
    bandwidth_bytes_per_cycle: float = 0.0
    energy_per_access_pj: float = 0.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("HardwareLevel.name must be non-empty")
        if self.level_id < 0:
            raise ValueError("HardwareLevel.level_id must be >= 0")
        if self.level_type == LevelType.STORAGE and self.capacity_bytes <= 0:
            raise ValueError(
                f"Storage level '{self.name}' capacity_bytes must be > 0"
            )
        if self.bandwidth_bytes_per_cycle < 0:
            raise ValueError("bandwidth_bytes_per_cycle must be >= 0")
        if self.energy_per_access_pj < 0:
            raise ValueError("energy_per_access_pj must be >= 0")

    @property
    def is_storage(self) -> bool:
        return self.level_type == LevelType.STORAGE


@dataclass(frozen=True)
class ComputeUnitSpec:
    unit_type: ComputeUnitType
    count: int
    register_bytes_per_unit: int
    throughput_ops_per_cycle: float = 1.0

    def __post_init__(self) -> None:
        if self.count <= 0:
            raise ValueError("ComputeUnitSpec.count must be > 0")
        if self.register_bytes_per_unit <= 0:
            raise ValueError("ComputeUnitSpec.register_bytes_per_unit must be > 0")
        if self.throughput_ops_per_cycle <= 0:
            raise ValueError("ComputeUnitSpec.throughput_ops_per_cycle must be > 0")

    @property
    def total_register_bytes(self) -> int:
        return self.count * self.register_bytes_per_unit


@dataclass(frozen=True)
class ClusterMesh:
    x: int
    y: int

    def __post_init__(self) -> None:
        if self.x <= 0 or self.y <= 0:
            raise ValueError("ClusterMesh dimensions must be > 0")

    @property
    def size(self) -> int:
        return self.x * self.y


@dataclass(frozen=True)
class HardwareArchitecture:
    name: str
    levels: Tuple[HardwareLevel, ...]
    mesh: ClusterMesh
    compute_units_per_cluster: Tuple[ComputeUnitSpec, ...]
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("HardwareArchitecture.name must be non-empty")
        if not self.levels:
            raise ValueError("HardwareArchitecture.levels must be non-empty")
        if not self.compute_units_per_cluster:
            raise ValueError(
                "HardwareArchitecture.compute_units_per_cluster must be non-empty"
            )

        level_ids = [level.level_id for level in self.levels]
        if len(level_ids) != len(set(level_ids)):
            raise ValueError("Duplicate level_id detected")

        level_names = [level.name for level in self.levels]
        if len(level_names) != len(set(level_names)):
            raise ValueError("Duplicate level name detected")

        sorted_ids = sorted(level_ids)
        if sorted_ids != list(range(len(sorted_ids))):
            raise ValueError(
                "Hardware levels must use contiguous level_id from 0..N-1"
            )

        unit_types = [u.unit_type for u in self.compute_units_per_cluster]
        if len(unit_types) != len(set(unit_types)):
            raise ValueError("Duplicate compute unit type in compute_units_per_cluster")

        if "hbm" not in self.level_index:
            raise ValueError("Architecture must include 'hbm' level")
        if "rf" not in self.level_index:
            raise ValueError("Architecture must include 'rf' level")
        if "scratchpad" not in self.level_index:
            raise ValueError("Architecture must include 'scratchpad' level")
        if "noc" not in self.level_index:
            raise ValueError("Architecture must include 'noc' level")

    @property
    def sorted_levels(self) -> Tuple[HardwareLevel, ...]:
        return tuple(sorted(self.levels, key=lambda x: x.level_id))

    @property
    def storage_levels(self) -> Tuple[HardwareLevel, ...]:
        return tuple(level for level in self.sorted_levels if level.is_storage)

    @property
    def level_index(self) -> Dict[str, HardwareLevel]:
        return {level.name: level for level in self.levels}

    @property
    def compute_unit_index(self) -> Dict[ComputeUnitType, ComputeUnitSpec]:
        return {spec.unit_type: spec for spec in self.compute_units_per_cluster}

    @property
    def cluster_count(self) -> int:
        return self.mesh.size

    def get_level(self, level_name: str) -> HardwareLevel:
        if level_name not in self.level_index:
            raise KeyError(f"Unknown level '{level_name}'")
        return self.level_index[level_name]

    def outermost_storage_level(self) -> HardwareLevel:
        return max(self.storage_levels, key=lambda x: x.level_id)

    def innermost_storage_level(self) -> HardwareLevel:
        return min(self.storage_levels, key=lambda x: x.level_id)

    def instance_capacity_bytes(self, level_name: str) -> int:
        level = self.get_level(level_name)
        if not level.is_storage:
            return 0
        return level.capacity_bytes

    def total_capacity_bytes(self, level_name: str) -> int:
        level = self.get_level(level_name)
        if not level.is_storage:
            return 0
        if level.scope == LevelScope.GLOBAL:
            return level.capacity_bytes
        return level.capacity_bytes * self.cluster_count

    def available_spatial_instances(self, level_name: str) -> int:
        level = self.get_level(level_name)
        if level.scope == LevelScope.PER_CLUSTER or level.name == "noc":
            return self.cluster_count
        return 1

    def has_compute_unit(self, unit_type: ComputeUnitType) -> bool:
        spec = self.compute_unit_index.get(unit_type)
        return spec is not None and spec.count > 0

    def compute_units_count(self, unit_type: ComputeUnitType) -> int:
        spec = self.compute_unit_index.get(unit_type)
        return 0 if spec is None else spec.count

    def registers_per_unit_bytes(self, unit_type: ComputeUnitType) -> int:
        spec = self.compute_unit_index.get(unit_type)
        if spec is None:
            return 0
        return spec.register_bytes_per_unit

    @property
    def rf_capacity_from_units_per_cluster(self) -> int:
        return sum(spec.total_register_bytes for spec in self.compute_units_per_cluster)


def default_f1_architecture() -> HardwareArchitecture:
    # Level order uses increasing distance from compute:
    # RF (0) -> Scratchpad (1) -> NoC (2) -> HBM (3)
    levels = (
        HardwareLevel(
            name="rf",
            level_id=0,
            level_type=LevelType.STORAGE,
            scope=LevelScope.PER_CLUSTER,
            capacity_bytes=40 * 1024,
            bandwidth_bytes_per_cycle=1024,
            energy_per_access_pj=0.2,
        ),
        HardwareLevel(
            name="scratchpad",
            level_id=1,
            level_type=LevelType.STORAGE,
            scope=LevelScope.PER_CLUSTER,
            capacity_bytes=2 * 1024 * 1024,
            bandwidth_bytes_per_cycle=512,
            energy_per_access_pj=1.2,
        ),
        HardwareLevel(
            name="noc",
            level_id=2,
            level_type=LevelType.INTERCONNECT,
            scope=LevelScope.GLOBAL,
            bandwidth_bytes_per_cycle=256,
            energy_per_access_pj=2.0,
        ),
        HardwareLevel(
            name="hbm",
            level_id=3,
            level_type=LevelType.STORAGE,
            scope=LevelScope.GLOBAL,
            capacity_bytes=16 * 1024 * 1024 * 1024,
            bandwidth_bytes_per_cycle=128,
            energy_per_access_pj=20.0,
        ),
    )

    compute_units = (
        ComputeUnitSpec(
            unit_type=ComputeUnitType.MOD_ADD,
            count=2,
            register_bytes_per_unit=4 * 1024,
            throughput_ops_per_cycle=1.0,
        ),
        ComputeUnitSpec(
            unit_type=ComputeUnitType.MOD_MUL,
            count=2,
            register_bytes_per_unit=8 * 1024,
            throughput_ops_per_cycle=1.0,
        ),
        ComputeUnitSpec(
            unit_type=ComputeUnitType.NTT,
            count=1,
            register_bytes_per_unit=8 * 1024,
            throughput_ops_per_cycle=1.0,
        ),
        ComputeUnitSpec(
            unit_type=ComputeUnitType.AUT,
            count=1,
            register_bytes_per_unit=4 * 1024,
            throughput_ops_per_cycle=1.0,
        ),
    )

    arch = HardwareArchitecture(
        name="f1",
        levels=levels,
        mesh=ClusterMesh(x=4, y=4),
        compute_units_per_cluster=compute_units,
        metadata={
            "description": "Default CKKS-focused F1-like heterogeneous architecture",
        },
    )

    # Keep RF capacity numerically consistent with per-CU register model by default.
    rf_level = arch.get_level("rf")
    if rf_level.capacity_bytes < arch.rf_capacity_from_units_per_cluster:
        raise ValueError(
            "RF level capacity is smaller than sum of per-compute-unit registers"
        )
    return arch
