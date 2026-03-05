from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Mapping, Sequence, Tuple

from hardware.architecture import ComputeUnitType, HardwareArchitecture
from workload.fhe_operator import OperatorWorkload


class SpatialTag(str, Enum):
    TEMPORAL = "temporal"
    SPATIAL_X = "spatial_x"
    SPATIAL_Y = "spatial_y"


class PrimitiveOp(str, Enum):
    MOD_ADD = "mod_add"
    MOD_MUL = "mod_mul"
    NTT = "ntt"
    INTT = "intt"
    AUT = "aut"


@dataclass(frozen=True)
class FactorizationDimension:
    # factors[(loop_dim, level_name)] = positive integer factor.
    factors: Mapping[Tuple[str, str], int]

    def get(self, loop_dim: str, level_name: str) -> int:
        value = self.factors.get((loop_dim, level_name))
        if value is None:
            raise KeyError(f"Missing factor for ({loop_dim}, {level_name})")
        return value

    def validate(self, loop_sizes: Mapping[str, int], level_names: Sequence[str]) -> list[str]:
        errors: list[str] = []
        for loop_dim, size in loop_sizes.items():
            product = 1
            for level_name in level_names:
                value = self.factors.get((loop_dim, level_name))
                if value is None:
                    errors.append(f"Missing factor f[{loop_dim},{level_name}]")
                    continue
                if not isinstance(value, int) or value <= 0:
                    errors.append(f"Factor f[{loop_dim},{level_name}] must be int > 0")
                    continue
                product *= value
            if product != size:
                errors.append(
                    f"Factorization integrity violation for dim '{loop_dim}': "
                    f"product={product}, expected={size}"
                )
        return errors

    def temporal_extent_at_level(
        self,
        loop_dim: str,
        target_level: str,
        ordered_levels: Sequence[str],
        spatial: "SpatialDimension",
    ) -> int:
        if target_level not in ordered_levels:
            raise KeyError(f"Unknown target level '{target_level}'")
        target_idx = ordered_levels.index(target_level)
        extent = 1
        for level_name in ordered_levels[: target_idx + 1]:
            factor = self.get(loop_dim, level_name)
            tag = spatial.get(loop_dim, level_name)
            if tag == SpatialTag.TEMPORAL:
                extent *= factor
        return extent

    @staticmethod
    def seed(loop_sizes: Mapping[str, int], ordered_levels: Sequence[str]) -> "FactorizationDimension":
        if not ordered_levels:
            raise ValueError("ordered_levels must be non-empty")
        outermost = ordered_levels[-1]
        factors: Dict[Tuple[str, str], int] = {}
        for loop_dim, size in loop_sizes.items():
            for level_name in ordered_levels:
                factors[(loop_dim, level_name)] = 1
            factors[(loop_dim, outermost)] = size
        return FactorizationDimension(factors=factors)


@dataclass(frozen=True)
class PermutationDimension:
    # order[level_name] = permutation over loop dims.
    order: Mapping[str, Tuple[str, ...]]

    def get(self, level_name: str) -> Tuple[str, ...]:
        value = self.order.get(level_name)
        if value is None:
            raise KeyError(f"Missing permutation for level '{level_name}'")
        return value

    def validate(self, loop_dims: Sequence[str], level_names: Sequence[str]) -> list[str]:
        errors: list[str] = []
        expected = tuple(loop_dims)
        expected_set = set(expected)
        for level_name in level_names:
            perm = self.order.get(level_name)
            if perm is None:
                errors.append(f"Missing permutation for level '{level_name}'")
                continue
            if len(perm) != len(expected):
                errors.append(
                    f"Permutation length mismatch at level '{level_name}': "
                    f"got {len(perm)}, expected {len(expected)}"
                )
                continue
            if set(perm) != expected_set:
                errors.append(
                    f"Permutation at level '{level_name}' must contain exactly {expected}"
                )
        return errors

    @staticmethod
    def identity(loop_dims: Sequence[str], level_names: Sequence[str]) -> "PermutationDimension":
        identity_order = tuple(loop_dims)
        return PermutationDimension(
            order={level_name: identity_order for level_name in level_names}
        )


@dataclass(frozen=True)
class SpatialDimension:
    # tag[(loop_dim, level_name)] = Temporal | Spatial_X | Spatial_Y.
    tag: Mapping[Tuple[str, str], SpatialTag]

    def get(self, loop_dim: str, level_name: str) -> SpatialTag:
        value = self.tag.get((loop_dim, level_name))
        if value is None:
            raise KeyError(f"Missing spatial tag for ({loop_dim}, {level_name})")
        return value

    def validate(self, loop_dims: Sequence[str], level_names: Sequence[str]) -> list[str]:
        errors: list[str] = []
        for loop_dim in loop_dims:
            for level_name in level_names:
                value = self.tag.get((loop_dim, level_name))
                if value is None:
                    errors.append(f"Missing spatial tag S({loop_dim},{level_name})")
                    continue
                if not isinstance(value, SpatialTag):
                    errors.append(
                        f"Invalid spatial tag for ({loop_dim},{level_name}): {value}"
                    )
        return errors

    def spatial_product_at_level(
        self,
        level_name: str,
        loop_dims: Sequence[str],
        factorization: FactorizationDimension,
    ) -> int:
        product = 1
        for loop_dim in loop_dims:
            tag = self.get(loop_dim, level_name)
            if tag in (SpatialTag.SPATIAL_X, SpatialTag.SPATIAL_Y):
                product *= factorization.get(loop_dim, level_name)
        return product

    @staticmethod
    def all_temporal(loop_dims: Sequence[str], level_names: Sequence[str]) -> "SpatialDimension":
        tags = {
            (loop_dim, level_name): SpatialTag.TEMPORAL
            for loop_dim in loop_dims
            for level_name in level_names
        }
        return SpatialDimension(tag=tags)


@dataclass(frozen=True)
class BypassDimension:
    # keep[(tensor_name, level_name)] = bool, where True means keep.
    keep: Mapping[Tuple[str, str], bool]

    def is_kept(self, tensor_name: str, level_name: str) -> bool:
        value = self.keep.get((tensor_name, level_name))
        if value is None:
            raise KeyError(f"Missing bypass bit b[{tensor_name},{level_name}]")
        return value

    def validate(self, tensor_names: Sequence[str], level_names: Sequence[str]) -> list[str]:
        errors: list[str] = []
        for tensor_name in tensor_names:
            for level_name in level_names:
                value = self.keep.get((tensor_name, level_name))
                if value is None:
                    errors.append(f"Missing bypass bit b[{tensor_name},{level_name}]")
                elif not isinstance(value, bool):
                    errors.append(
                        f"Bypass bit b[{tensor_name},{level_name}] must be bool"
                    )
        return errors

    @staticmethod
    def keep_all(tensor_names: Sequence[str], level_names: Sequence[str]) -> "BypassDimension":
        return BypassDimension(
            keep={
                (tensor_name, level_name): True
                for tensor_name in tensor_names
                for level_name in level_names
            }
        )


@dataclass(frozen=True)
class ComputeBindingDimension:
    # binding[primitive_op] = compute unit type.
    binding: Mapping[PrimitiveOp, ComputeUnitType]

    def get(self, op: PrimitiveOp) -> ComputeUnitType:
        value = self.binding.get(op)
        if value is None:
            raise KeyError(f"Missing compute binding for '{op.value}'")
        return value

    def validate(self) -> list[str]:
        errors: list[str] = []
        for op in self.binding:
            if not isinstance(op, PrimitiveOp):
                errors.append(f"Invalid primitive op key: {op}")
            unit_type = self.binding[op]
            if not isinstance(unit_type, ComputeUnitType):
                errors.append(f"Invalid compute unit for op '{op}': {unit_type}")
        return errors

    @staticmethod
    def keyswitch_default() -> "ComputeBindingDimension":
        return ComputeBindingDimension(
            binding={
                PrimitiveOp.MOD_MUL: ComputeUnitType.MOD_MUL,
                PrimitiveOp.MOD_ADD: ComputeUnitType.MOD_ADD,
                PrimitiveOp.NTT: ComputeUnitType.NTT,
                PrimitiveOp.INTT: ComputeUnitType.NTT,
            }
        )


@dataclass(frozen=True)
class MappingPoint:
    # M = <F, P, S, B, C>
    factorization: FactorizationDimension
    permutation: PermutationDimension
    spatial: SpatialDimension
    bypass: BypassDimension
    compute_binding: ComputeBindingDimension
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate_structure(
        self,
        workload: OperatorWorkload,
        arch: HardwareArchitecture,
    ) -> list[str]:
        loop_sizes = {d.name: d.size for d in workload.loop_dims}
        loop_dims = tuple(loop_sizes.keys())
        level_names = tuple(level.name for level in arch.sorted_levels)
        tensor_names = tuple(workload.tensors.keys())

        errors: list[str] = []
        errors.extend(self.factorization.validate(loop_sizes, level_names))
        errors.extend(self.permutation.validate(loop_dims, level_names))
        errors.extend(self.spatial.validate(loop_dims, level_names))
        errors.extend(self.bypass.validate(tensor_names, level_names))
        errors.extend(self.compute_binding.validate())
        return errors

    def tensor_tile_elements(
        self,
        tensor_name: str,
        level_name: str,
        workload: OperatorWorkload,
        arch: HardwareArchitecture,
    ) -> int:
        tensor = workload.tensors[tensor_name]
        if tensor.axes is None:
            raise ValueError(
                f"Tensor '{tensor_name}' has no axis annotation. "
                "Cannot evaluate tile footprint deterministically."
            )

        ordered_levels = [level.name for level in arch.sorted_levels]
        elements = 1
        for axis_name in tensor.axes:
            extent = self.factorization.temporal_extent_at_level(
                axis_name,
                target_level=level_name,
                ordered_levels=ordered_levels,
                spatial=self.spatial,
            )
            elements *= extent
        return elements


def required_ops_from_workload(workload: OperatorWorkload) -> Tuple[PrimitiveOp, ...]:
    stats = workload.compute_stats
    required: list[PrimitiveOp] = []
    if stats.get("mul_ops", 0) > 0:
        required.append(PrimitiveOp.MOD_MUL)
    if stats.get("add_ops", 0) > 0 or stats.get("mac_ops", 0) > 0:
        required.append(PrimitiveOp.MOD_ADD)
    if stats.get("ntt_calls", 0) > 0:
        required.append(PrimitiveOp.NTT)
    if stats.get("intt_calls", 0) > 0:
        required.append(PrimitiveOp.INTT)
    if stats.get("aut_calls", 0) > 0:
        required.append(PrimitiveOp.AUT)
    return tuple(dict.fromkeys(required))


def build_seed_mapping_point(
    workload: OperatorWorkload,
    arch: HardwareArchitecture,
) -> MappingPoint:
    loop_sizes = {d.name: d.size for d in workload.loop_dims}
    level_names = [level.name for level in arch.sorted_levels]
    tensor_names = list(workload.tensors.keys())
    storage_level_names = [level.name for level in arch.storage_levels]

    factorization = FactorizationDimension.seed(
        loop_sizes=loop_sizes,
        ordered_levels=level_names,
    )
    permutation = PermutationDimension.identity(
        loop_dims=list(loop_sizes.keys()),
        level_names=level_names,
    )
    spatial = SpatialDimension.all_temporal(
        loop_dims=list(loop_sizes.keys()),
        level_names=level_names,
    )

    keep: Dict[Tuple[str, str], bool] = {
        (tensor_name, level_name): False
        for tensor_name in tensor_names
        for level_name in level_names
    }
    for tensor_name in tensor_names:
        for level_name in storage_level_names:
            keep[(tensor_name, level_name)] = True
    bypass = BypassDimension(keep=keep)

    compute_binding = ComputeBindingDimension.keyswitch_default()
    metadata = {"seed": "identity_mapping"}
    return MappingPoint(
        factorization=factorization,
        permutation=permutation,
        spatial=spatial,
        bypass=bypass,
        compute_binding=compute_binding,
        metadata=metadata,
    )
