from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Mapping, Sequence, Tuple


class DataDomain(str, Enum):
    COEFFICIENT = "coefficient"
    NTT = "ntt"
    MIXED = "mixed"


class TensorRole(str, Enum):
    INPUT = "input"
    OUTPUT = "output"
    INTERMEDIATE = "intermediate"
    PARAMETER = "parameter"


class AccessType(str, Enum):
    READ = "read"
    WRITE = "write"
    READ_WRITE = "read_write"


@dataclass(frozen=True)
class LoopDim:
    name: str
    size: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("LoopDim.name must be non-empty")
        if self.size <= 0:
            raise ValueError("LoopDim.size must be > 0")


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: Tuple[int, ...]
    axes: Tuple[str, ...] | None
    role: TensorRole
    domain: DataDomain
    bytes_per_element: int = 4

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("TensorSpec.name must be non-empty")
        if not self.shape:
            raise ValueError("TensorSpec.shape must be non-empty")
        if any(dim <= 0 for dim in self.shape):
            raise ValueError("TensorSpec.shape dims must be > 0")
        if self.axes is not None:
            if len(self.axes) != len(self.shape):
                raise ValueError(
                    f"TensorSpec.axes size mismatch for tensor '{self.name}'"
                )
            if any(not axis for axis in self.axes):
                raise ValueError(f"TensorSpec.axes must be non-empty for '{self.name}'")
        if self.bytes_per_element <= 0:
            raise ValueError("TensorSpec.bytes_per_element must be > 0")

    @property
    def elements(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    @property
    def size_bytes(self) -> int:
        return self.elements * self.bytes_per_element


@dataclass(frozen=True)
class TensorAccess:
    tensor: str
    indices: Tuple[str, ...]
    access_type: AccessType
    predicate: str | None = None

    def __post_init__(self) -> None:
        if not self.tensor:
            raise ValueError("TensorAccess.tensor must be non-empty")
        if not self.indices:
            raise ValueError("TensorAccess.indices must be non-empty")


@dataclass(frozen=True)
class OperatorWorkload:
    name: str
    scheme: str
    loop_dims: Tuple[LoopDim, ...]
    tensors: Mapping[str, TensorSpec]
    accesses: Tuple[TensorAccess, ...]
    compute_stats: Mapping[str, int] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("OperatorWorkload.name must be non-empty")
        if not self.scheme:
            raise ValueError("OperatorWorkload.scheme must be non-empty")
        if not self.loop_dims:
            raise ValueError("OperatorWorkload.loop_dims must be non-empty")
        if not self.tensors:
            raise ValueError("OperatorWorkload.tensors must be non-empty")

        loop_names = [d.name for d in self.loop_dims]
        if len(loop_names) != len(set(loop_names)):
            raise ValueError("OperatorWorkload.loop_dims contains duplicate names")

        for access in self.accesses:
            if access.tensor not in self.tensors:
                raise ValueError(
                    f"TensorAccess references unknown tensor '{access.tensor}'"
                )

    @property
    def total_tensor_bytes(self) -> int:
        return sum(t.size_bytes for t in self.tensors.values())

    def tensor_bytes_by_role(self) -> Dict[str, int]:
        result: Dict[str, int] = {}
        for tensor in self.tensors.values():
            role = tensor.role.value
            result[role] = result.get(role, 0) + tensor.size_bytes
        return result

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "scheme": self.scheme,
            "loop_dims": [{"name": d.name, "size": d.size} for d in self.loop_dims],
            "tensors": {
                name: {
                    "shape": tensor.shape,
                    "axes": tensor.axes,
                    "role": tensor.role.value,
                    "domain": tensor.domain.value,
                    "bytes_per_element": tensor.bytes_per_element,
                    "size_bytes": tensor.size_bytes,
                }
                for name, tensor in self.tensors.items()
            },
            "accesses": [
                {
                    "tensor": access.tensor,
                    "indices": access.indices,
                    "access_type": access.access_type.value,
                    "predicate": access.predicate,
                }
                for access in self.accesses
            ],
            "compute_stats": dict(self.compute_stats),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class WorkloadProgram:
    scheme: str
    operators: Tuple[OperatorWorkload, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.scheme:
            raise ValueError("WorkloadProgram.scheme must be non-empty")
        if not self.operators:
            raise ValueError("WorkloadProgram.operators must be non-empty")
        if any(op.scheme != self.scheme for op in self.operators):
            raise ValueError("All operators must use the same scheme as WorkloadProgram")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scheme": self.scheme,
            "operators": [op.to_dict() for op in self.operators],
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class KeySwitchConfig:
    L: int
    N: int
    word_bytes: int = 4
    scheme: str = "ckks"

    def __post_init__(self) -> None:
        if self.L <= 0:
            raise ValueError("KeySwitchConfig.L must be > 0")
        if self.N <= 0:
            raise ValueError("KeySwitchConfig.N must be > 0")
        if self.word_bytes <= 0:
            raise ValueError("KeySwitchConfig.word_bytes must be > 0")
        if self.scheme.lower() != "ckks":
            raise ValueError("Only CKKS scheme is supported in MVP")


def build_keyswitch_operator(config: KeySwitchConfig) -> OperatorWorkload:
    L, N = config.L, config.N
    word_bytes = config.word_bytes

    tensors = {
        "x": TensorSpec(
            name="x",
            shape=(L, N),
            axes=("i", "k"),
            role=TensorRole.INPUT,
            domain=DataDomain.NTT,
            bytes_per_element=word_bytes,
        ),
        "ksh0": TensorSpec(
            name="ksh0",
            shape=(L, L, N),
            axes=("i", "j", "k"),
            role=TensorRole.PARAMETER,
            domain=DataDomain.NTT,
            bytes_per_element=word_bytes,
        ),
        "ksh1": TensorSpec(
            name="ksh1",
            shape=(L, L, N),
            axes=("i", "j", "k"),
            role=TensorRole.PARAMETER,
            domain=DataDomain.NTT,
            bytes_per_element=word_bytes,
        ),
        "y": TensorSpec(
            name="y",
            shape=(L, N),
            axes=("i", "k"),
            role=TensorRole.INTERMEDIATE,
            domain=DataDomain.COEFFICIENT,
            bytes_per_element=word_bytes,
        ),
        "u0": TensorSpec(
            name="u0",
            shape=(L, N),
            axes=("j", "k"),
            role=TensorRole.OUTPUT,
            domain=DataDomain.NTT,
            bytes_per_element=word_bytes,
        ),
        "u1": TensorSpec(
            name="u1",
            shape=(L, N),
            axes=("j", "k"),
            role=TensorRole.OUTPUT,
            domain=DataDomain.NTT,
            bytes_per_element=word_bytes,
        ),
    }

    accesses = (
        # Pre-stage: y[i] = INTT(x[i], q_i)
        TensorAccess("x", ("i", "k"), AccessType.READ),
        TensorAccess("y", ("i", "k"), AccessType.WRITE),
        # Main stage:
        TensorAccess("x", ("i", "k"), AccessType.READ, predicate="i == j"),
        TensorAccess("y", ("i", "k"), AccessType.READ, predicate="i != j"),
        TensorAccess("ksh0", ("i", "j", "k"), AccessType.READ),
        TensorAccess("ksh1", ("i", "j", "k"), AccessType.READ),
        TensorAccess("u0", ("j", "k"), AccessType.READ_WRITE),
        TensorAccess("u1", ("j", "k"), AccessType.READ_WRITE),
    )

    compute_stats = {
        "intt_calls": L,
        "ntt_calls": L * (L - 1),
        "mul_ops": 2 * L * L * N,
        "add_ops": 2 * L * L * N,
        "mac_ops": 2 * L * L * N,
    }

    metadata = {
        "description": "CKKS KeySwitch lowered to normalized i-j-k loop form",
        "canonical_loops": ("i", "j", "k"),
    }

    return OperatorWorkload(
        name="keyswitch",
        scheme="ckks",
        loop_dims=(LoopDim("i", L), LoopDim("j", L), LoopDim("k", N)),
        tensors=tensors,
        accesses=accesses,
        compute_stats=compute_stats,
        metadata=metadata,
    )


def build_workload_program(
    scheme: str, operators: Sequence[OperatorWorkload], metadata: Mapping[str, Any] | None = None
) -> WorkloadProgram:
    normalized_scheme = scheme.lower()
    return WorkloadProgram(
        scheme=normalized_scheme,
        operators=tuple(operators),
        metadata=dict(metadata or {}),
    )
