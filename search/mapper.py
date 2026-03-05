from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from engine import AnalyticalEvaluator, EvaluationResult
from hardware import HardwareArchitecture, TopologyGraph
from mapspace import (
    BypassDimension,
    ComputeBindingDimension,
    FactorizationDimension,
    MappingPoint,
    PermutationDimension,
    SpatialDimension,
    SpatialTag,
)
from workload import OperatorWorkload, TensorRole


@dataclass(frozen=True)
class SearchConfig:
    random_seed: int = 0
    objective: str = "energy"
    invalid_penalty: float = 1e30
    include_seed_mapping: bool = True
    # Sampling heuristics
    factor_one_bias: float = 0.65
    spatial_enable_prob: float = 0.25
    bypass_keep_prob: float = 0.45
    mutation_prob: float = 0.35


@dataclass(frozen=True)
class SearchCandidate:
    mapping: MappingPoint
    evaluation: EvaluationResult
    score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "evaluation": self.evaluation.to_dict(),
            "mapping": mapping_point_to_dict(self.mapping),
        }


@dataclass(frozen=True)
class SearchSummary:
    method: str
    best: SearchCandidate | None
    total_evaluated: int
    valid_count: int
    invalid_count: int
    history_best_score: Tuple[float, ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "best": None if self.best is None else self.best.to_dict(),
            "total_evaluated": self.total_evaluated,
            "valid_count": self.valid_count,
            "invalid_count": self.invalid_count,
            "history_best_score": list(self.history_best_score),
            "metadata": dict(self.metadata),
        }


class MapperSearch:
    def __init__(
        self,
        evaluator: AnalyticalEvaluator | None = None,
        config: SearchConfig | None = None,
    ) -> None:
        self.evaluator = evaluator or AnalyticalEvaluator()
        self.config = config or SearchConfig()
        self.rng = random.Random(self.config.random_seed)

    def random_search(
        self,
        workload: OperatorWorkload,
        arch: HardwareArchitecture,
        topology: TopologyGraph,
        num_samples: int = 500,
    ) -> SearchSummary:
        if num_samples <= 0:
            raise ValueError("num_samples must be > 0")

        best: SearchCandidate | None = None
        valid_count = 0
        invalid_count = 0
        history: List[float] = []

        initial_mappings: List[MappingPoint] = []
        if self.config.include_seed_mapping:
            initial_mappings.append(build_seed_like_mapping(workload, arch))

        evaluated = 0
        for mapping in initial_mappings:
            cand = self._evaluate_candidate(mapping, workload, arch, topology)
            evaluated += 1
            if cand.evaluation.valid_mapping:
                valid_count += 1
                if best is None or cand.score < best.score:
                    best = cand
            else:
                invalid_count += 1
            history.append(best.score if best is not None else self.config.invalid_penalty)

        while evaluated < num_samples:
            mapping = self.sample_random_mapping(workload, arch)
            cand = self._evaluate_candidate(mapping, workload, arch, topology)
            evaluated += 1
            if cand.evaluation.valid_mapping:
                valid_count += 1
                if best is None or cand.score < best.score:
                    best = cand
            else:
                invalid_count += 1
            history.append(best.score if best is not None else self.config.invalid_penalty)

        return SearchSummary(
            method="random",
            best=best,
            total_evaluated=evaluated,
            valid_count=valid_count,
            invalid_count=invalid_count,
            history_best_score=tuple(history),
            metadata={"num_samples": num_samples, "seed": self.config.random_seed},
        )

    def evolutionary_search(
        self,
        workload: OperatorWorkload,
        arch: HardwareArchitecture,
        topology: TopologyGraph,
        population_size: int = 48,
        generations: int = 40,
        elite_count: int = 8,
        crossover_rate: float = 0.65,
    ) -> SearchSummary:
        if population_size < 4:
            raise ValueError("population_size must be >= 4")
        if generations <= 0:
            raise ValueError("generations must be > 0")
        if elite_count <= 0 or elite_count >= population_size:
            raise ValueError("elite_count must satisfy 0 < elite_count < population_size")
        if not (0.0 <= crossover_rate <= 1.0):
            raise ValueError("crossover_rate must be within [0, 1]")

        population: List[MappingPoint] = []
        if self.config.include_seed_mapping:
            population.append(build_seed_like_mapping(workload, arch))
        while len(population) < population_size:
            population.append(self.sample_random_mapping(workload, arch))

        best: SearchCandidate | None = None
        valid_count = 0
        invalid_count = 0
        total_evaluated = 0
        history: List[float] = []

        for _ in range(generations):
            evaluated_pop: List[SearchCandidate] = []
            for mapping in population:
                cand = self._evaluate_candidate(mapping, workload, arch, topology)
                evaluated_pop.append(cand)
                total_evaluated += 1
                if cand.evaluation.valid_mapping:
                    valid_count += 1
                    if best is None or cand.score < best.score:
                        best = cand
                else:
                    invalid_count += 1

            # Sort by score, valid first via finite score.
            evaluated_pop.sort(key=lambda c: c.score)
            elites = evaluated_pop[:elite_count]
            history.append(best.score if best is not None else self.config.invalid_penalty)

            # Parent pool prefers valid candidates, fallback to elites.
            parent_pool = [cand for cand in evaluated_pop if cand.evaluation.valid_mapping]
            if len(parent_pool) < 2:
                parent_pool = elites

            next_population: List[MappingPoint] = [cand.mapping for cand in elites]
            while len(next_population) < population_size:
                p1 = self._tournament_select(parent_pool, k=3)
                p2 = self._tournament_select(parent_pool, k=3)

                if self.rng.random() < crossover_rate:
                    child = self.crossover_mapping(p1.mapping, p2.mapping, workload, arch)
                else:
                    child = p1.mapping

                if self.rng.random() < self.config.mutation_prob:
                    child = self.mutate_mapping(child, workload, arch)

                next_population.append(child)

            population = next_population

        return SearchSummary(
            method="evolutionary",
            best=best,
            total_evaluated=total_evaluated,
            valid_count=valid_count,
            invalid_count=invalid_count,
            history_best_score=tuple(history),
            metadata={
                "population_size": population_size,
                "generations": generations,
                "elite_count": elite_count,
                "crossover_rate": crossover_rate,
                "seed": self.config.random_seed,
            },
        )

    def sample_random_mapping(
        self,
        workload: OperatorWorkload,
        arch: HardwareArchitecture,
    ) -> MappingPoint:
        level_names = [level.name for level in arch.sorted_levels]
        loop_dims = [dim.name for dim in workload.loop_dims]
        loop_sizes = {dim.name: dim.size for dim in workload.loop_dims}
        tensor_names = list(workload.tensors.keys())

        factors: Dict[Tuple[str, str], int] = {}
        for loop_dim, total_size in loop_sizes.items():
            row = random_factor_row(
                total=total_size,
                level_names=level_names,
                rng=self.rng,
                one_bias=self.config.factor_one_bias,
            )
            for level_name, value in row.items():
                factors[(loop_dim, level_name)] = value
        factorization = FactorizationDimension(factors=factors)

        permutation = PermutationDimension(
            order={
                level_name: tuple(self.rng.sample(loop_dims, len(loop_dims)))
                for level_name in level_names
            }
        )

        spatial = SpatialDimension(
            tag=random_spatial_tags(
                loop_dims=loop_dims,
                level_names=level_names,
                factorization=factorization,
                arch=arch,
                rng=self.rng,
                enable_prob=self.config.spatial_enable_prob,
            )
        )

        bypass_keep = random_bypass_bits(
            tensor_names=tensor_names,
            level_names=level_names,
            rng=self.rng,
            keep_prob=self.config.bypass_keep_prob,
        )
        bypass_keep = enforce_bypass_rules(
            keep=bypass_keep,
            workload=workload,
            arch=arch,
        )
        bypass = BypassDimension(keep=bypass_keep)

        compute_binding = ComputeBindingDimension.keyswitch_default()

        return MappingPoint(
            factorization=factorization,
            permutation=permutation,
            spatial=spatial,
            bypass=bypass,
            compute_binding=compute_binding,
            metadata={"sampled": "random"},
        )

    def mutate_mapping(
        self,
        mapping: MappingPoint,
        workload: OperatorWorkload,
        arch: HardwareArchitecture,
    ) -> MappingPoint:
        level_names = [level.name for level in arch.sorted_levels]
        loop_dims = [dim.name for dim in workload.loop_dims]
        loop_sizes = {dim.name: dim.size for dim in workload.loop_dims}
        tensor_names = list(workload.tensors.keys())

        factors = dict(mapping.factorization.factors)
        order = dict(mapping.permutation.order)
        tags = dict(mapping.spatial.tag)
        keep = dict(mapping.bypass.keep)

        mutation_kind = self.rng.choice(
            ["factor", "perm", "spatial", "bypass"]
        )

        if mutation_kind == "factor":
            loop_dim = self.rng.choice(loop_dims)
            row = random_factor_row(
                total=loop_sizes[loop_dim],
                level_names=level_names,
                rng=self.rng,
                one_bias=self.config.factor_one_bias,
            )
            for level_name, value in row.items():
                factors[(loop_dim, level_name)] = value

        elif mutation_kind == "perm":
            level_name = self.rng.choice(level_names)
            perm = list(order[level_name])
            if len(perm) >= 2:
                i, j = self.rng.sample(range(len(perm)), 2)
                perm[i], perm[j] = perm[j], perm[i]
            order[level_name] = tuple(perm)

        elif mutation_kind == "spatial":
            level_name = self.rng.choice(level_names)
            # Resample one level and then repair.
            level_tags = sample_spatial_tags_for_level(
                loop_dims=loop_dims,
                level_name=level_name,
                factorization=FactorizationDimension(factors=factors),
                arch=arch,
                rng=self.rng,
                enable_prob=self.config.spatial_enable_prob,
            )
            for dim, tag in level_tags.items():
                tags[(dim, level_name)] = tag
            tags = repair_spatial_tags(
                tags=tags,
                loop_dims=loop_dims,
                level_names=level_names,
                factorization=FactorizationDimension(factors=factors),
                arch=arch,
                rng=self.rng,
            )

        else:  # bypass
            tensor_name = self.rng.choice(tensor_names)
            storage_levels = [name for name in level_names if arch.get_level(name).is_storage]
            level_name = self.rng.choice(storage_levels)
            keep[(tensor_name, level_name)] = not keep.get((tensor_name, level_name), False)

        keep = enforce_bypass_rules(keep=keep, workload=workload, arch=arch)

        return MappingPoint(
            factorization=FactorizationDimension(factors=factors),
            permutation=PermutationDimension(order=order),
            spatial=SpatialDimension(tag=tags),
            bypass=BypassDimension(keep=keep),
            compute_binding=mapping.compute_binding,
            metadata={"mutated": mutation_kind},
        )

    def crossover_mapping(
        self,
        parent_a: MappingPoint,
        parent_b: MappingPoint,
        workload: OperatorWorkload,
        arch: HardwareArchitecture,
    ) -> MappingPoint:
        level_names = [level.name for level in arch.sorted_levels]
        loop_dims = [dim.name for dim in workload.loop_dims]
        tensor_names = list(workload.tensors.keys())

        factors: Dict[Tuple[str, str], int] = {}
        for loop_dim in loop_dims:
            source = parent_a if self.rng.random() < 0.5 else parent_b
            for level_name in level_names:
                factors[(loop_dim, level_name)] = source.factorization.get(
                    loop_dim, level_name
                )
        factorization = FactorizationDimension(factors=factors)

        order: Dict[str, Tuple[str, ...]] = {}
        for level_name in level_names:
            source = parent_a if self.rng.random() < 0.5 else parent_b
            order[level_name] = source.permutation.get(level_name)
        permutation = PermutationDimension(order=order)

        tags: Dict[Tuple[str, str], SpatialTag] = {}
        for level_name in level_names:
            source = parent_a if self.rng.random() < 0.5 else parent_b
            for dim in loop_dims:
                tags[(dim, level_name)] = source.spatial.get(dim, level_name)
        tags = repair_spatial_tags(
            tags=tags,
            loop_dims=loop_dims,
            level_names=level_names,
            factorization=factorization,
            arch=arch,
            rng=self.rng,
        )
        spatial = SpatialDimension(tag=tags)

        keep: Dict[Tuple[str, str], bool] = {}
        for tensor_name in tensor_names:
            for level_name in level_names:
                source = parent_a if self.rng.random() < 0.5 else parent_b
                keep[(tensor_name, level_name)] = source.bypass.is_kept(
                    tensor_name, level_name
                )
        keep = enforce_bypass_rules(keep=keep, workload=workload, arch=arch)
        bypass = BypassDimension(keep=keep)

        compute_binding = (
            parent_a.compute_binding if self.rng.random() < 0.5 else parent_b.compute_binding
        )
        return MappingPoint(
            factorization=factorization,
            permutation=permutation,
            spatial=spatial,
            bypass=bypass,
            compute_binding=compute_binding,
            metadata={"crossed": "yes"},
        )

    def _evaluate_candidate(
        self,
        mapping: MappingPoint,
        workload: OperatorWorkload,
        arch: HardwareArchitecture,
        topology: TopologyGraph,
    ) -> SearchCandidate:
        result = self.evaluator.evaluate(workload, mapping, arch, topology)
        score = self.score(result)
        return SearchCandidate(mapping=mapping, evaluation=result, score=score)

    def score(self, result: EvaluationResult) -> float:
        if not result.valid_mapping:
            return self.config.invalid_penalty

        if self.config.objective == "energy":
            return float(result.total_energy_pj + 1e-6 * result.total_cycles)
        if self.config.objective == "cycles":
            return float(result.total_cycles + 1e-9 * result.total_energy_pj)
        if self.config.objective == "edp":
            return float(result.total_energy_pj * result.total_cycles)
        raise ValueError(
            f"Unsupported objective '{self.config.objective}'. "
            "Use: energy | cycles | edp"
        )

    def _tournament_select(
        self,
        candidates: Sequence[SearchCandidate],
        k: int = 3,
    ) -> SearchCandidate:
        if not candidates:
            raise ValueError("Tournament candidate pool cannot be empty")
        group = [self.rng.choice(candidates) for _ in range(max(1, k))]
        return min(group, key=lambda c: c.score)


def build_seed_like_mapping(
    workload: OperatorWorkload,
    arch: HardwareArchitecture,
) -> MappingPoint:
    # Seed mapping: most factors at outermost level, temporal-first.
    level_names = [level.name for level in arch.sorted_levels]
    loop_dims = [dim.name for dim in workload.loop_dims]
    loop_sizes = {dim.name: dim.size for dim in workload.loop_dims}
    tensor_names = list(workload.tensors.keys())

    factors: Dict[Tuple[str, str], int] = {}
    outer = level_names[-1]
    for loop_dim, total_size in loop_sizes.items():
        for level_name in level_names:
            factors[(loop_dim, level_name)] = 1
        factors[(loop_dim, outer)] = total_size

    tags = {
        (loop_dim, level_name): SpatialTag.TEMPORAL
        for loop_dim in loop_dims
        for level_name in level_names
    }

    keep: Dict[Tuple[str, str], bool] = {
        (tensor_name, level_name): arch.get_level(level_name).is_storage
        for tensor_name in tensor_names
        for level_name in level_names
    }
    keep = enforce_bypass_rules(keep=keep, workload=workload, arch=arch)

    return MappingPoint(
        factorization=FactorizationDimension(factors=factors),
        permutation=PermutationDimension(
            order={level_name: tuple(loop_dims) for level_name in level_names}
        ),
        spatial=SpatialDimension(tag=tags),
        bypass=BypassDimension(keep=keep),
        compute_binding=ComputeBindingDimension.keyswitch_default(),
        metadata={"seed": "default"},
    )


def random_factor_row(
    total: int,
    level_names: Sequence[str],
    rng: random.Random,
    one_bias: float = 0.65,
) -> Dict[str, int]:
    if total <= 0:
        raise ValueError("total must be > 0")
    if not level_names:
        raise ValueError("level_names must be non-empty")

    remaining = total
    result: Dict[str, int] = {}
    for idx, level_name in enumerate(level_names):
        is_last = idx == len(level_names) - 1
        if is_last:
            result[level_name] = remaining
            break
        divisors = list(divisors_of(remaining))
        if 1 in divisors and rng.random() < one_bias:
            choice = 1
        else:
            choice = rng.choice(divisors)
        result[level_name] = choice
        remaining //= choice
    return result


def random_spatial_tags(
    loop_dims: Sequence[str],
    level_names: Sequence[str],
    factorization: FactorizationDimension,
    arch: HardwareArchitecture,
    rng: random.Random,
    enable_prob: float = 0.25,
) -> Dict[Tuple[str, str], SpatialTag]:
    tags: Dict[Tuple[str, str], SpatialTag] = {}
    for level_name in level_names:
        level_tags = sample_spatial_tags_for_level(
            loop_dims=loop_dims,
            level_name=level_name,
            factorization=factorization,
            arch=arch,
            rng=rng,
            enable_prob=enable_prob,
        )
        for dim, tag in level_tags.items():
            tags[(dim, level_name)] = tag
    return repair_spatial_tags(
        tags=tags,
        loop_dims=loop_dims,
        level_names=level_names,
        factorization=factorization,
        arch=arch,
        rng=rng,
    )


def sample_spatial_tags_for_level(
    loop_dims: Sequence[str],
    level_name: str,
    factorization: FactorizationDimension,
    arch: HardwareArchitecture,
    rng: random.Random,
    enable_prob: float = 0.25,
) -> Dict[str, SpatialTag]:
    limit = arch.available_spatial_instances(level_name)
    if limit <= 1:
        return {dim: SpatialTag.TEMPORAL for dim in loop_dims}

    shuffled = list(loop_dims)
    rng.shuffle(shuffled)
    remaining_limit = limit
    result: Dict[str, SpatialTag] = {dim: SpatialTag.TEMPORAL for dim in loop_dims}

    for dim in shuffled:
        factor = factorization.get(dim, level_name)
        if factor <= 1:
            continue
        if rng.random() > enable_prob:
            continue
        if remaining_limit >= factor:
            result[dim] = rng.choice([SpatialTag.SPATIAL_X, SpatialTag.SPATIAL_Y])
            remaining_limit = max(1, remaining_limit // factor)
    return result


def repair_spatial_tags(
    tags: Mapping[Tuple[str, str], SpatialTag],
    loop_dims: Sequence[str],
    level_names: Sequence[str],
    factorization: FactorizationDimension,
    arch: HardwareArchitecture,
    rng: random.Random,
) -> Dict[Tuple[str, str], SpatialTag]:
    fixed = dict(tags)
    for level_name in level_names:
        limit = arch.available_spatial_instances(level_name)
        if limit <= 1:
            for dim in loop_dims:
                fixed[(dim, level_name)] = SpatialTag.TEMPORAL
            continue

        # Reduce spatial tags until product <= limit.
        while True:
            product = 1
            spatial_dims: List[str] = []
            for dim in loop_dims:
                tag = fixed[(dim, level_name)]
                if tag in (SpatialTag.SPATIAL_X, SpatialTag.SPATIAL_Y):
                    spatial_dims.append(dim)
                    product *= factorization.get(dim, level_name)

            if product <= limit:
                break
            if not spatial_dims:
                break

            dim_to_disable = rng.choice(spatial_dims)
            fixed[(dim_to_disable, level_name)] = SpatialTag.TEMPORAL

    return fixed


def random_bypass_bits(
    tensor_names: Sequence[str],
    level_names: Sequence[str],
    rng: random.Random,
    keep_prob: float = 0.45,
) -> Dict[Tuple[str, str], bool]:
    return {
        (tensor_name, level_name): (rng.random() < keep_prob)
        for tensor_name in tensor_names
        for level_name in level_names
    }


def enforce_bypass_rules(
    keep: Mapping[Tuple[str, str], bool],
    workload: OperatorWorkload,
    arch: HardwareArchitecture,
) -> Dict[Tuple[str, str], bool]:
    fixed = dict(keep)
    level_names = [level.name for level in arch.sorted_levels]
    outer = arch.outermost_storage_level().name
    inner = arch.innermost_storage_level().name

    for tensor_name, tensor in workload.tensors.items():
        # Non-storage levels cannot keep tensors.
        for level_name in level_names:
            if not arch.get_level(level_name).is_storage:
                fixed[(tensor_name, level_name)] = False

        # All tensors must reach compute.
        fixed[(tensor_name, inner)] = True

        # Inputs/params require physical source.
        if tensor.role in (TensorRole.INPUT, TensorRole.PARAMETER):
            fixed[(tensor_name, outer)] = True

        # Keep at least one storage level for every tensor.
        storage_levels = [name for name in level_names if arch.get_level(name).is_storage]
        if not any(fixed.get((tensor_name, level_name), False) for level_name in storage_levels):
            fixed[(tensor_name, inner)] = True
    return fixed


@lru_cache(maxsize=4096)
def divisors_of(n: int) -> Tuple[int, ...]:
    if n <= 0:
        raise ValueError("n must be > 0")
    small: List[int] = []
    large: List[int] = []
    upper = int(math.isqrt(n))
    for i in range(1, upper + 1):
        if n % i == 0:
            small.append(i)
            j = n // i
            if j != i:
                large.append(j)
    return tuple(small + list(reversed(large)))


def mapping_point_to_dict(mapping: MappingPoint) -> Dict[str, Any]:
    factors = {
        f"{loop_dim}@{level_name}": value
        for (loop_dim, level_name), value in mapping.factorization.factors.items()
    }
    order = {level_name: list(perm) for level_name, perm in mapping.permutation.order.items()}
    spatial = {
        f"{loop_dim}@{level_name}": tag.value
        for (loop_dim, level_name), tag in mapping.spatial.tag.items()
    }
    bypass = {
        f"{tensor_name}@{level_name}": keep
        for (tensor_name, level_name), keep in mapping.bypass.keep.items()
    }
    binding = {op.value: unit.value for op, unit in mapping.compute_binding.binding.items()}

    return {
        "factorization": factors,
        "permutation": order,
        "spatial": spatial,
        "bypass": bypass,
        "compute_binding": binding,
        "metadata": dict(mapping.metadata),
    }
