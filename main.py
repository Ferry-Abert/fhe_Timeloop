from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

from engine import AnalyticalEvaluator
from hardware import default_f1_architecture, default_f1_topology
from search import MapperSearch, SearchConfig, SearchSummary
from workload import KeySwitchConfig, build_keyswitch_operator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified entry for FHE-Timeloop MVP (CKKS KeySwitch)."
    )
    parser.add_argument(
        "--method",
        choices=["random", "evolutionary", "both"],
        default="both",
        help="Search method to run.",
    )
    parser.add_argument("--L", type=int, default=16, help="CKKS modulus limb count.")
    parser.add_argument("--N", type=int, default=16384, help="CKKS polynomial degree.")
    parser.add_argument(
        "--word-bytes",
        type=int,
        default=4,
        help="Bytes per word element for tensors.",
    )
    parser.add_argument(
        "--objective",
        choices=["energy", "cycles", "edp"],
        default="energy",
        help="Search objective.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--include-seed-mapping",
        action="store_true",
        help="Include deterministic seed mapping in initial candidates.",
    )

    # Random search
    parser.add_argument(
        "--random-samples",
        type=int,
        default=200,
        help="Number of random samples for random search.",
    )

    # Evolutionary search
    parser.add_argument(
        "--population-size",
        type=int,
        default=48,
        help="Population size for evolutionary search.",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=30,
        help="Number of generations for evolutionary search.",
    )
    parser.add_argument(
        "--elite-count",
        type=int,
        default=8,
        help="Elite count for evolutionary search.",
    )
    parser.add_argument(
        "--crossover-rate",
        type=float,
        default=0.65,
        help="Crossover rate for evolutionary search.",
    )
    parser.add_argument(
        "--mutation-prob",
        type=float,
        default=0.35,
        help="Mutation probability for evolutionary search.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="outputs/latest_result.json",
        help="Path to output JSON file.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output.",
    )
    return parser.parse_args()


def run_random(
    searcher: MapperSearch,
    workload,
    arch,
    topology,
    samples: int,
) -> SearchSummary:
    return searcher.random_search(
        workload=workload,
        arch=arch,
        topology=topology,
        num_samples=samples,
    )


def run_evolutionary(
    searcher: MapperSearch,
    workload,
    arch,
    topology,
    population_size: int,
    generations: int,
    elite_count: int,
    crossover_rate: float,
) -> SearchSummary:
    return searcher.evolutionary_search(
        workload=workload,
        arch=arch,
        topology=topology,
        population_size=population_size,
        generations=generations,
        elite_count=elite_count,
        crossover_rate=crossover_rate,
    )


def best_of(summaries: Dict[str, Optional[SearchSummary]]) -> tuple[str | None, float | None]:
    best_method: str | None = None
    best_score: float | None = None
    for method, summary in summaries.items():
        if summary is None or summary.best is None:
            continue
        score = summary.best.score
        if best_score is None or score < best_score:
            best_score = score
            best_method = method
    return best_method, best_score


def main() -> None:
    args = parse_args()

    workload = build_keyswitch_operator(
        KeySwitchConfig(
            L=args.L,
            N=args.N,
            word_bytes=args.word_bytes,
            scheme="ckks",
        )
    )
    arch = default_f1_architecture()
    topology = default_f1_topology()
    evaluator = AnalyticalEvaluator()
    searcher = MapperSearch(
        evaluator=evaluator,
        config=SearchConfig(
            random_seed=args.seed,
            objective=args.objective,
            include_seed_mapping=args.include_seed_mapping,
            mutation_prob=args.mutation_prob,
        ),
    )

    random_summary: SearchSummary | None = None
    evo_summary: SearchSummary | None = None

    if args.method in ("random", "both"):
        random_summary = run_random(
            searcher=searcher,
            workload=workload,
            arch=arch,
            topology=topology,
            samples=args.random_samples,
        )

    if args.method in ("evolutionary", "both"):
        evo_summary = run_evolutionary(
            searcher=searcher,
            workload=workload,
            arch=arch,
            topology=topology,
            population_size=args.population_size,
            generations=args.generations,
            elite_count=args.elite_count,
            crossover_rate=args.crossover_rate,
        )

    summaries = {
        "random": random_summary,
        "evolutionary": evo_summary,
    }
    best_method, best_score = best_of(summaries)

    result: Dict[str, Any] = {
        "input": {
            "method": args.method,
            "L": args.L,
            "N": args.N,
            "word_bytes": args.word_bytes,
            "objective": args.objective,
            "seed": args.seed,
            "random_samples": args.random_samples,
            "population_size": args.population_size,
            "generations": args.generations,
            "elite_count": args.elite_count,
            "crossover_rate": args.crossover_rate,
            "mutation_prob": args.mutation_prob,
            "include_seed_mapping": args.include_seed_mapping,
        },
        "results": {
            "random": None if random_summary is None else random_summary.to_dict(),
            "evolutionary": None if evo_summary is None else evo_summary.to_dict(),
        },
        "best": {
            "method": best_method,
            "score": best_score,
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.pretty:
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        out_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")

    print(f"[done] result written to: {out_path}")
    print(f"[done] best method: {best_method}, score: {best_score}")
    if random_summary is not None:
        print(
            "[random] "
            f"evaluated={random_summary.total_evaluated}, "
            f"valid={random_summary.valid_count}, invalid={random_summary.invalid_count}"
        )
    if evo_summary is not None:
        print(
            "[evolutionary] "
            f"evaluated={evo_summary.total_evaluated}, "
            f"valid={evo_summary.valid_count}, invalid={evo_summary.invalid_count}"
        )


if __name__ == "__main__":
    main()
