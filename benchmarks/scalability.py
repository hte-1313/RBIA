
"""Computational scalability benchmark for RBIA.

Measure execution time, inference throughput, traced memory usage
and synthetic classification accuracy during batched posterior
inference over large observation datasets.
"""

import argparse
import json
import platform
import time
import tracemalloc

import numpy as np

from rbia import ImprintModel, simulate


def run(rows: int, batch_size: int) -> dict:
    """Benchmark batched inference and return performance metrics."""
    if rows <= 0:
        raise ValueError("rows must be positive")
    if batch_size <= 0:
        raise ValueError("batch size must be positive")

    # Generate a reproducible synthetic workload with known
    # historical labels and independently missing measurements.
    rng = np.random.default_rng(17)
    model = ImprintModel(rng.normal(size=(4, 8)) * 2, 1)
    data, labels = simulate(model, rows, seed=42, missing_rate=0.1)

    correct = 0
    offset = 0

    # Exclude model construction and synthetic data generation
    # from the measured execution time and traced allocations.
    tracemalloc.start()
    start = time.perf_counter()

    try:
        # Process posterior probabilities incrementally without
        # retaining the complete posterior matrix in memory.
        for probabilities in model.iter_predict_proba(
            data, batch_size=batch_size
        ):
            end = offset + len(probabilities)
            correct += int(
                (probabilities.argmax(axis=1) == labels[offset:end]).sum()
            )
            offset = end

        elapsed = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()

    finally:
        tracemalloc.stop()

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "rows": rows,
        "features": 8,
        "histories": 4,
        "batch_size": batch_size,
        "seconds": round(elapsed, 4),
        "rows_per_second": round(rows / elapsed),

        # Traced allocations are not equivalent to total process
        # memory usage. Report input storage separately.
        "peak_traced_inference_mib": round(peak / 2**20, 4),
        "input_and_labels_mib": round(
            (data.nbytes + labels.nbytes) / 2**20, 4
        ),

        "synthetic_accuracy": round(correct / rows, 6),
    }


def main() -> None:
    """Parse benchmark parameters and report results as JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1000000)
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()
    print(json.dumps(run(args.rows, args.batch_size), indent=2))


if __name__ == "__main__":
    main()
