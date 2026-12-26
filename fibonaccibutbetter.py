import csv
import gc
import statistics
import sys
import time
from contextlib import contextmanager
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np

try:
    import psutil

    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

try:
    import gmpy2  # type: ignore

    HAS_GMPY2 = True
except ImportError:
    HAS_GMPY2 = False


@contextmanager
def temporary_recursion_limit(limit):
    """Temporarily raise the recursion limit."""
    old_limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(max(old_limit, limit))
        yield
    finally:
        sys.setrecursionlimit(old_limit)


def validate_fibonacci_input(n):
    """Raise TypeError for non-integers and ValueError for negative n."""
    if not isinstance(n, int):
        raise TypeError(f"n must be an integer, got {type(n).__name__}")
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")


def get_memory_usage():
    """Get current memory usage in MB."""
    if HAS_PSUTIL:
        return psutil.Process().memory_info().rss / 1024 / 1024
    return None


def measure_memory(func, *args, **kwargs):
    """Call func and return (result, memory_before_mb, memory_used_mb)."""
    if not HAS_PSUTIL:
        return func(*args, **kwargs), None, None

    gc.collect()
    mem_before = get_memory_usage()

    result = func(*args, **kwargs)

    gc.collect()
    mem_after = get_memory_usage()

    mem_used = max(0, mem_after - mem_before)
    return result, mem_before, mem_used


def fib_fast_doubling_iter(n):
    """Return the n-th Fibonacci number via iterative fast doubling."""
    validate_fibonacci_input(n)
    if n == 0:
        return 0
    a, b = 0, 1
    for bit in bin(n)[2:]:
        a2 = a * a
        b2 = b * b
        c = a * ((b << 1) - a)
        d = a2 + b2
        if bit == "0":
            a, b = c, d
        else:
            a, b = d, c + d
    return a


def fib_lucas_method(n):
    """Return the n-th Fibonacci number via Lucas sequences."""
    validate_fibonacci_input(n)

    def _fib_lucas(k):
        if k == 0:
            return (0, 2)
        f, l = _fib_lucas(k >> 1)
        f_2n = f * l
        l_2n = (l * l) - (2 if (k >> 1) % 2 == 0 else -2)
        if k & 1:
            return (f_2n + l_2n) >> 1, (5 * f_2n + l_2n) >> 1
        return f_2n, l_2n

    return _fib_lucas(n)[0]


def fib_matrix_exponentiation(n):
    """Return the n-th Fibonacci number via matrix exponentiation."""
    validate_fibonacci_input(n)

    def mul_2x2(A, B):
        return [
            [
                A[0][0] * B[0][0] + A[0][1] * B[1][0],
                A[0][0] * B[0][1] + A[0][1] * B[1][1],
            ],
            [
                A[1][0] * B[0][0] + A[1][1] * B[1][0],
                A[1][0] * B[0][1] + A[1][1] * B[1][1],
            ],
        ]

    def power(A, p):
        res = [[1, 0], [0, 1]]
        while p > 0:
            if p & 1:
                res = mul_2x2(res, A)
            A = mul_2x2(A, A)
            p >>= 1
        return res

    if n == 0:
        return 0
    return power([[1, 1], [1, 0]], n - 1)[0][0]


def fib_optimized_doubling(n):
    """Return (F(n), F(n+1)) via recursive fast doubling."""
    validate_fibonacci_input(n)

    with temporary_recursion_limit(n.bit_length() + 50):

        def _fib_pair(k):
            if k == 0:
                return (0, 1)
            a, b = _fib_pair(k >> 1)
            c = a * ((b << 1) - a)
            d = a * a + b * b
            if k & 1:
                return (d, c + d)
            return (c, d)

        return _fib_pair(n)


def fib_fast_doubling_refined(n):
    """Return the n-th Fibonacci number via iterative fast doubling."""
    validate_fibonacci_input(n)
    if n == 0:
        return 0
    if n == 1:
        return 1

    bin_n = bin(n)[3:]
    a, b = 1, 1

    for bit in bin_n:
        c = a * a + b * b
        d = a * ((b << 1) - a)

        if bit == "0":
            a, b = d, c
        else:
            a, b = c, d + c

    return a


def fibonacci_internet(n: int) -> int:
    """Return the n-th Fibonacci number via recursive fast doubling."""
    validate_fibonacci_input(n)

    def fib_pair(k: int) -> tuple[int, int]:
        if k <= 1:
            return (k, 1)
        fh, fh1 = fib_pair(k >> 1)
        fk = fh * ((fh1 << 1) - fh)
        fk1 = fh1**2 + fh**2
        if k & 1:
            fk, fk1 = fk1, fk + fk1
        return fk, fk1

    return fib_pair(n)[0]


def field_ext(n: int) -> int:
    """Return the n-th Fibonacci number via arithmetic in Q(sqrt(5))."""
    validate_fibonacci_input(n)
    if n <= 1:
        return n

    # (a, b) represents a + b*sqrt(5)
    sa, sb = (1, 1)
    a, b = (1, 1)

    n -= 1
    while n:
        if n & 1:
            a, b = (
                (a * sa + 5 * b * sb) >> 1,
                (a * sb + b * sa) >> 1,
            )
        sa, sb = (
            (sa**2 + 5 * sb**2) >> 1,
            sa * sb,
        )
        n >>= 1
    return b


def fib_numpy_power(n):
    """Return the n-th Fibonacci number via NumPy matrix exponentiation."""
    validate_fibonacci_input(n)
    if n == 0:
        return 0

    # Object dtype keeps arbitrary-precision integers.
    base = np.array([[1, 1], [1, 0]], dtype=object)

    def power(a, p):
        res = np.eye(2, dtype=object)
        while p > 0:
            if p & 1:
                res = np.dot(res, a)
            a = np.dot(a, a)
            p >>= 1
        return res

    final_matrix = power(base, n - 1)
    return final_matrix[0][0]


def fib_squaring_optimized(n):
    """Return the n-th Fibonacci number via bitwise fast doubling."""
    validate_fibonacci_input(n)
    if n == 0:
        return 0

    a, b = 0, 1
    for bit in bin(n)[2:]:
        a2 = a * a
        b2 = b * b
        f2k = a * ((b << 1) - a)
        f2k1 = a2 + b2

        if bit == "0":
            a, b = f2k, f2k1
        else:
            a, b = f2k1, f2k + f2k1
    return a


def fib_karatsuba_optimized(n):
    """Return the n-th Fibonacci number by scanning bits of n from the top."""
    validate_fibonacci_input(n)
    if n == 0:
        return 0
    if n == 1:
        return 1

    bits = n.bit_length()
    a, b = 0, 1

    for i in range(bits - 1, -1, -1):
        a2 = a * a
        b2 = b * b
        c = a * ((b << 1) - a)
        d = a2 + b2

        if (n >> i) & 1:
            a, b = d, c + d
        else:
            a, b = c, d
    return a


def fib_divided_lucas(n):
    """Return the n-th Fibonacci number using Lucas numbers."""
    validate_fibonacci_input(n)
    if n == 0:
        return 0
    if n == 1:
        return 1

    l_k, l_k1 = 1, 3
    k_is_odd = True
    bin_n = bin(n)[3:]

    for bit in bin_n:
        term = 2 if k_is_odd else -2
        l_2k = l_k * l_k + term
        l_2k1 = l_k * l_k1 + (term // 2)

        if bit == "0":
            l_k, l_k1 = l_2k, l_2k1
            k_is_odd = False
        else:
            l_k, l_k1 = l_2k1, l_2k + l_2k1
            k_is_odd = True

    # F_n = (2*L_{n+1} - L_n) / 5
    return ((l_k1 << 1) - l_k) // 5


def benchmark(n):
    """Benchmark all Fibonacci methods on a single value of n."""
    print(f"--- Global Benchmark F({n:,}) ---")

    methods = [
        ("gmpy2 (FFT/C-Level)", lambda n: gmpy2.fib(n) if HAS_GMPY2 else None),
        ("Lucas Method", fib_lucas_method),
        ("Fast Doubling (Iter)", fib_fast_doubling_iter),
        ("Fast Doubling (Recur)", lambda n: fib_optimized_doubling(n)[0]),
        ("Matrix Exponentiation", fib_matrix_exponentiation),
        ("Refined Fast Doubling", fib_fast_doubling_refined),
        ("Internet Recursive", fibonacci_internet),
        ("Field Extension", field_ext),
        ("NumPy Matrix", fib_numpy_power),
        ("Squaring Optimized", fib_squaring_optimized),
        ("Karatsuba Optimized", fib_karatsuba_optimized),
        ("Divided Lucas", fib_divided_lucas),
    ]

    results = {}
    reference_result = None

    for name, func in methods:
        if not HAS_GMPY2 and name == "gmpy2 (FFT/C-Level)":
            continue

        if n > 10000000 and ("Matrix" in name):
            print(f"{name}: SKIPPED (too large for this method)")
            continue

        try:
            if n < 1000:
                num_runs = 10
            elif n < 10000:
                num_runs = 5
            elif n < 100000:
                num_runs = 3
            else:
                num_runs = 1

            times = []
            mem_used_values = []
            res = None

            for _ in range(num_runs):
                start = time.perf_counter()
                res, _, mem_used = measure_memory(func, n)
                elapsed = time.perf_counter() - start
                times.append(elapsed)
                mem_used_values.append(mem_used)

            elapsed = statistics.median(times)
            mem_used = (
                statistics.median([m for m in mem_used_values if m is not None])
                if mem_used_values
                else None
            )

            results[name] = {"time": elapsed, "memory": mem_used, "result": res}

            if reference_result is None and res is not None:
                reference_result = res

            if (
                res is not None
                and reference_result is not None
                and res != reference_result
            ):
                print(
                    f"{name:30} {elapsed:.6f}s | {mem_used:.2f} MB | WARNING: WRONG RESULT!"
                )
            elif mem_used is not None:
                print(f"{name:30} {elapsed:.6f}s | {mem_used:.2f} MB")
            else:
                print(f"{name:30} {elapsed:.6f}s")
        except Exception as e:
            print(f"{name:30} ERROR: {type(e).__name__}: {e}")
            results[name] = {"time": None, "memory": None, "result": None}

    try:
        if reference_result is not None:
            digits = int(reference_result.bit_length() * 0.30102999566) + 1
            print(f"\nResult contains approx {digits:,} digits.")
    except Exception:
        pass

    return results


def benchmark_scaling(test_values=None):
    """Benchmark every method across n values for scaling graphs."""
    if test_values is None:
        test_values = [100, 1000, 10000, 100000, 1000000, 5000000]

    methods = [
        ("Lucas Method", fib_lucas_method),
        ("Fast Doubling (Iter)", fib_fast_doubling_iter),
        ("Fast Doubling (Recur)", lambda n: fib_optimized_doubling(n)[0]),
        ("Refined Fast Doubling", fib_fast_doubling_refined),
        ("Internet Recursive", fibonacci_internet),
        ("Field Extension", field_ext),
        ("Squaring Optimized", fib_squaring_optimized),
        ("Karatsuba Optimized", fib_karatsuba_optimized),
        ("Divided Lucas", fib_divided_lucas),
    ]

    if HAS_GMPY2:
        methods.insert(0, ("gmpy2 (FFT/C-Level)", lambda n: gmpy2.fib(n)))

    scaling_data_time = {name: [] for name, _ in methods}
    scaling_data_memory = {name: [] for name, _ in methods}

    print("--- Scaling Benchmark ---")
    for n in test_values:
        print(f"\nTesting n={n:,}")
        for name, func in methods:
            try:
                start = time.time()
                _, _, mem_used = measure_memory(func, n)
                elapsed = time.time() - start
                scaling_data_time[name].append(elapsed)
                scaling_data_memory[name].append(mem_used)
                if mem_used is not None:
                    print(f"  {name:30} {elapsed:.6f}s | {mem_used:.2f} MB")
                else:
                    print(f"  {name:30} {elapsed:.6f}s")
            except Exception:
                print(f"  {name:30} ERROR")
                scaling_data_time[name].append(None)
                scaling_data_memory[name].append(None)

    return (
        test_values,
        scaling_data_time,
        scaling_data_memory,
        [name for name, _ in methods],
    )


def plot_single_benchmark(results):
    """Plot bar chart for single benchmark run."""
    names = []
    times = []
    memories = []

    for name, data in results.items():
        if isinstance(data, dict):
            if data["time"] is not None:
                names.append(name)
                times.append(data["time"])
                memories.append(data["memory"])
        elif data is not None:
            # Older result format stored just the elapsed time.
            names.append(name)
            times.append(data)
            memories.append(None)

    if not times:
        print("No valid data to plot")
        return

    fig, ax1 = plt.subplots(figsize=(14, 6))
    bars = ax1.bar(
        range(len(names)),
        times,
        color="steelblue",
        edgecolor="navy",
        alpha=0.7,
        label="Time",
    )

    min_idx = times.index(min(times))
    bars[min_idx].set_color("green")
    bars[min_idx].set_alpha(0.8)

    ax1.set_xlabel("Method", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Time (seconds)", fontsize=12, fontweight="bold")
    ax1.set_title(
        "Fibonacci Computation Time & Memory Comparison (Single n)",
        fontsize=14,
        fontweight="bold",
    )
    ax1.set_xticks(range(len(names)))
    ax1.set_xticklabels(names, rotation=45, ha="right")
    ax1.grid(axis="y", alpha=0.3)

    for bar, time_val in zip(bars, times):
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{time_val:.4f}s",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    if any(m is not None for m in memories):
        ax2 = ax1.twinx()
        ax2.set_ylabel("Memory (MB)", fontsize=12, fontweight="bold", color="orange")
        ax2.tick_params(axis="y", labelcolor="orange")

    plt.tight_layout()
    plt.savefig("benchmark_single.png", dpi=300, bbox_inches="tight")
    print("Saved: benchmark_single.png")
    plt.show()


def plot_scaling_benchmark(
    test_values, scaling_data_time, scaling_data_memory, method_names
):
    """Plot line chart showing how each method scales with n."""
    plt.figure(figsize=(14, 8))

    colors = plt.cm.tab20(np.linspace(0, 1, len(method_names)))

    for (name, times), color in zip(scaling_data_time.items(), colors):
        valid_indices = [i for i, t in enumerate(times) if t is not None]
        valid_x = [test_values[i] for i in valid_indices]
        valid_y = [times[i] for i in valid_indices]

        if valid_y:
            plt.plot(
                valid_x,
                valid_y,
                marker="o",
                label=name,
                linewidth=2.5,
                markersize=8,
                color=color,
            )

    plt.xlabel("n (input value)", fontsize=12, fontweight="bold")
    plt.ylabel("Time (seconds)", fontsize=12, fontweight="bold")
    plt.title(
        "Fibonacci Computation: Scaling Comparison", fontsize=14, fontweight="bold"
    )
    plt.xscale("log")
    plt.yscale("log")
    plt.grid(True, alpha=0.3, which="both")
    plt.legend(loc="best", fontsize=10, framealpha=0.9)

    plt.tight_layout()
    plt.savefig("benchmark_scaling.png", dpi=300, bbox_inches="tight")
    print("Saved: benchmark_scaling.png")
    plt.show()


def plot_method_comparison(test_values, scaling_data_time, scaling_data_memory):
    """Create subplots for each method showing performance across n values."""
    method_names = list(scaling_data_time)
    n_methods = len(method_names)

    cols = 3
    rows = (n_methods + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    axes = axes.flatten()

    for idx, name in enumerate(method_names):
        ax = axes[idx]
        times = scaling_data_time[name]

        valid_indices = [i for i, t in enumerate(times) if t is not None]
        valid_x = [test_values[i] for i in valid_indices]
        valid_y = [times[i] for i in valid_indices]

        if valid_y:
            ax.plot(
                valid_x,
                valid_y,
                marker="s",
                linewidth=2.5,
                markersize=8,
                color="crimson",
            )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, alpha=0.3, which="both")
            ax.set_xlabel("n", fontsize=10)
            ax.set_ylabel("Time (seconds)", fontsize=10)
            ax.set_title(name, fontsize=11, fontweight="bold")

    for idx in range(n_methods, len(axes)):
        fig.delaxes(axes[idx])

    plt.tight_layout()
    plt.savefig("benchmark_methods.png", dpi=300, bbox_inches="tight")
    print("Saved: benchmark_methods.png")
    plt.show()


def export_results_to_csv(
    results,
    scaling_values,
    scaling_data_time,
    scaling_data_memory,
    method_names,
    n_single,
):
    """Write single and scaling benchmark results to a timestamped CSV file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"fibonacci_benchmark_{timestamp}.csv"

    with open(filename, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)

        writer.writerow(["Fibonacci Benchmark Results"])
        writer.writerow(["Timestamp", timestamp])
        writer.writerow(["Single n Value", n_single])
        writer.writerow([])

        writer.writerow(["Single Benchmark Results (n=" + str(n_single) + ")"])
        writer.writerow(["Method", "Time (s)", "Memory (MB)"])
        for name, data in results.items():
            if isinstance(data, dict):
                if data["time"] is not None:
                    time_val = f"{data['time']:.6f}"
                else:
                    time_val = "ERROR"

                if data["memory"] is not None:
                    mem_val = f"{max(0, data['memory']):.2f}"
                else:
                    mem_val = "N/A"

                writer.writerow([name, time_val, mem_val])
            else:
                writer.writerow([name, "ERROR", "N/A"])

        writer.writerow([])

        writer.writerow(["Scaling Benchmark Results"])
        writer.writerow(["n Value"] + method_names)

        for i, n_val in enumerate(scaling_values):
            row = [n_val]
            for method_name in method_names:
                time_val = scaling_data_time[method_name][i]
                if time_val is not None:
                    row.append(f"{time_val:.6f}")
                else:
                    row.append("ERROR")
            writer.writerow(row)

        writer.writerow([])

        writer.writerow(["Memory Usage Across Scaling"])
        writer.writerow(["n Value"] + method_names)

        for i, n_val in enumerate(scaling_values):
            row = [n_val]
            for method_name in method_names:
                mem_val = scaling_data_memory[method_name][i]
                if mem_val is not None:
                    row.append(f"{max(0, mem_val):.2f}")
                else:
                    row.append("N/A")
            writer.writerow(row)

    print(f"Results exported to: {filename}")
    return filename


def recommend_algorithm(n, results):
    """Recommend the best algorithm for a given n value."""
    print("\n" + "=" * 60)
    print("ALGORITHM RECOMMENDATION")
    print("=" * 60)

    valid_results = {}
    for name, data in results.items():
        if isinstance(data, dict):
            if data["time"] is not None:
                valid_results[name] = data["time"]
        elif data is not None:
            valid_results[name] = data

    if not valid_results:
        print("No valid results for recommendation.")
        return None

    fastest = min(valid_results, key=valid_results.get)
    fastest_time = valid_results[fastest]

    memory_results = {}
    for name, data in results.items():
        if isinstance(data, dict):
            if data["memory"] is not None and data["memory"] > 0:
                memory_results[name] = data["memory"]

    most_efficient = (
        min(memory_results, key=memory_results.get) if memory_results else "Unknown"
    )

    print(f"\nFor n = {n:,}:")
    print(f"  Fastest Algorithm: {fastest}")
    print(f"  Time: {fastest_time:.6f}s")
    print(f"  Most Memory Efficient: {most_efficient}")

    print("\nGeneral Recommendations:")
    if n < 1000:
        print("  - For small n: Any method works well, choose based on clarity")
    elif n < 100000:
        print("  - For medium n (1K-100K): Fast Doubling methods are recommended")
    elif n < 1000000:
        print("  - For large n (100K-1M): Lucas Method or Fast Doubling (Iterative)")
    else:
        print(
            "  - For very large n (>1M): Use gmpy2 if available, otherwise Lucas Method"
        )

    print("\n" + "=" * 60)
    return fastest


def generate_all_benchmarks(n_single=10000000, scaling_values=None):
    """Run all benchmarking and generate all plots."""
    print("=" * 60)
    print("STARTING COMPREHENSIVE BENCHMARK")
    print("=" * 60)

    if HAS_PSUTIL:
        print("Memory tracking: ENABLED")
    else:
        print("Memory tracking: DISABLED (install psutil for memory profiling)")

    print("\n1. Single Value Benchmark")
    print("-" * 60)
    results = benchmark(n_single)
    plot_single_benchmark(results)

    print("\n2. Scaling Benchmark")
    print("-" * 60)
    if scaling_values is None:
        scaling_values = [100, 1000, 10000, 100000, 1000000, 5000000]
    test_values, scaling_data_time, scaling_data_memory, method_names = (
        benchmark_scaling(scaling_values)
    )
    plot_scaling_benchmark(
        test_values, scaling_data_time, scaling_data_memory, method_names
    )
    plot_method_comparison(test_values, scaling_data_time, scaling_data_memory)

    print("\n3. Exporting Results")
    print("-" * 60)
    export_results_to_csv(
        results,
        test_values,
        scaling_data_time,
        scaling_data_memory,
        method_names,
        n_single,
    )

    recommend_algorithm(n_single, results)

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETE - Check PNG files and CSV for results")
    print("=" * 60)


if __name__ == "__main__":
    generate_all_benchmarks(n_single=50_000_000, scaling_values=[1])
