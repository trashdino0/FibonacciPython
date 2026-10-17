import csv
import sys
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np

try:
    import psutil

    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

# Attempt to load gmpy2 (The FFT-powered King)
try:
    import gmpy2

    HAS_GMPY2 = True
except ImportError:
    HAS_GMPY2 = False

# Increase recursion depth for the recursive doubling method
sys.setrecursionlimit(50000)


# Memory tracking utility
def get_memory_usage():
    """Get current memory usage in MB."""
    if HAS_PSUTIL:
        return psutil.Process().memory_info().rss / 1024 / 1024
    return None


def measure_memory(func, *args, **kwargs):
    """Measure memory usage of a function call."""
    if not HAS_PSUTIL:
        return func(*args, **kwargs), None, None

    mem_before = get_memory_usage()
    result = func(*args, **kwargs)
    mem_after = get_memory_usage()
    mem_used = mem_after - mem_before
    return result, mem_before, mem_used


# 1. FAST DOUBLING (Iterative)
def fib_fast_doubling_iter(n):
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


# 2. LUCAS METHOD (The current Pure-Python speed leader)
def fib_lucas_method(n):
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


# 3. MATRIX EXPONENTIATION
def fib_matrix_exponentiation(n):
    def mul(A, B):
        C = [[0, 0], [0, 0]]
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    C[i][j] += A[i][k] * B[k][j]
        return C

    def power(A, p):
        res = [[1, 0], [0, 1]]
        while p > 0:
            if p & 1:
                res = mul(res, A)
            A = mul(A, A)
            p >>= 1
        return res

    if n == 0:
        return 0
    return power([[1, 1], [1, 0]], n - 1)[0][0]


# 4. OPTIMIZED RECURSIVE DOUBLING
def fib_optimized_doubling(n):
    if n == 0:
        return (0, 1)
    a, b = fib_optimized_doubling(n >> 1)
    c = a * ((b << 1) - a)
    d = a * a + b * b
    if n & 1:
        return (d, c + d)
    return (c, d)


def fib_fast_doubling_refined(n):
    """
    Optimized version of your logic:
    1. Uses bit-length iteration instead of recursion (faster).
    2. Caches products to minimize big-int multiplications.
    """
    if n == 0:
        return 0
    if n == 1:
        return 1

    # Get binary representation, skipping the first '1'
    # Example: n=10 is '1010', we process '010'
    bin_n = bin(n)[3:]

    # Start at F(1)=1, F(2)=1
    a, b = 1, 1

    for bit in bin_n:
        # Standard Fast Doubling Identities
        a2 = a * a
        b2 = b * b

        # F(2k-1) = a^2 + b^2
        # F(2k)   = a * (2*b - a)
        # Note: We track (F_k, F_{k+1}) or (F_{k-1}, F_k)

        c = a2 + b2  # F(2k-1)
        d = a * ((b << 1) - a)  # F(2k)

        if bit == "0":
            # k becomes 2k-1
            a, b = c, d
        else:
            # k becomes 2k
            # F(2k) = d, F(2k+1) = c + d
            a, b = d, c + d

    return a


def fibonacci_internet(n: int) -> int:
    def fib_pair(k: int) -> tuple[int, int]:
        """returns F(k), F(k+1)"""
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
    if n <= 1:
        return n

    # (a, b) ~~ a + b\sqrt{5}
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
    """
    Uses NumPy to handle the matrix exponentiation.
    Note: For n=10M, this will hit a precision limit with standard floats.
    We use object dtype to force it to use Python's big ints.
    """
    if n == 0:
        return 0
    # Use object dtype to allow for arbitrary precision integers
    res = np.array([[1, 1], [1, 0]], dtype=object)

    def power(a, p):
        res = np.eye(2, dtype=object)
        while p > 0:
            if p & 1:
                res = np.dot(res, a)
            a = np.dot(a, a)
            p >>= 1
        return res

    final_matrix = power(res, n - 1)
    return final_matrix[0][0]


def fib_squaring_optimized(n):
    if n == 0:
        return 0
    # a = F(k), b = F(k+1)
    a, b = 0, 1
    for bit in bin(n)[2:]:
        # Use identities:
        # F(2k) = a * (2b - a)
        # F(2k+1) = a^2 + b^2

        # This specific order minimizes temporary variable creation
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
    if n == 0:
        return 0
    if n == 1:
        return 1

    # We pre-calculate the bit-length to avoid repeated bin() calls
    bits = n.bit_length()
    a, b = 0, 1

    for i in range(bits - 1, -1, -1):
        # F(2k) = a * (2b - a)
        # F(2k+1) = a^2 + b^2
        # Optimization: We compute a^2 and b^2 only once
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
    if n == 0:
        return 0
    if n == 1:
        return 1

    # L(0) = 2, L(1) = 1
    l_k, l_k1 = 2, 1

    # Scan bits from MSB to LSB
    # Identity:
    # L(2k)   = L(k)^2 - 2*(-1)^k
    # L(2k+1) = (5*F(2k) + L(2k)) / 2 --- Too complex.
    # Better: L(2k+1) = L(k)*L(k+1) - (-1)^k

    bin_n = bin(n)[2:]
    for i, bit in enumerate(bin_n):
        if i == 0:
            continue  # Skip first bit (already at L_1)

        # We are at index k, moving to 2k
        sign = 2 if (i % 2 == 0) else -2

        # Save l_k * l_k1 for L(2k+1)
        lk_sq = l_k * l_k
        lk_lk1 = l_k * l_k1

        l_2k = lk_sq - sign
        l_2k1 = lk_lk1 - (sign >> 1)  # This is (-1)^k

        if bit == "0":
            l_k, l_k1 = l_2k, l_2k1
        else:
            # Move from 2k, 2k+1 to 2k+1, 2k+2
            # L(2k+2) = L(2k+1) + L(2k)
            l_k, l_k1 = l_2k1, l_2k + l_2k1

    # Bridge to Fibonacci: F_n = (2*L_{n+1} - L_n) / 5
    return ((l_k1 << 1) - l_k) // 5


def benchmark(n):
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
    for name, func in methods:
        # Skip gmpy2 if not available
        if not HAS_GMPY2 and name == "gmpy2 (FFT/C-Level)":
            continue

        # Skip matrix methods for very large n
        if n > 10000000 and ("Matrix" in name):
            print(f"{name}: SKIPPED (too large for this method)")
            continue

        try:
            start = time.time()
            res, mem_before, mem_used = measure_memory(func, n)
            elapsed = time.time() - start
            results[name] = {"time": elapsed, "memory": mem_used}
            if mem_used is not None:
                print(f"{name:30} {elapsed:.6f}s | {mem_used:.2f} MB")
            else:
                print(f"{name:30} {elapsed:.6f}s")
        except Exception as e:
            print(f"{name:30} ERROR: {e}")
            results[name] = {"time": None, "memory": None}

    # Calculate and display result info
    try:
        res = fib_fast_doubling_iter(n)
        digits = int(res.bit_length() * 0.30102999566) + 1
        print(f"\nResult contains approx {digits:,} digits.")
    except:
        pass

    return results


def benchmark_scaling(test_values=None):
    """
    Benchmark multiple methods across different values of n.
    Returns data suitable for graphing scaling behavior.
    """
    if test_values is None:
        # Test at increasingly larger values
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
                _, mem_before, mem_used = measure_memory(func, n)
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
        else:
            # Fallback for old format
            if data is not None:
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

    # Color the fastest bar differently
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

    # Add value labels on bars
    for i, (bar, time_val) in enumerate(zip(bars, times)):
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{time_val:.4f}s",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # Add memory usage on secondary axis if available
    if any(m is not None for m in memories):
        ax2 = ax1.twinx()
        valid_mem = [m if m is not None else 0 for m in memories]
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
        # Filter out None values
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
    method_names = [name for name in scaling_data_time.keys()]
    n_methods = len(method_names)

    # Calculate grid layout
    cols = 3
    rows = (n_methods + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    axes = axes.flatten()  # Flatten to 1D for easy indexing

    for idx, name in enumerate(method_names):
        ax = axes[idx]
        times = scaling_data_time[name]

        # Filter out None values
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

    # Remove extra subplots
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
    """Export benchmark results to CSV file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"fibonacci_benchmark_{timestamp}.csv"

    with open(filename, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)

        # Header
        writer.writerow(["Fibonacci Benchmark Results"])
        writer.writerow(["Timestamp", timestamp])
        writer.writerow(["Single n Value", n_single])
        writer.writerow([])

        # Single benchmark results
        writer.writerow(["Single Benchmark Results (n=" + str(n_single) + ")"])
        writer.writerow(["Method", "Time (s)", "Memory (MB)"])
        for name, data in results.items():
            if isinstance(data, dict):
                time_val = data["time"] if data["time"] is not None else "ERROR"
                mem_val = data["memory"] if data["memory"] is not None else "N/A"
                writer.writerow([name, time_val, mem_val])
            else:
                writer.writerow([name, data, "N/A"])

        writer.writerow([])

        # Scaling results
        writer.writerow(["Scaling Benchmark Results"])
        writer.writerow(["n Value"] + method_names)

        for i, n_val in enumerate(scaling_values):
            row = [n_val]
            for method_name in method_names:
                time_val = scaling_data_time[method_name][i]
                row.append(time_val if time_val is not None else "ERROR")
            writer.writerow(row)

        writer.writerow([])

        # Memory scaling results
        writer.writerow(["Memory Usage Across Scaling"])
        writer.writerow(["n Value"] + method_names)

        for i, n_val in enumerate(scaling_values):
            row = [n_val]
            for method_name in method_names:
                mem_val = scaling_data_memory[method_name][i]
                row.append(mem_val if mem_val is not None else "N/A")
            writer.writerow(row)

    print(f"Results exported to: {filename}")
    return filename


def recommend_algorithm(n, results):
    """Recommend the best algorithm for a given n value."""
    print("\n" + "=" * 60)
    print("ALGORITHM RECOMMENDATION")
    print("=" * 60)

    # Extract valid times
    valid_results = {}
    for name, data in results.items():
        if isinstance(data, dict):
            if data["time"] is not None:
                valid_results[name] = data["time"]
        else:
            if data is not None:
                valid_results[name] = data

    if not valid_results:
        print("No valid results for recommendation.")
        return None

    # Find fastest
    fastest = min(valid_results, key=valid_results.get)
    fastest_time = valid_results[fastest]

    # Find most memory efficient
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

    # General recommendations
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

    # Single benchmark
    print("\n1. Single Value Benchmark")
    print("-" * 60)
    results = benchmark(n_single)
    plot_single_benchmark(results)

    # Scaling benchmark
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

    # Export results to CSV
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

    # Recommend algorithm
    recommend_algorithm(n_single, results)

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETE - Check PNG files and CSV for results")
    print("=" * 60)


if __name__ == "__main__":
    # Run comprehensive benchmarks with graphs
    generate_all_benchmarks(
        n_single=10000000, scaling_values=[100, 1000, 10000, 100000, 1000000, 5000000]
    )
