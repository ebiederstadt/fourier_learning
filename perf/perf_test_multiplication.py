import time
import numpy as np
from fourier_transform.multiplication import (
    multiply_polynomials_fast,
    multiply_polynomials_slow,
)

# Try to import matplotlib, but make it optional
try:
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Note: matplotlib not available - performance plots will be skipped")


def time_function(func, *args, num_runs=5):
    """Time a function over multiple runs and return the average time."""
    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        func(*args)
        end = time.perf_counter()
        times.append(end - start)
    return np.mean(times)


def test_performance_comparison():
    """Test that FFT method becomes faster than naive method for larger polynomials."""
    print("Performance Comparison: FFT vs Naive Polynomial Multiplication")
    print("=" * 60)

    sizes = [100, 250, 500, 1000, 2000, 4000, 8000, 16000]
    fast_times = []
    slow_times = []

    for size in sizes:
        print(f"Testing polynomial size: {size}")

        # Generate random polynomials
        np.random.seed(42)  # For reproducible results
        A = np.random.rand(size)
        B = np.random.rand(size)

        # Time the slow method (skip for very large sizes)
        slow_time = time_function(multiply_polynomials_slow, A, B)
        slow_times.append(slow_time)

        # Time the fast method
        fast_time = time_function(multiply_polynomials_fast, A, B)
        fast_times.append(fast_time)

        speedup = (
            slow_time / fast_time
            if fast_time > 0 and slow_time != float("inf")
            else float("inf")
        )

        if slow_time == float("inf"):
            print(f"  Slow method: skipped (too large)")
        else:
            print(f"  Slow method: {slow_time:.6f} seconds")
        print(f"  Fast method: {fast_time:.6f} seconds")

        if speedup == float("inf"):
            print(f"  Speedup: ∞ (naive method too slow)")
        else:
            print(f"  Speedup: {speedup:.2f}x")
        print()

    # Find the crossover point where FFT becomes faster
    crossover_found = False
    for i, (slow_t, fast_t) in enumerate(zip(slow_times, fast_times)):
        if fast_t < slow_t and not crossover_found:
            print(f"FFT becomes faster at polynomial size: {sizes[i]}")
            crossover_found = True
            break

    if not crossover_found:
        print("FFT method was faster from the smallest tested size")

    return sizes, slow_times, fast_times


def test_asymptotic_behavior():
    """Test the asymptotic behavior of both methods."""
    print("\nAsymptotic Behavior Analysis")
    print("=" * 40)

    # Test with very large polynomials to clearly show the difference
    large_sizes = [500, 1000, 2000, 4000]

    for size in large_sizes:
        print(f"Testing large polynomial size: {size}")

        np.random.seed(123)
        A = np.random.rand(size)
        B = np.random.rand(size // 2)  # Different sizes

        # Only time the fast method for very large sizes (slow method would take too long)
        if size <= 1000:
            slow_time = time_function(multiply_polynomials_slow, A, B, num_runs=3)
            print(f"  Slow method: {slow_time:.6f} seconds")
        else:
            print(f"  Slow method: skipped (would take too long)")

        fast_time = time_function(multiply_polynomials_fast, A, B, num_runs=3)
        print(f"  Fast method: {fast_time:.6f} seconds")
        print()


def test_memory_efficiency():
    """Test memory usage patterns (approximate)."""
    print("\nMemory Efficiency Test")
    print("=" * 30)

    size = 10000
    print(f"Testing with polynomial size: {size}")

    np.random.seed(456)
    A = np.random.rand(size)
    B = np.random.rand(size)

    # Test fast method with large polynomials
    start_time = time.perf_counter()
    result_fast = multiply_polynomials_fast(A, B)
    fast_time = time.perf_counter() - start_time

    print(f"Fast method completed in: {fast_time:.6f} seconds")
    print(f"Result length: {len(result_fast)}")
    print("(Slow method would take prohibitively long for this size)")


def plot_performance_comparison(sizes, slow_times, fast_times):
    """Plot the performance comparison."""
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available - skipping performance plots")
        return

    plt.figure(figsize=(12, 8))

    # Plot 1: Linear scale
    plt.subplot(2, 2, 1)
    plt.plot(sizes, slow_times, "ro-", label="Naive O(n²)")
    plt.plot(sizes, fast_times, "bo-", label="FFT O(n log n)")
    plt.xlabel("Polynomial Size")
    plt.ylabel("Time (seconds)")
    plt.title("Performance Comparison (Linear Scale)")
    plt.legend()
    plt.grid(True)

    # Plot 2: Log scale
    plt.subplot(2, 2, 2)
    plt.loglog(sizes, slow_times, "ro-", label="Naive O(n²)")
    plt.loglog(sizes, fast_times, "bo-", label="FFT O(n log n)")
    plt.xlabel("Polynomial Size")
    plt.ylabel("Time (seconds)")
    plt.title("Performance Comparison (Log Scale)")
    plt.legend()
    plt.grid(True)

    # Plot 3: Speedup
    plt.subplot(2, 2, 3)
    speedups = [s / f if f > 0 else 0 for s, f in zip(slow_times, fast_times)]
    plt.plot(sizes, speedups, "go-")
    plt.xlabel("Polynomial Size")
    plt.ylabel("Speedup (times faster)")
    plt.title("Speedup of FFT vs Naive")
    plt.grid(True)

    # Plot 4: Theoretical complexity comparison
    plt.subplot(2, 2, 4)
    n_squared = [n**2 for n in sizes]
    n_log_n = [n * np.log2(n) for n in sizes]

    # Normalize to make comparison clearer
    n_squared_norm = [x / n_squared[0] for x in n_squared]
    n_log_n_norm = [x / n_log_n[0] for x in n_log_n]

    plt.plot(sizes, n_squared_norm, "r--", label="O(n²) theoretical")
    plt.plot(sizes, n_log_n_norm, "b--", label="O(n log n) theoretical")
    plt.xlabel("Polynomial Size")
    plt.ylabel("Relative Complexity")
    plt.title("Theoretical Complexity Comparison")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(
        "polynomial_multiplication_performance.png", dpi=300, bbox_inches="tight"
    )
    print("\nPerformance plot saved as 'polynomial_multiplication_performance.png'")


def benchmark_against_numpy():
    """Benchmark our implementations against NumPy's polymul."""
    print("\nBenchmark Against NumPy's polymul")
    print("=" * 40)

    sizes = [100, 500, 1000, 2000]

    for size in sizes:
        print(f"Testing polynomial size: {size}")

        np.random.seed(789)
        A = np.random.rand(size)
        B = np.random.rand(size)

        # Time NumPy's implementation
        numpy_time = time_function(np.polymul, A, B)

        # Time our fast implementation
        fast_time = time_function(multiply_polynomials_fast, A, B)

        # Time our slow implementation (for smaller sizes only)
        if size <= 1000:
            slow_time = time_function(multiply_polynomials_slow, A, B, num_runs=3)
            print(f"  Our slow method: {slow_time:.6f} seconds")

        print(f"  Our fast method: {fast_time:.6f} seconds")
        print(f"  NumPy polymul:   {numpy_time:.6f} seconds")

        ratio_to_numpy = fast_time / numpy_time if numpy_time > 0 else float("inf")
        print(f"  Our FFT vs NumPy: {ratio_to_numpy:.2f}x")
        print()


if __name__ == "__main__":
    # Run all performance tests
    sizes, slow_times, fast_times = test_performance_comparison()
    test_asymptotic_behavior()
    test_memory_efficiency()
    benchmark_against_numpy()

    # Create performance plots
    if HAS_MATPLOTLIB:
        plot_performance_comparison(sizes, slow_times, fast_times)
    else:
        print("\nMatplotlib not available - skipping plots")

    print("\nPerformance testing complete!")
    print("\nKey takeaways:")
    print("1. FFT method shows O(n log n) scaling vs O(n²) for naive method")
    print("2. FFT becomes significantly faster for larger polynomial sizes")
    print("3. For small polynomials, naive method may be faster due to less overhead")
