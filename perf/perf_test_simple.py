import time
import numpy as np

from fourier_transform.multiplication import (
    multiply_polynomials_fast,
    multiply_polynomials_slow,
)


def time_function(func, *args, num_runs=3):
    """Time a function over multiple runs and return the average time."""
    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        result = func(*args)
        end = time.perf_counter()
        times.append(end - start)
    return np.mean(times)


def test_performance_scaling():
    """Test performance scaling to demonstrate FFT advantage."""
    print("Performance Scaling Test: FFT vs Naive Method")
    print("=" * 50)

    sizes = [100, 250, 500, 1000, 2000, 4000]

    print(f"{'Size':<6} {'Naive (s)':<12} {'FFT (s)':<12} {'Speedup':<10}")
    print("-" * 50)

    for size in sizes:
        # Generate test polynomials
        np.random.seed(42)
        A = np.random.rand(size)
        B = np.random.rand(size)

        # Time both methods
        if size <= 3000:  # Only test naive method for reasonable sizes
            slow_time = time_function(multiply_polynomials_slow, A, B)
            fast_time = time_function(multiply_polynomials_fast, A, B)
            speedup = slow_time / fast_time if fast_time > 0 else 0
            print(f"{size:<6} {slow_time:<12.6f} {fast_time:<12.6f} {speedup:<10.2f}x")

            # Verify results are the same (sanity check)
            result_slow = multiply_polynomials_slow(A, B)
            result_fast = multiply_polynomials_fast(A, B)

            if not np.allclose(result_slow, result_fast, rtol=1e-10):
                print(f"WARNING: Results differ for size {size}!")
        else:
            # For very large sizes, only test FFT
            fast_time = time_function(multiply_polynomials_fast, A, B)
            print(f"{size:<6} {'N/A':<12} {fast_time:<12.6f} {'∞':<10}x")


def test_large_polynomial_performance():
    """Test with very large polynomials where FFT should shine."""
    print("\nLarge Polynomial Test")
    print("=" * 30)

    size = 10000
    print(f"Testing with polynomials of size {size}")

    np.random.seed(123)
    A = np.random.rand(size)
    B = np.random.rand(size // 2)

    # Only test FFT method for very large sizes
    start = time.perf_counter()
    result = multiply_polynomials_fast(A, B)
    fft_time = time.perf_counter() - start

    print(f"FFT method: {fft_time:.6f} seconds")
    print(f"Result length: {len(result)}")
    print("(Naive method would take much longer for this size)")


def test_complexity_demonstration():
    """Demonstrate the complexity difference between O(n²) and O(n log n)."""
    print("\nComplexity Demonstration")
    print("=" * 30)

    base_size = 100

    # Test how time scales with size
    for multiplier in [1, 2, 4, 8, 16]:
        size = base_size * multiplier

        np.random.seed(456)
        A = np.random.rand(size)
        B = np.random.rand(size)

        if size <= 1600:  # Only test naive method for reasonable sizes
            slow_time = time_function(multiply_polynomials_slow, A, B, num_runs=2)
            print(f"Size {size}: Naive = {slow_time:.6f}s", end="")
        else:
            print(f"Size {size}: Naive = (too slow)", end="")

        fast_time = time_function(multiply_polynomials_fast, A, B, num_runs=2)
        print(f", FFT = {fast_time:.6f}s")


def benchmark_correctness():
    """Verify that our implementations match NumPy's polymul."""
    print("\nCorrectness Verification")
    print("=" * 30)

    test_cases = [
        ([1, 2], [3, 4]),
        ([1, 2, 3], [4, 5]),
        ([1.5, -2.7], [0.5, 1.1]),
        (np.random.rand(100), np.random.rand(50)),
    ]

    for i, (A, B) in enumerate(test_cases):
        print(f"Test case {i+1}: ", end="")

        # Get results from all methods
        numpy_result = np.polymul(A, B)
        slow_result = multiply_polynomials_slow(A, B)
        fast_result = multiply_polynomials_fast(A, B)

        # Check if they match
        slow_correct = np.allclose(numpy_result, slow_result, rtol=1e-12)
        fast_correct = np.allclose(numpy_result, fast_result, rtol=1e-10)

        if slow_correct and fast_correct:
            print("✓ PASS")
        else:
            print("✗ FAIL")
            print(f"  NumPy vs Slow: {'✓' if slow_correct else '✗'}")
            print(f"  NumPy vs Fast: {'✓' if fast_correct else '✗'}")


if __name__ == "__main__":
    print("Polynomial Multiplication Performance Tests")
    print("=" * 50)

    benchmark_correctness()
    test_performance_scaling()
    test_complexity_demonstration()
    test_large_polynomial_performance()

    print("\n" + "=" * 50)
    print("Summary:")
    print("• FFT method becomes faster than naive for larger polynomials")
    print("• FFT scales as O(n log n) vs O(n²) for naive method")
    print("• For small polynomials, naive method may be faster due to overhead")
    print("• Both methods produce identical results to NumPy's polymul")
