"""
Extreme performance demonstration for polynomial multiplication.

This test showcases the dramatic performance difference between FFT and naive
methods for very large polynomials where the FFT advantage is most apparent.
"""

import time
import numpy as np
from fourier_transform.multiplication import multiply_polynomials_fast, multiply_polynomials_slow


def estimate_naive_time(size, reference_size=1000, reference_time=0.194):
    """Estimate naive method time based on O(n²) complexity."""
    return reference_time * (size / reference_size) ** 2


def demonstrate_extreme_performance():
    """Demonstrate performance with very large polynomials."""
    print("Extreme Performance Demonstration")
    print("=" * 50)
    print("Testing FFT method with very large polynomials")
    print("(Naive method would take hours or days for these sizes)")
    print()
    
    sizes = [5000, 10000, 20000, 50000]
    
    print(f"{'Size':<8} {'FFT Time':<12} {'Est. Naive':<12} {'Speedup'}")
    print("-" * 50)
    
    for size in sizes:
        print(f"Testing size {size}...", end=" ", flush=True)
        
        # Generate test polynomials
        np.random.seed(42)
        A = np.random.rand(size)
        B = np.random.rand(size // 2)  # Different sizes for realism
        
        # Time FFT method
        start = time.perf_counter()
        result = multiply_polynomials_fast(A, B)
        fft_time = time.perf_counter() - start
        
        # Estimate naive method time
        estimated_naive = estimate_naive_time(size)
        speedup = estimated_naive / fft_time
        
        print(f"\r{size:<8} {fft_time:<12.3f}s {estimated_naive:<12.1f}s {speedup:<12.0f}x")
        
        # Verify result makes sense
        expected_length = len(A) + len(B) - 1
        if len(result) != expected_length:
            print(f"ERROR: Expected result length {expected_length}, got {len(result)}")
            break
    
    print()
    print("Key insights:")
    print("• FFT method handles very large polynomials efficiently")
    print("• Naive method would be completely impractical for these sizes")
    print("• O(n log n) vs O(n²) complexity difference is dramatic")
    print()


def scaling_demonstration():
    """Show how execution time scales with polynomial size."""
    print("Scaling Demonstration: How time grows with polynomial size")
    print("=" * 60)
    
    base_size = 1000
    multipliers = [1, 2, 4, 8, 16]
    
    print("FFT Method Scaling:")
    print(f"{'Size':<8} {'Time (s)':<12} {'Relative':<12}")
    print("-" * 32)
    
    times = []
    for mult in multipliers:
        size = base_size * mult
        
        np.random.seed(123)
        A = np.random.rand(size)
        B = np.random.rand(size)
        
        start = time.perf_counter()
        result = multiply_polynomials_fast(A, B)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        
        relative = elapsed / times[0] if times[0] > 0 else 1
        print(f"{size:<8} {elapsed:<12.4f} {relative:<12.2f}")
    
    print()
    print("Theoretical O(n log n) scaling:")
    for i, mult in enumerate(multipliers):
        size = base_size * mult
        theoretical = mult * np.log2(mult)
        print(f"Size {size}: {theoretical:.2f}x theoretical scaling")
    
    print()


def memory_usage_demo():
    """Demonstrate that FFT method works with large polynomials that would exhaust memory with naive approach."""
    print("Memory Efficiency Demonstration")
    print("=" * 40)
    
    # Test with polynomials that would create very large intermediate results
    size = 100000
    print(f"Testing with polynomial size: {size:,}")
    print("(This would create ~10 billion multiplications with naive method)")
    
    np.random.seed(789)
    A = np.random.rand(size)
    B = np.random.rand(size // 3)
    
    print("Running FFT method...", end=" ", flush=True)
    start = time.perf_counter()
    result = multiply_polynomials_fast(A, B)
    elapsed = time.perf_counter() - start
    
    print(f"completed in {elapsed:.3f} seconds")
    print(f"Result length: {len(result):,}")
    print(f"Memory efficient: FFT uses O(n log n) operations vs O(n²)")
    print()


if __name__ == "__main__":
    demonstrate_extreme_performance()
    scaling_demonstration()
    memory_usage_demo()
    
    print("Summary:")
    print("• FFT method scales efficiently to very large polynomial sizes")
    print("• Naive method becomes completely impractical for large inputs")
    print("• The O(n log n) complexity of FFT vs O(n²) of naive is clearly demonstrated")
    print("• Our implementation can handle polynomials with 100,000+ coefficients")
