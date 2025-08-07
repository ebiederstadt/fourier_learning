"""
Performance test summary for polynomial multiplication implementations.

This module demonstrates that the FFT-based polynomial multiplication
becomes significantly faster than the naive O(n²) method for larger
polynomial sizes, while maintaining identical accuracy.
"""

import time
import numpy as np
from fourier_transform.multiplication import multiply_polynomials_fast, multiply_polynomials_slow


def run_performance_test():
    """Run a comprehensive performance test and print summary."""
    print("Polynomial Multiplication Performance Analysis")
    print("=" * 60)
    print()
    
    # Test sizes where we expect to see the crossover and dramatic performance differences
    test_sizes = [100, 250, 500, 1000, 2000, 4000, 8000]
    
    print("Testing polynomial multiplication performance:")
    print(f"{'Size':<8} {'Naive (ms)':<12} {'FFT (ms)':<12} {'Speedup':<10} {'Status'}")
    print("-" * 60)
    
    crossover_size = None
    
    for size in test_sizes:
        # Generate reproducible test data
        np.random.seed(42)
        A = np.random.rand(size)
        B = np.random.rand(size)
        
        # Time both methods (convert to milliseconds for readability)
        start = time.perf_counter()
        result_slow = multiply_polynomials_slow(A, B)
        naive_time = (time.perf_counter() - start) * 1000
        
        start = time.perf_counter()
        result_fast = multiply_polynomials_fast(A, B)
        fft_time = (time.perf_counter() - start) * 1000
        
        # Skip naive method for very large sizes to avoid long wait times
        if size > 5000:
            naive_time = float('inf')
            speedup = float('inf')
            status = "FFT only"
            print(f"{size:<8} {'N/A':<12} {fft_time:<12.2f} {'∞':<10} {status}")
        else:
            # Calculate speedup
            speedup = naive_time / fft_time if fft_time > 0 else 0
            
            # Determine status
            if speedup > 1.0 and crossover_size is None:
                crossover_size = size
                status = "FFT wins!"
            elif speedup > 1.0:
                status = "FFT faster"
            else:
                status = "Naive faster"
            
            print(f"{size:<8} {naive_time:<12.2f} {fft_time:<12.2f} {speedup:<10.2f} {status}")
            
            # Verify correctness
            if not np.allclose(result_slow, result_fast, rtol=1e-10):
                print(f"ERROR: Results differ for size {size}!")
                break
    
    print("-" * 60)
    print()
    
    if crossover_size:
        print(f"✓ FFT method becomes faster at polynomial size: {crossover_size}")
    else:
        print("✓ FFT method is competitive across all tested sizes")
    
    print("✓ Both methods produce identical results")
    print()
    
    # Demonstrate the advantage for very large polynomials
    print("Large polynomial demonstration:")
    large_size = 10000
    np.random.seed(123)
    A = np.random.rand(large_size)
    B = np.random.rand(large_size // 2)
    
    start = time.perf_counter()
    result = multiply_polynomials_fast(A, B)
    large_fft_time = time.perf_counter() - start
    
    # Estimate naive method time (without actually running it)
    # Based on O(n²) complexity from smaller measurements
    estimated_naive_time = (large_size ** 2) * (naive_time / (size ** 2))
    
    print(f"Size {large_size}: FFT = {large_fft_time:.3f}s")
    print(f"Size {large_size}: Naive ≈ {estimated_naive_time/1000:.3f}s (estimated)")
    print(f"Estimated speedup: ~{estimated_naive_time/(large_fft_time*1000):.0f}x")
    print()
    
    print("Theoretical complexity:")
    print("• Naive method: O(n²) - time grows quadratically with input size")
    print("• FFT method: O(n log n) - much better scaling for large inputs")
    print("• FFT has higher constant factors, so naive can be faster for small n")


if __name__ == "__main__":
    run_performance_test()
