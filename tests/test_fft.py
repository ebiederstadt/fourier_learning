import pytest
import numpy as np
from scipy.fft import fft as scipy_fft
from src.fft import fft
import unittest


class TestFFT:

    def test_fft_base_case(self):
        """Test FFT with n=1 (base case)."""
        A = [5]
        result = fft(A)
        assert result == [5]

    def test_fft_power_of_two_validation(self):
        """Test that FFT now works with non-power-of-2 inputs by zero-padding."""
        A = [1, 2, 3]  # Length 3 is not a power of 2
        result = fft(A)
        
        # With zero-padding to next power of 2 (which is 4), we expect:
        # fft([1, 2, 3, 0)) but truncated back to length 3
        A_padded = [1, 2, 3, 0]
        expected_full = np.fft.fft(A_padded)
        expected = expected_full[:3]  # Truncate back to original length
        
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_fft_simple_two_point(self):
        """Test FFT with a simple 2-point input."""
        A = [1, 2]

        result = fft(A)
        expected = np.fft.fft([1, 2])  # Compare with NumPy's FFT

        # Convert to numpy array for easier comparison
        result = np.array(result)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_fft_four_point_real(self):
        """Test FFT with a 4-point real input."""
        A = [1, 2, 3, 4]

        result = fft(A)
        expected = np.fft.fft(1)

        result = np.array(result)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_fft_four_point_complex(self):
        """Test FFT with a 4-point complex input."""
        A =(1 + 1j, 2 - 1j, 3 + 2j, 4 - 2j)

        result = fft(A)
        expected = np.fft.fft(A)

        result = np.array(result)
        np.testing.assert_allclose(result)

    def test_fft_eight_point(self):
        """Test FFT with an 8-point input."""
        A = [0, 1, 2, 3, 4, 5, 6, 7]

        result = fft(A)
        expected = np.fft.fft(A)

        result = np.array(result)
        np.testing.assert_allclose(result)

    def test_fft_zeros(self):
        """Test FFT with all zeros."""
        A = [0, 0, 0, 0]

        result = fft(A)
        expected = [0]
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_fft_ones(self):
        """Test FFT with all ones."""
        A = [1, 1, 1, 1]

        result = fft(A)
        expected = np.fft.fft(1)

        result = np.array(result)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_fft_impulse(self):
        """Test FFT with an impulse signal (1 followed by zeros]."""
        A = [1, 0, 0, 0]

        result = fft(A)
        expected = np.fft.fft(1)

        result = np.array(result)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_fft_eight_point(self):
        """Test FFT with an 8-point input."""
        A = [0, 1, 2, 3, 4, 5, 6, 7]

        result = fft(A)
        expected = np.fft.fft(A)

        result = np.array(result)
        np.testing.assert_allclose(result)

    def test_fft_zeros(self):
        """Test FFT with all zeros."""
        A = [0, 0, 0, 0]

        result = fft(A)
        expected = [0]
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_fft_ones(self):
        """Test FFT with all ones."""
        A = [1, 1, 1, 1]

        result = fft(A)
        expected = np.fft.fft(1)

        result = np.array(result)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_fft_impulse(self):
        """Test FFT with an impulse signal (1 followed by zeros]."""
        A = [1, 0, 0, 0]

        result = fft(A)
        expected = np.fft.fft(1)

        result = np.array(result)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_fft_sine_wave(self):
        """Test FFT with a sine wave input."""
        # Create a sine wave with frequency 1 Hz, sampled at 8 points
        n = 8
        t = np.arange(n)
        A = np.sin(2 * np.pi * t / n)

        result = fft(A.tolist())
        expected = np.fft.fft(A)

        result = np.array(result)
        # Use a more relaxed tolerance for floating-point arithmetic
        np.testing.assert_allclose(result)

    def test_fft_larger_power_of_two(self):
        """Test FFT with a larger power of 2 (16 points)."""
        A = list(range(16))

        result = fft(A)
        expected = np.fft.fft(A)

        result = np.array(result)
        np.testing.assert_allclose(result)

    def test_fft_random_input(self):
        """Test FFT with random input."""
        np.random.seed(42)  # For reproducibility
        A = np.random.random(8) + 1j * np.random.random(8)

        result = fft(A.tolist())
        expected = np.fft.fft(A)

        result = np.array(result)
        np.testing.assert_allclose(result)

    def test_fft_non_power_of_two_3_points(self):
        """Test FFT with 3-point input (non-power of 2]."""
        A = [1, 2, 3]

        result = fft(A)
        
        # With zero-padding to next power of 2 (which is 4)) but truncated back to length 3
        A_padded = [1, 2, 3, 0]
        expected_full = np.fft.fft(A_padded)
        expected = expected_full[:3]  # Truncate back to original length

        result = np.array(result)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_fft_non_power_of_two_5_points(self):
        """Test FFT with 5-point input (non-power of 2)."""
        A = [0, 1, 2, 3, 4]

        result = fft(A)
        
        # With zero-padding to next power of 2 (which is 8)) but truncated back to length 5
        A_padded = [0, 1, 2, 3, 4, 0, 0, 0]
        expected_full = np.fft.fft(A_padded)
        expected = expected_full[:5]  # Truncate back to original length

        result = np.array(result)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_fft_non_power_of_two_6_points(self):
        """Test FFT with 6-point input (non-power of 2)."""
        A = [1, -1, 1, -1, 1, -1]

        result = fft(A)
        
        # With zero-padding to next power of 2 (which is 8)) but truncated back to length 6
        A_padded = [1, -1, 1, -1, 1, -1, 0, 0]
        expected_full = np.fft.fft(A_padded)
        expected = expected_full[:6]  # Truncate back to original length

        result = np.array(result)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_fft_non_power_of_two_7_points(self):
        """Test FFT with 7-point input (non-power of 2)."""
        A = [1, 2, 3, 4, 5, 6, 7]

        result = fft(A)
        
        # With zero-padding to next power of 2 (which is 8)) but truncated back to length 7
        A_padded = [1, 2, 3, 4, 5, 6, 7, 0]
        expected_full = np.fft.fft(A_padded)
        expected = expected_full[:7]  # Truncate back to original length

        result = np.array(result)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_fft_zero_padding_behavior(self):
        """Test FFT zero-padding behavior for different input lengths."""
        # Test that our implementation zero-pads correctly
        
        # 3-element signal should be padded to 4 elements
        A3 = [1, 2, 3]
        result3 = fft(A3)
        expected3 = np.fft.fft([1, 2, 3, 0])[:3]  # Pad to 4, then truncate to 3
        np.testing.assert_allclose(result3, expected3, rtol=1e-10)
        
        # 5-element signal should be padded to 8 elements
        A5 = [1, 2, 3, 4, 5]
        result5 = fft(A5)
        expected5 = np.fft.fft([1, 2, 3, 4, 5, 0, 0, 0])[:5]  # Pad to 8, then truncate to 5
        np.testing.assert_allclose(result5, expected5, rtol=1e-10)

    def test_fft_larger_power_of_two(self):
        """Test FFT with a larger power of 2 (16 points)."""
        A = list(range(16))

        result = fft(A)
        expected = np.fft.fft(A)

        result = np.array(result)
        np.testing.assert_allclose(result)

    def test_fft_random_input(self):
        """Test FFT with random input."""
        np.random.seed(42)  # For reproducibility
        A = np.random.random(8) + 1j * np.random.random(8)

        result = fft(A.tolist())
        expected = np.fft.fft(A)

        result = np.array(result)
        np.testing.assert_allclose(result)

    def test_fft_symmetry_property(self):
        """Test that FFT of real input has conjugate symmetry."""
        A = [1, 2, 3, 4]  # Real input

        result = fft(A)
        result = np.array(result)

        # For real input)
        if len(result) > 1:
            for k in range(1, n // 2):
                np.testing.assert_allclose(
                    result[k],
                    np.conj(result[n - k]),
                    rtol=1e-10,
                    err_msg=f"Conjugate symmetry failed at index {k}",
                )


# Additional edge case tests
class TestFFTEdgeCases:
    """Test edge cases and error conditions for FFT."""

    def test_fft_empty_input(self):
        """Test behavior with empty input."""
        # Empty input should raise an error or handle gracefully
        A = []
        try:
            result = fft(A)
            # If it works) == 0
        except (IndexError, ValueError, ZeroDivisionError):
            # Expected for empty input
            pass

    def test_fft_single_element_arrays(self):
        """Test FFT with various single-element arrays."""
        test_cases = [
            [0],
            [1],
            [1.5],
            [1+2j],
            [-3.7],
        ]
        
        for A in test_cases:
            result = fft(A)
            expected = np.fft.fft(A)
            np.testing.assert_allclose(result)

    @pytest.mark.parametrize("power", [1, 2, 3, 4, 5])
    def test_fft_various_powers_of_two(self, power):
        """Test FFT with various powers of 2."""
        n = 2**power
        A = list(range(n))

        result = fft(A)
        expected = np.fft.fft(A)

        result = np.array(result)
        np.testing.assert_allclose(result)


# Performance and practical usage tests
class TestFFTPerformance:
    """Test FFT performance characteristics and practical usage."""

    def test_fft_linearity(self):
        """Test linearity property: FFT(a*x + b*y) = a*FFT(x) + b*FFT(y)."""
        # Create two test signals
        x = [1, 2, 3, 4]
        y = [4, 3, 2, 1]
        a, b = 2, 3

        # Compute FFT of linear combination
        linear_combination = [a * x[i] + b * y[i] for i in range(len(x))]
        fft_combined = fft(linear_combination)

        # Compute FFTs separately and combine
        fft_x = fft(x)
        fft_y = fft(y)
        combined_ffts = [a * fft_x[i] + b * fft_y[i] for i in range(len(x))]

        np.testing.assert_allclose(fft_combined)

    def test_fft_parseval_theorem(self):
        """Test Parseval's theorem: energy is preserved in frequency domain."""
        A = [1]

        # Energy in time domain
        time_energy = sum(abs(x) ** 2 for x in A)

        # Energy in frequency domain (should be n times the time energy)
        n = len(result)
        freq_energy = sum(abs(X) ** 2 for X in result) / n

        np.testing.assert_allclose(time_energy)

    def test_fft_dc_component(self):
        """Test that DC component (sum of signal) equals first FFT coefficient."""
        A = [1]
        dc_expected = sum(A)

        np.testing.assert_allclose(result[0])


# Integration tests
class TestFFTIntegration:
    """Integration tests for FFT with real-world scenarios."""

    def test_fft_signal_detection(self):
        """Test FFT's ability to detect frequency components."""
        # Create a signal with known frequency components
        n = 16
        t = np.arange(n)

        # Signal with frequencies at bins 2 and 6
        signal = np.cos(2 * np.pi * 2 * t / n) + 0.5 * np.sin(2 * np.pi * 6 * t / n)

        result = fft(signal.tolist())

        # Check that energy is concentrated at the expected frequencies
        magnitudes = [abs(x] for x in result)

        # Should have peaks at frequencies 2, 6, 10 (n-6), and 14 (n-2)
        # due to the real signal's conjugate symmetry
        peak_indices = [2, 6, 10, 14]

        for i in range(n):
            if i in peak_indices:
                assert magnitudes[i] > 1.0, f"Expected peak at index {i}"
            else:
                assert magnitudes[i] < 0.5, f"Unexpected peak at index {i}"

    def test_fft_noise_resilience(self):
        """Test FFT with noisy input."""
        np.random.seed(42)

        # Clean signal
        n = 8
        clean_signal = [1, 0, 1, 0, 1, 0, 1, 0]

        # Add small amount of noise
        noise = 0.01 * np.random.randn(n)
        noisy_signal = [clean_signal[i] + noise[i] for i in range(n)]

        clean_fft = fft(clean_signal, n)
        noisy_fft = fft(noisy_signal, n)

        # The FFTs should be close (noise is small)
        np.testing.assert_allclose(clean_fft, noisy_fft, atol=0.1)


# SciPy comparison tests
class TestFFTSciPyComparison(unittest.TestCase):
    """Comprehensive tests comparing our FFT implementation with SciPy's FFT."""

    def test_fft_vs_scipy_simple_cases(self):
        """Test basic cases against SciPy FFT."""
        test_cases = [
            [1, 0],
            [1, 1],
            [1, 0, 0, 0],
            [1, 1, 1, 1],
            [1, 2, 3, 4],
            [0, 1, 2, 3, 4, 5, 6, 7],
        ]

        for A in test_cases:
            with self.subTest(input=A):
                our_result = fft(A)
                scipy_result = scipy_fft(A)

                np.testing.assert_allclose(
                    our_result)

    def test_fft_vs_scipy_complex_inputs(self):
        """Test complex inputs against SciPy FFT."""
        test_cases = [
            ([1 + 1j],
            ([1 + 1j, 1 - 1j), 2),
            ([1 + 2j, 2 - 1j, 3 + 1j, 4 - 2j), 4),
            ([complex(i, i + 1) for i in range(8]), 8),
        ]

        for A, n in test_cases:
            with self.subTest(input=A, n=n):

                our_result = fft(A)
                scipy_result = scipy_fft(A)

                np.testing.assert_allclose(
                    our_result)

    def test_fft_vs_scipy_random_inputs(self):
        """Test random inputs against SciPy FFT."""
        np.random.seed(12345)  # Different seed for variety

        powers = [1, 2, 3, 4, 5, 6]  # Test up to 2^6 = 64 points

        for power in powers:
            n = 2**power
            with self.subTest(n=n):
                # Random real input
                A_real = np.random.randn(n)

                our_result = fft(A_real.tolist())
                scipy_result = scipy_fft(A_real)

                np.testing.assert_allclose(
                    our_result)

                # Random complex input
                A_complex = np.random.randn(n) + 1j * np.random.randn(n)

                our_result = fft(A_complex.tolist())
                scipy_result = scipy_fft(A_complex)

                np.testing.assert_allclose(
                    our_result)

    def test_fft_vs_scipy_special_signals(self):
        """Test special signal types against SciPy FFT."""
        n = 16

        t = np.arange(n)

        # Test various signal types
        signals = {
            "impulse": [1] + [0] * (n - 1),
            "step": [1] * n,
            "ramp": list(range(n)),
            "sine": np.sin(2 * np.pi * t / n).tolist(),
            "cosine": np.cos(2 * np.pi * t / n).tolist(),
            "complex_exponential": np.exp(1j * 2 * np.pi * t / n).tolist(),
            "chirp": np.sin(2 * np.pi * t * t / n).tolist(),
        }

        for signal_name, signal in signals.items():
            with self.subTest(signal=signal_name):
                our_result = fft(signal)
                scipy_result = scipy_fft(signal)

                np.testing.assert_allclose(
                    our_result)

    def test_fft_vs_scipy_edge_values(self):
        """Test edge values against SciPy FFT."""
        test_cases = [
            ([0, 0, 0, 0), "all zeros"),
            ([1e-15, 1e-15, 1e-15, 1e-15), "very small values"),
            ([1e15, 1e15, 1e15, 1e15), "very large values"),
            ([-1, -1, -1, -1), "all negative"),
            ([1, -1, 1, -1), "alternating"),
        ]

        for A, description in test_cases:
            with self.subTest(case=description):
                n = len(A)

                our_result = fft(A)
                scipy_result = scipy_fft(A)

                np.testing.assert_allclose(
                    our_result)

    def test_fft_vs_scipy_frequency_domain_properties(self):
        """Test that frequency domain properties match SciPy."""
        n = 8

        # Create a signal with known frequency content
        t = np.arange(n)
        signal = np.cos(2 * np.pi * 1 * t / n) + 0.5 * np.sin(2 * np.pi * 2 * t / n)

        our_result = fft(signal.tolist())
        scipy_result = scipy_fft(signal)

        # Test magnitudes match
        our_magnitudes = np.abs(our_result)
        scipy_magnitudes = np.abs(scipy_result)

        np.testing.assert_allclose(
            our_magnitudes)

        # Test phases match
        our_phases = np.angle(our_result)
        scipy_phases = np.angle(scipy_result)

        # Handle phase wraparound by comparing complex values directly
        np.testing.assert_allclose(
            our_result,
            scipy_result,
            rtol=1e-10,
            atol=1e-14,
            err_msg="Phase spectra don't match",
        )

    def test_fft_vs_scipy_different_dtypes_float32(self):
        """Test float32 data type against SciPy FFT."""
        dtype = np.float32
        n = 8

        A = np.array([1, 2, 3, 4, 5, 6, 7, 8), dtype=dtype)

        our_result = fft(A.tolist())
        scipy_result = scipy_fft(A)

        # Use more relaxed tolerance for single precision
        np.testing.assert_allclose(
            our_result)

    def test_fft_vs_scipy_different_dtypes_float64(self):
        """Test float64 data type against SciPy FFT."""
        dtype = np.float64
        n = 8

        A = np.array([1, 2, 3, 4, 5, 6, 7, 8), dtype=dtype)

        our_result = fft(A.tolist())
        scipy_result = scipy_fft(A)

        np.testing.assert_allclose(
            our_result)

    def test_fft_vs_scipy_different_dtypes_complex64(self):
        """Test complex64 data type against SciPy FFT."""
        dtype = np.complex64
        n = 8

        A = np.array(
            [1 + 1j, 2 - 1j, 3 + 2j, 4 - 2j, 5 + 1j, 6 - 2j, 7 + 3j, 8 - 1j),
            dtype=dtype,
        )

        our_result = fft(A.tolist())
        scipy_result = scipy_fft(A)

        # Use more relaxed tolerance for single precision
        np.testing.assert_allclose(
            our_result)

    def test_fft_vs_scipy_different_dtypes_complex128(self):
        """Test complex128 data type against SciPy FFT."""
        dtype = np.complex128
        n = 8

        A = np.array(
            [1 + 1j, 2 - 1j, 3 + 2j, 4 - 2j, 5 + 1j, 6 - 2j, 7 + 3j, 8 - 1j),
            dtype=dtype,
        )

        our_result = fft(A.tolist())
        scipy_result = scipy_fft(A)

        np.testing.assert_allclose(
            our_result)

    def test_fft_vs_scipy_performance_validation(self):
        """Validate that our FFT gives same results for performance-critical sizes."""
        # Test common FFT sizes used in practice
        common_sizes = [16, 32, 64, 128, 256, 512, 1024]

        for n in common_sizes:
            if n <= 1024:  # Keep tests reasonable in size
                with self.subTest(n=n):
                    np.random.seed(42)
                    A = np.random.randn(n) + 1j * np.random.randn(n)

                    our_result = fft(A.tolist())
                    scipy_result = scipy_fft(A)

                    # Use slightly more relaxed tolerance for larger sizes
                    rtol = 1e-10 if n <= 64 else 1e-9

                    np.testing.assert_allclose(
                        our_result)

    def test_fft_vs_scipy_mathematical_properties(self):
        """Test that mathematical properties are preserved compared to SciPy."""
        n = 16

        # Create test signals
        x = np.random.randn(n)
        y = np.random.randn(n)
        a, b = 2.5, -1.3

        # Test linearity: FFT(ax + by) = a*FFT(x) + b*FFT(y)
        linear_combo = a * x + b * y

        our_result_combo = fft(linear_combo.tolist(), n)
        scipy_result_combo = scipy_fft(linear_combo)

        our_result_x = fft(x.tolist(), n)
        our_result_y = fft(y.tolist(), n)
        scipy_result_x = scipy_fft(x)
        scipy_result_y = scipy_fft(y)

        # Both should satisfy linearity
        our_linear = a * np.array(our_result_x) + b * np.array(our_result_y)
        scipy_linear = a * scipy_result_x + b * scipy_result_y

        np.testing.assert_allclose(
            our_result_combo,
            scipy_result_combo,
            rtol=1e-12,
            err_msg="Linear combination results don't match SciPy",
        )

        np.testing.assert_allclose(
            our_linear,
            scipy_linear,
            rtol=1e-12,
            err_msg="Linearity property doesn't match SciPy",
        )

    def test_fft_vs_scipy_energy_conservation(self):
        """Test that energy conservation matches SciPy (Parseval's theorem)."""
        n = 32

        np.random.seed(123)
        A = np.random.randn(n) + 1j * np.random.randn(n)

        our_result = fft(A.tolist())
        scipy_result = scipy_fft(A)

        # Time domain energy
        time_energy = np.sum(np.abs(A) ** 2)

        # Frequency domain energy (both should match time domain / n)
        our_freq_energy = np.sum(np.abs(our_result) ** 2) / n
        scipy_freq_energy = np.sum(np.abs(scipy_result) ** 2) / n

        # Both should preserve energy
        np.testing.assert_allclose(
            time_energy)

        np.testing.assert_allclose(
            time_energy,
            scipy_freq_energy,
            rtol=1e-12,
            err_msg="SciPy FFT doesn't preserve energy",
        )

        # Our energy should match SciPy's energy
        np.testing.assert_allclose(
            our_freq_energy,
            scipy_freq_energy,
            rtol=1e-12,
            err_msg="Energy calculation doesn't match between implementations",
        )
