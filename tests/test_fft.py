import pytest
import numpy as np
from scipy.fft import fft as scipy_fft
from src.fft import fft
import unittest


class BaseFFTTest:
    """Base class for FFT tests with common setup and helper methods."""

    @classmethod
    def setup_class(cls):
        """Set up test tolerances and common values."""
        # Standard tolerance for most tests
        cls.rtol_standard = 1e-10
        cls.atol_standard = 1e-14

        # Relaxed tolerance for floating-point precision edge cases
        cls.rtol_relaxed = 1e-10
        cls.atol_relaxed = 1e-14

        # Very relaxed tolerance for float32/complex64
        cls.rtol_float32 = 1e-6
        cls.atol_float32 = 1e-9

        # High precision tolerance for mathematical properties
        cls.rtol_precise = 1e-12
        cls.atol_precise = 1e-15

    def assert_fft_equals_scipy(self, A, rtol=None, atol=None):
        """Helper method to compare FFT result with SciPy implementation."""
        if rtol is None:
            rtol = self.rtol_standard
        if atol is None:
            atol = self.atol_standard

        result = fft(A)
        expected = scipy_fft(A)
        np.testing.assert_allclose(result, expected, rtol=rtol, atol=atol)
        return result

    def assert_fft_equals_scipy_padded(self, A, rtol=None, atol=None):
        """Helper method for non-power-of-2 inputs using zero-padding approach."""
        if rtol is None:
            rtol = self.rtol_standard
        if atol is None:
            atol = self.atol_standard

        result = fft(A)

        # Calculate next power of 2 and pad
        n = len(A)
        next_pow2 = 1
        while next_pow2 < n:
            next_pow2 *= 2

        A_padded = A + [0] * (next_pow2 - n)
        expected_full = scipy_fft(A_padded)
        expected = expected_full[:n]

        np.testing.assert_allclose(result, expected, rtol=rtol, atol=atol)
        return result


class TestFFT(BaseFFTTest):
    """Test FFT implementation against SciPy's implementation."""

    def test_fft_base_case_single_element(self):
        """Test FFT with single element (base case)."""
        A = [5]
        self.assert_fft_equals_scipy(A)

    def test_fft_two_point_real(self):
        """Test FFT with 2-point real input."""
        A = [1, 2]
        self.assert_fft_equals_scipy(A)

    def test_fft_four_point_real(self):
        """Test FFT with 4-point real input (power of 2)."""
        A = [1, 2, 3, 4]
        self.assert_fft_equals_scipy(A)

    def test_fft_four_point_complex(self):
        """Test FFT with 4-point complex input."""
        A = [1 + 1j, 2 - 1j, 3 + 2j, 4 - 2j]
        self.assert_fft_equals_scipy(A)

    def test_fft_eight_point_power_of_two(self):
        """Test FFT with 8-point input (power of 2)."""
        A = [0, 1, 2, 3, 4, 5, 6, 7]
        self.assert_fft_equals_scipy(A)

    def test_fft_sixteen_point_power_of_two(self):
        """Test FFT with 16-point input (power of 2)."""
        A = list(range(16))
        self.assert_fft_equals_scipy(A)

    def test_fft_zeros(self):
        """Test FFT with all zeros."""
        A = [0, 0, 0, 0]
        self.assert_fft_equals_scipy(A)

    def test_fft_ones(self):
        """Test FFT with all ones."""
        A = [1, 1, 1, 1]
        self.assert_fft_equals_scipy(A)

    def test_fft_impulse(self):
        """Test FFT with impulse signal."""
        A = [1, 0, 0, 0]
        self.assert_fft_equals_scipy(A)

    def test_fft_alternating(self):
        """Test FFT with alternating signal."""
        A = [1, -1, 1, -1]
        self.assert_fft_equals_scipy(A)

    def test_fft_sine_wave(self):
        """Test FFT with sine wave."""
        n = 8
        t = np.arange(n)
        A = np.sin(2 * np.pi * t / n)
        self.assert_fft_equals_scipy(
            A.tolist(), rtol=self.rtol_precise, atol=self.atol_precise
        )

    def test_fft_random_real(self):
        """Test FFT with random real input."""
        np.random.seed(42)
        A = np.random.randn(8)
        self.assert_fft_equals_scipy(A.tolist())

    def test_fft_random_complex(self):
        """Test FFT with random complex input."""
        np.random.seed(123)
        A = np.random.randn(8) + 1j * np.random.randn(8)
        self.assert_fft_equals_scipy(A.tolist())


class TestFFTNonPowerOfTwo(BaseFFTTest):
    """Test FFT with non-power of 2 inputs (zero-padding behavior)."""

    def test_fft_three_points(self):
        """Test FFT with 3-point input (non-power of 2)."""
        A = [1, 2, 3]
        self.assert_fft_equals_scipy_padded(A)

    def test_fft_five_points(self):
        """Test FFT with 5-point input (non-power of 2)."""
        A = [0, 1, 2, 3, 4]
        self.assert_fft_equals_scipy_padded(A)

    def test_fft_six_points(self):
        """Test FFT with 6-point input (non-power of 2)."""
        A = [1, -1, 1, -1, 1, -1]
        self.assert_fft_equals_scipy_padded(A)

    def test_fft_seven_points(self):
        """Test FFT with 7-point input (non-power of 2)."""
        A = [1, 2, 3, 4, 5, 6, 7]
        self.assert_fft_equals_scipy_padded(A)

    def test_fft_nine_points(self):
        """Test FFT with 9-point input (non-power of 2)."""
        A = list(range(1, 10))  # [1, 2, 3, 4, 5, 6, 7, 8, 9]
        self.assert_fft_equals_scipy_padded(A)

    def test_fft_large_non_power_of_two(self):
        """Test FFT with larger non-power of 2 input."""
        A = list(range(100))  # 100 points -> padded to 128
        self.assert_fft_equals_scipy_padded(A)


class TestFFTProperties(BaseFFTTest):
    """Test mathematical properties of the FFT."""

    def test_fft_linearity(self):
        """Test FFT linearity: FFT(ax + by) = a*FFT(x) + b*FFT(y)."""
        x = [1, 2, 3, 4]
        y = [4, 3, 2, 1]
        a, b = 2.5, -1.3

        # Linear combination
        linear_combo = [a * x[i] + b * y[i] for i in range(len(x))]

        result_combo = fft(linear_combo)
        result_x = fft(x)
        result_y = fft(y)

        expected_combo = [a * result_x[i] + b * result_y[i] for i in range(len(x))]

        np.testing.assert_allclose(
            result_combo, expected_combo, rtol=self.rtol_standard
        )

    def test_fft_parseval_theorem(self):
        """Test Parseval's theorem: energy conservation."""
        A = [1, 2, 3, 4, 5, 6, 7, 8]
        result = fft(A)

        # Time domain energy
        time_energy = sum(abs(x) ** 2 for x in A)

        # Frequency domain energy
        freq_energy = sum(abs(X) ** 2 for X in result) / len(result)

        np.testing.assert_allclose(time_energy, freq_energy, rtol=self.rtol_standard)

    def test_fft_dc_component(self):
        """Test that DC component equals sum of input."""
        A = [1, 2, 3, 4]
        result = fft(A)

        dc_expected = sum(A)
        dc_actual = result[0]

        np.testing.assert_allclose(dc_actual, dc_expected, rtol=self.rtol_standard)

    def test_fft_conjugate_symmetry_real_input(self):
        """Test conjugate symmetry for real inputs."""
        A = [1, 2, 3, 4, 5, 6, 7, 8]  # Real input
        result = fft(A)

        n = len(result)
        for k in range(1, n // 2):
            # X[k] should equal conjugate of X[n-k] for real inputs
            np.testing.assert_allclose(
                result[k],
                np.conj(result[n - k]),
                rtol=self.rtol_standard,
                err_msg=f"Conjugate symmetry failed at index {k}",
            )


class TestFFTDataTypes(BaseFFTTest):
    """Test FFT with different data types."""

    def test_fft_float32(self):
        """Test FFT with float32 input."""
        A = np.array([1, 2, 3, 4], dtype=np.float32)
        self.assert_fft_equals_scipy(
            A.tolist(), rtol=self.rtol_float32, atol=self.atol_float32
        )

    def test_fft_float64(self):
        """Test FFT with float64 input."""
        A = np.array([1, 2, 3, 4], dtype=np.float64)
        self.assert_fft_equals_scipy(A.tolist())

    def test_fft_complex64(self):
        """Test FFT with complex64 input."""
        A = np.array([1 + 1j, 2 - 1j, 3 + 2j, 4 - 2j], dtype=np.complex64)
        self.assert_fft_equals_scipy(
            A.tolist(), rtol=self.rtol_float32, atol=self.atol_float32
        )

    def test_fft_complex128(self):
        """Test FFT with complex128 input."""
        A = np.array([1 + 1j, 2 - 1j, 3 + 2j, 4 - 2j], dtype=np.complex128)
        self.assert_fft_equals_scipy(A.tolist())


class TestFFTEdgeCases(BaseFFTTest):
    """Test edge cases and special inputs."""

    def test_fft_empty_input(self):
        """Test FFT with empty input."""
        A = []
        try:
            result = fft(A)
            # If it works, result should be empty
            assert len(result) == 0
        except (ValueError, ZeroDivisionError):
            # Empty input might reasonably raise an error
            pass

    def test_fft_single_values(self):
        """Test FFT with various single values."""
        test_values = [0, 1, -1, 1.5, -2.7, 1 + 2j, -3 - 4j]

        for val in test_values:
            A = [val]
            self.assert_fft_equals_scipy(A)

    def test_fft_very_small_values(self):
        """Test FFT with very small values."""
        A = [1e-15, 1e-15, 1e-15, 1e-15]
        self.assert_fft_equals_scipy(A, atol=1e-15)

    def test_fft_very_large_values(self):
        """Test FFT with very large values."""
        A = [1e15, 1e15, 1e15, 1e15]
        self.assert_fft_equals_scipy(A)


class TestFFTPerformanceSizes(BaseFFTTest):
    """Test FFT with various practical sizes."""

    @pytest.mark.parametrize("power", [1, 2, 3, 4, 5, 6, 7, 8])
    def test_fft_powers_of_two(self, power):
        """Test FFT with various powers of 2."""
        n = 2**power
        A = list(range(n))
        self.assert_fft_equals_scipy(A)

    def test_fft_common_sizes(self):
        """Test FFT with common practical sizes."""
        common_sizes = [32, 64, 128, 256, 512]

        for n in common_sizes:
            np.random.seed(42)
            A = np.random.randn(n)
            self.assert_fft_equals_scipy(A.tolist())


class TestFFTSpecialSignals(BaseFFTTest):
    """Test FFT with special signal types."""

    def test_fft_cosine_wave(self):
        """Test FFT with cosine wave."""
        n = 16
        t = np.arange(n)
        A = np.cos(2 * np.pi * t / n)
        self.assert_fft_equals_scipy(
            A.tolist(), rtol=self.rtol_relaxed, atol=self.atol_relaxed
        )

    def test_fft_complex_exponential(self):
        """Test FFT with complex exponential."""
        n = 8
        t = np.arange(n)
        A = np.exp(1j * 2 * np.pi * t / n)
        self.assert_fft_equals_scipy(
            A.tolist(), rtol=self.rtol_relaxed, atol=self.atol_relaxed
        )

    def test_fft_chirp_signal(self):
        """Test FFT with chirp signal."""
        n = 16
        t = np.arange(n)
        A = np.sin(2 * np.pi * t * t / n)
        self.assert_fft_equals_scipy(
            A.tolist(), rtol=self.rtol_relaxed, atol=self.atol_relaxed
        )

    def test_fft_mixed_frequencies(self):
        """Test FFT with mixed frequency components."""
        n = 32
        t = np.arange(n)
        A = (
            np.sin(2 * np.pi * 2 * t / n)
            + 0.5 * np.cos(2 * np.pi * 5 * t / n)
            + 0.3 * np.sin(2 * np.pi * 8 * t / n)
        )
        self.assert_fft_equals_scipy(
            A.tolist(), rtol=self.rtol_relaxed, atol=self.atol_relaxed
        )
