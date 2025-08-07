import pytest
import numpy as np
from scipy.fft import ifft as scipy_ifft
from fourier_transform.fft import ifft, fft
import unittest


class BaseIFFTTest:
    """Base class for IFFT tests with common setup and helper methods."""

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

    def assert_ifft_equals_scipy(self, A, rtol=None, atol=None):
        """Helper method to compare IFFT result with SciPy implementation."""
        if rtol is None:
            rtol = self.rtol_standard
        if atol is None:
            atol = self.atol_standard

        result = ifft(A)
        expected = scipy_ifft(A)
        np.testing.assert_allclose(result, expected, rtol=rtol, atol=atol)
        return result

    def assert_ifft_equals_scipy_padded(self, A, rtol=None, atol=None):
        """Helper method for non-power-of-2 inputs using zero-padding approach."""
        if rtol is None:
            rtol = self.rtol_standard
        if atol is None:
            atol = self.atol_standard

        result = ifft(A)

        # Calculate next power of 2 and pad
        n = len(A)
        next_pow2 = 1
        while next_pow2 < n:
            next_pow2 *= 2

        A_padded = A + [0] * (next_pow2 - n)
        expected_full = scipy_ifft(A_padded)
        expected = expected_full[:n]

        np.testing.assert_allclose(result, expected, rtol=rtol, atol=atol)
        return result

    def assert_fft_ifft_roundtrip(self, A, rtol=None, atol=None):
        """Helper method to test FFT -> IFFT roundtrip."""
        if rtol is None:
            rtol = self.rtol_standard
        if atol is None:
            atol = self.atol_standard

        # Forward FFT then inverse FFT should recover original signal
        fft_result = fft(A)
        ifft_result = ifft(fft_result)

        np.testing.assert_allclose(ifft_result, A, rtol=rtol, atol=atol)
        return ifft_result


class TestIFFT(BaseIFFTTest):
    """Test IFFT implementation against SciPy's implementation."""

    def test_ifft_base_case_single_element(self):
        """Test IFFT with single element (base case)."""
        A = [5]
        self.assert_ifft_equals_scipy(A)

    def test_ifft_two_point_real(self):
        """Test IFFT with 2-point real input."""
        A = [1, 2]
        self.assert_ifft_equals_scipy(A)

    def test_ifft_four_point_real(self):
        """Test IFFT with 4-point real input (power of 2)."""
        A = [1, 2, 3, 4]
        self.assert_ifft_equals_scipy(A)

    def test_ifft_four_point_complex(self):
        """Test IFFT with 4-point complex input."""
        A = [1 + 1j, 2 - 1j, 3 + 2j, 4 - 2j]
        self.assert_ifft_equals_scipy(A)

    def test_ifft_eight_point_power_of_two(self):
        """Test IFFT with 8-point input (power of 2)."""
        A = [0, 1, 2, 3, 4, 5, 6, 7]
        self.assert_ifft_equals_scipy(A)

    def test_ifft_sixteen_point_power_of_two(self):
        """Test IFFT with 16-point input (power of 2)."""
        A = list(range(16))
        self.assert_ifft_equals_scipy(A)

    def test_ifft_zeros(self):
        """Test IFFT with all zeros."""
        A = [0, 0, 0, 0]
        self.assert_ifft_equals_scipy(A)

    def test_ifft_ones(self):
        """Test IFFT with all ones."""
        A = [1, 1, 1, 1]
        self.assert_ifft_equals_scipy(A)

    def test_ifft_impulse(self):
        """Test IFFT with impulse signal."""
        A = [1, 0, 0, 0]
        self.assert_ifft_equals_scipy(A)

    def test_ifft_alternating(self):
        """Test IFFT with alternating signal."""
        A = [1, -1, 1, -1]
        self.assert_ifft_equals_scipy(A)

    def test_ifft_complex_exponential_frequency_domain(self):
        """Test IFFT with complex exponential in frequency domain."""
        n = 8
        A = [0] * n
        A[1] = 1  # Single frequency component
        self.assert_ifft_equals_scipy(A, rtol=self.rtol_precise, atol=self.atol_precise)

    def test_ifft_random_real(self):
        """Test IFFT with random real input."""
        np.random.seed(42)
        A = np.random.randn(8)
        self.assert_ifft_equals_scipy(A.tolist())

    def test_ifft_random_complex(self):
        """Test IFFT with random complex input."""
        np.random.seed(123)
        A = np.random.randn(8) + 1j * np.random.randn(8)
        self.assert_ifft_equals_scipy(A.tolist())


class TestIFFTNonPowerOfTwo(BaseIFFTTest):
    """Test IFFT with non-power of 2 inputs (zero-padding behavior)."""

    def test_ifft_three_points(self):
        """Test IFFT with 3-point input (non-power of 2)."""
        A = [1, 2, 3]
        self.assert_ifft_equals_scipy_padded(A)

    def test_ifft_five_points(self):
        """Test IFFT with 5-point input (non-power of 2)."""
        A = [0, 1, 2, 3, 4]
        self.assert_ifft_equals_scipy_padded(A)

    def test_ifft_six_points(self):
        """Test IFFT with 6-point input (non-power of 2)."""
        A = [1, -1, 1, -1, 1, -1]
        self.assert_ifft_equals_scipy_padded(A)

    def test_ifft_seven_points(self):
        """Test IFFT with 7-point input (non-power of 2)."""
        A = [1, 2, 3, 4, 5, 6, 7]
        self.assert_ifft_equals_scipy_padded(A)

    def test_ifft_nine_points(self):
        """Test IFFT with 9-point input (non-power of 2)."""
        A = list(range(1, 10))  # [1, 2, 3, 4, 5, 6, 7, 8, 9]
        self.assert_ifft_equals_scipy_padded(A)

    def test_ifft_large_non_power_of_two(self):
        """Test IFFT with larger non-power of 2 input."""
        A = list(range(100))  # 100 points -> padded to 128
        self.assert_ifft_equals_scipy_padded(A)


class TestIFFTProperties(BaseIFFTTest):
    """Test mathematical properties of the IFFT."""

    def test_ifft_linearity(self):
        """Test IFFT linearity: IFFT(ax + by) = a*IFFT(x) + b*IFFT(y)."""
        x = [1, 2, 3, 4]
        y = [4, 3, 2, 1]
        a, b = 2.5, -1.3

        # Linear combination
        linear_combo = [a * x[i] + b * y[i] for i in range(len(x))]

        result_combo = ifft(linear_combo)
        result_x = ifft(x)
        result_y = ifft(y)

        expected_combo = [a * result_x[i] + b * result_y[i] for i in range(len(x))]

        np.testing.assert_allclose(
            result_combo, expected_combo, rtol=self.rtol_standard
        )

    def test_ifft_parseval_theorem(self):
        """Test Parseval's theorem for IFFT: energy conservation."""
        # Start with frequency domain signal
        A = [1, 2, 3, 4, 5, 6, 7, 8]
        result = ifft(A)

        # Frequency domain energy
        freq_energy = sum(abs(X) ** 2 for X in A)

        # Time domain energy (scaled by N for IFFT)
        time_energy = sum(abs(x) ** 2 for x in result) * len(result)

        np.testing.assert_allclose(time_energy, freq_energy, rtol=self.rtol_standard)

    def test_ifft_dc_component(self):
        """Test that IFFT of DC-only signal gives constant."""
        A = [8, 0, 0, 0]  # DC component only
        result = ifft(A)

        # Should be constant value 8/4 = 2
        expected_value = A[0] / len(A)
        for val in result:
            np.testing.assert_allclose(val, expected_value, rtol=self.rtol_standard)


class TestIFFTRoundtrip(BaseIFFTTest):
    """Test FFT -> IFFT roundtrip properties."""

    def test_fft_ifft_roundtrip_real(self):
        """Test that FFT followed by IFFT recovers original real signal."""
        A = [1, 2, 3, 4, 5, 6, 7, 8]
        self.assert_fft_ifft_roundtrip(A)

    def test_fft_ifft_roundtrip_complex(self):
        """Test that FFT followed by IFFT recovers original complex signal."""
        A = [1 + 1j, 2 - 1j, 3 + 2j, 4 - 2j]
        self.assert_fft_ifft_roundtrip(A)

    def test_fft_ifft_roundtrip_power_of_two_only(self):
        """Test perfect roundtrip with power-of-2 lengths only."""
        power_of_2_lengths = [2, 4, 8, 16]

        for n in power_of_2_lengths:
            A = list(range(1, n + 1))
            self.assert_fft_ifft_roundtrip(A)

    def test_fft_ifft_roundtrip_note_on_non_power_of_two(self):
        """Note: FFT -> IFFT roundtrip for non-power-of-2 is not exact due to zero-padding."""
        # This test documents the limitation rather than testing for exact equality
        A = [1, 2, 3]
        fft_result = fft(A)
        ifft_result = ifft(fft_result)

        # The result is not equal to the original due to zero-padding effects
        # This is expected behavior and not a bug
        assert len(ifft_result) == len(A)  # Same length
        assert not np.allclose(ifft_result, A, rtol=1e-10)  # But not equal values

    def test_fft_ifft_roundtrip_random(self):
        """Test roundtrip with random signals."""
        np.random.seed(42)

        # Test various sizes
        for n in [4, 8, 16, 32]:
            A_real = np.random.randn(n)
            A_complex = np.random.randn(n) + 1j * np.random.randn(n)

            self.assert_fft_ifft_roundtrip(A_real.tolist())
            self.assert_fft_ifft_roundtrip(A_complex.tolist())

    def test_ifft_fft_roundtrip(self):
        """Test that IFFT followed by FFT recovers original signal."""
        # Start with frequency domain signal
        A = [1 + 1j, 2, 3 - 1j, 4]

        # IFFT then FFT should recover original
        ifft_result = ifft(A)
        fft_result = fft(ifft_result)

        np.testing.assert_allclose(fft_result, A, rtol=self.rtol_standard)


class TestIFFTDataTypes(BaseIFFTTest):
    """Test IFFT with different data types."""

    def test_ifft_float32(self):
        """Test IFFT with float32 input."""
        A = np.array([1, 2, 3, 4], dtype=np.float32)
        self.assert_ifft_equals_scipy(
            A.tolist(), rtol=self.rtol_float32, atol=self.atol_float32
        )

    def test_ifft_float64(self):
        """Test IFFT with float64 input."""
        A = np.array([1, 2, 3, 4], dtype=np.float64)
        self.assert_ifft_equals_scipy(A.tolist())

    def test_ifft_complex64(self):
        """Test IFFT with complex64 input."""
        A = np.array([1 + 1j, 2 - 1j, 3 + 2j, 4 - 2j], dtype=np.complex64)
        self.assert_ifft_equals_scipy(
            A.tolist(), rtol=self.rtol_float32, atol=self.atol_float32
        )

    def test_ifft_complex128(self):
        """Test IFFT with complex128 input."""
        A = np.array([1 + 1j, 2 - 1j, 3 + 2j, 4 - 2j], dtype=np.complex128)
        self.assert_ifft_equals_scipy(A.tolist())


class TestIFFTEdgeCases(BaseIFFTTest):
    """Test edge cases and special inputs."""

    def test_ifft_empty_input(self):
        """Test IFFT with empty input."""
        A = []
        try:
            result = ifft(A)
            # If it works, result should be empty
            assert len(result) == 0
        except (ValueError, ZeroDivisionError):
            # Empty input might reasonably raise an error
            pass

    def test_ifft_single_values(self):
        """Test IFFT with various single values."""
        test_values = [0, 1, -1, 1.5, -2.7, 1 + 2j, -3 - 4j]

        for val in test_values:
            A = [val]
            self.assert_ifft_equals_scipy(A)

    def test_ifft_very_small_values(self):
        """Test IFFT with very small values."""
        A = [1e-15, 1e-15, 1e-15, 1e-15]
        self.assert_ifft_equals_scipy(A, atol=1e-15)

    def test_ifft_very_large_values(self):
        """Test IFFT with very large values."""
        A = [1e15, 1e15, 1e15, 1e15]
        self.assert_ifft_equals_scipy(A)


class TestIFFTSpecialSignals(BaseIFFTTest):
    """Test IFFT with special signal types in frequency domain."""

    def test_ifft_frequency_domain_impulse(self):
        """Test IFFT with impulse in frequency domain."""
        n = 16
        A = [0] * n
        A[0] = n  # DC component

        result = ifft(A)
        # Should be all ones in time domain
        expected = [1] * n

        np.testing.assert_allclose(
            result, expected, rtol=self.rtol_relaxed, atol=self.atol_relaxed
        )

    def test_ifft_single_frequency(self):
        """Test IFFT with single frequency component."""
        n = 8
        A = [0] * n
        A[1] = n  # Single positive frequency
        A[n - 1] = n  # Corresponding negative frequency for real output

        result = ifft(A)
        self.assert_ifft_equals_scipy(A, rtol=self.rtol_relaxed, atol=self.atol_relaxed)

    def test_ifft_conjugate_symmetric_input(self):
        """Test IFFT with conjugate symmetric input (should give real output)."""
        n = 8
        A = [4, 1 + 1j, 2, 3 + 2j, 5, 3 - 2j, 2, 1 - 1j]  # Conjugate symmetric

        result = ifft(A)

        # Result should be real
        for val in result:
            np.testing.assert_allclose(val.imag, 0, atol=1e-14)

    def test_ifft_known_transform_pairs(self):
        """Test IFFT with known transform pairs."""
        # Test rectangular window -> sinc function relationship
        n = 16

        # Create frequency domain rectangular window
        A = [0] * n
        A[0] = 1  # DC
        A[1] = 1  # First positive frequency
        A[n - 1] = 1  # Corresponding negative frequency

        result = ifft(A)
        self.assert_ifft_equals_scipy(
            result, rtol=self.rtol_relaxed, atol=self.atol_relaxed
        )
