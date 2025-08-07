import pytest
import numpy as np

from fourier_transform.multiplication import (
    multiply_polynomials_fast,
    multiply_polynomials_slow,
)


class TestMultiplicationSlow:
    def test_simple_multiplication(self):
        # Test (x + 1) * (x + 1) = x^2 + 2x + 1
        A = [1, 1]  # 1 + x
        B = [1, 1]  # 1 + x
        result = multiply_polynomials_slow(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_array_equal(result, expected)

    def test_multiplication_with_zero_polynomial(self):
        A = [1, 2, 3]
        B = [0]
        result = multiply_polynomials_slow(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_array_equal(result, expected)

    def test_multiplication_with_single_coefficient(self):
        A = [5]
        B = [3]
        result = multiply_polynomials_slow(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_array_equal(result, expected)

    def test_different_length_polynomials(self):
        # Test (2 + 3x) * (1 + x + x^2)
        A = [2, 3]  # 2 + 3x
        B = [1, 1, 1]  # 1 + x + x^2
        result = multiply_polynomials_slow(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_array_equal(result, expected)

    def test_numpy_array_input(self):
        A = np.array([1, 2])
        B = np.array([3, 4])
        result = multiply_polynomials_slow(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_array_equal(result, expected)

    def test_complex_coefficients(self):
        A = [1 + 1j, 2]
        B = [1, 1j]
        result = multiply_polynomials_slow(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_array_equal(result, expected)

    def test_commutativity(self):
        A = [1, 2, 3]
        B = [4, 5]
        result1 = multiply_polynomials_slow(A, B)
        result2 = multiply_polynomials_slow(B, A)
        np.testing.assert_array_equal(result1, result2)

    def test_large_polynomials_vs_numpy(self):
        """Test larger polynomials against NumPy's implementation."""
        np.random.seed(42)  # For reproducible results
        A = np.random.rand(20)
        B = np.random.rand(15)
        result = multiply_polynomials_slow(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_allclose(result, expected, rtol=1e-15)

    def test_empty_polynomial(self):
        A = []
        B = [1, 2]
        with pytest.raises((IndexError, ValueError)):
            multiply_polynomials_slow(A, B)

    def test_identity_multiplication(self):
        # Multiply by 1 (polynomial [1])
        A = [1, 2, 3]
        B = [1]
        result = multiply_polynomials_slow(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_array_equal(result, expected)

    def test_negative_coefficients(self):
        A = [-1, 2, -3]
        B = [4, -5]
        result = multiply_polynomials_slow(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_array_equal(result, expected)

    def test_floating_point_coefficients(self):
        A = [1.5, 2.7, 3.14]
        B = [0.5, 1.1]
        result = multiply_polynomials_slow(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_allclose(result, expected, rtol=1e-15)


class TestMultiplicationFast:
    def test_simple_multiplication(self):
        # Test (x + 1) * (x + 1) = x^2 + 2x + 1
        A = [1, 1]  # 1 + x
        B = [1, 1]  # 1 + x
        result = multiply_polynomials_fast(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_multiplication_with_zero_polynomial(self):
        A = [1, 2, 3]
        B = [0]
        result = multiply_polynomials_fast(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_multiplication_with_single_coefficient(self):
        A = [5]
        B = [3]
        result = multiply_polynomials_fast(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_different_length_polynomials(self):
        # Test (2 + 3x) * (1 + x + x^2)
        A = [2, 3]  # 2 + 3x
        B = [1, 1, 1]  # 1 + x + x^2
        result = multiply_polynomials_fast(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_numpy_array_input(self):
        A = np.array([1, 2])
        B = np.array([3, 4])
        result = multiply_polynomials_fast(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_complex_coefficients(self):
        A = [1 + 1j, 2]
        B = [1, 1j]
        result = multiply_polynomials_fast(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_commutativity(self):
        A = [1, 2, 3]
        B = [4, 5]
        result1 = multiply_polynomials_fast(A, B)
        result2 = multiply_polynomials_fast(B, A)
        np.testing.assert_allclose(result1, result2, rtol=1e-10)

    def test_comparison_with_slow_method(self):
        """Test that fast and slow methods give the same results."""
        A = [1, 2, 3, 4]
        B = [5, 6, 7]
        fast_result = multiply_polynomials_fast(A, B)
        slow_result = multiply_polynomials_slow(A, B)
        np.testing.assert_allclose(fast_result, slow_result, rtol=1e-10)

    def test_large_polynomials_vs_numpy(self):
        """Test larger polynomials against NumPy's implementation."""
        np.random.seed(42)  # For reproducible results
        A = np.random.rand(50)
        B = np.random.rand(30)
        result = multiply_polynomials_fast(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_empty_polynomial(self):
        A = []
        B = [1, 2]
        with pytest.raises((IndexError, ValueError)):
            multiply_polynomials_fast(A, B)

    def test_identity_multiplication(self):
        # Multiply by 1 (polynomial [1])
        A = [1, 2, 3]
        B = [1]
        result = multiply_polynomials_fast(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_negative_coefficients(self):
        A = [-1, 2, -3]
        B = [4, -5]
        result = multiply_polynomials_fast(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_floating_point_coefficients(self):
        A = [1.5, 2.7, 3.14]
        B = [0.5, 1.1]
        result = multiply_polynomials_fast(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_power_of_two_lengths(self):
        """Test with polynomial lengths that are powers of 2 (optimal for FFT)."""
        A = np.random.rand(16)
        B = np.random.rand(8)
        result = multiply_polynomials_fast(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_very_large_polynomials(self):
        """Test with very large polynomials where FFT should be much faster."""
        np.random.seed(123)
        A = np.random.rand(1000)
        B = np.random.rand(500)
        result = multiply_polynomials_fast(A, B)
        expected = np.polymul(A, B)
        np.testing.assert_allclose(result, expected, rtol=1e-8)
