import numpy as np

from .fft_utils import _omega, _validate_and_pad_input


def fft(A):
    """
    Compute the Fast Fourier Transform (FFT) of a signal.
    The FFT is an efficient method to compute the DFT (Discrete Fourier Transform) of a sequence.
    It converts a polynomial represented by its coefficients into one represented by samples.
    This makes multiplication of polynomials much faster.

    The FFT uses the roots of unity. When squared, the number of roots will collapse in half,
    resulting in an efficient divide-and-conquer algorithm. This collapsing property is due to the
    fact that the roots of unity are complex, meaning i^2 = -i^2 = -1.

    Parameters:
    A : array-like input signal

    Returns:
    V : array-like output signal, the FFT of A
    """

    A_padded, n, n_padded = _validate_and_pad_input(A)

    w = _omega(n_padded)
    result = _fft_impl(A_padded, n_padded, w)

    # If user specified n and it's different from n_padded, return only n points
    if n != n_padded:
        return result[:n]

    return result


def _fft_impl(A, n, w):
    """
    Internal implementation of the FFT algorithm.
    This function is used to compute the FFT of a signal A.

    Parameters:
        A : array-like input signal
        n : int, number of points in the FFT. Must be a power of 2.
        w : complex number, nth root of unity

    Returns:
        V : array-like output signal, the FFT of A
    """

    # Base case: if n is 1, then we simply return the input
    if n == 1:
        return A

    # Divide into even and odd parts
    A_even = A[0::2]
    A_odd = A[1::2]

    # Conquer step: recursively compute FFT of even and odd parts
    V_even = _fft_impl(A_even, n // 2, w * w)
    V_odd = _fft_impl(A_odd, n // 2, w * w)

    # Combine step: use the results of the even and odd parts to compute the FFT
    V = np.zeros(n, dtype=complex)
    for i in range(0, n // 2):
        V[i] = V_even[i] + w**i * V_odd[i]
        V[n // 2 + i] = V_even[i] - w**i * V_odd[i]

    return V


def ifft(A):
    """
    Compute the Inverse Fast Fourier Transform (IFFT) of a signal.

    Parameters:
    A : array-like input signal

    Returns:
    result : array-like output signal, the IFFT of A
    """

    A_padded, n, n_padded = _validate_and_pad_input(A)

    # The IFFT is the same, just need to scale by N and use the complex conjugate of the roots of unity
    w = _omega(n_padded, inverse=True)
    result = _fft_impl(A_padded, n_padded, w)

    # Ensure result is complex type for division
    result = result.astype(complex)
    result /= n_padded

    # If user specified n and it's different from n_padded, return only n points
    if n != n_padded:
        return result[:n]

    return result


if __name__ == "__main__":
    # Example input signal (non-power of 2 length)
    A = np.array([0, 1, 2, 3, 4])  # Length 5, not a power of 2
    print(f"Original signal: {A}")
    print(f"Signal length: {len(A)}")

    # Compute FFT (automatically handles non-power of 2)
    V = fft(A)
    print(f"FFT Result: {V}")
    print(f"FFT length: {len(V)}")

    # Example with power of 2 signal
    A_pow2 = np.array([0, 1, 2, 3, 4, 5, 6, 7])  # Length 8, power of 2
    V_pow2 = fft(A_pow2)
    print(f"\nPower of 2 signal: {A_pow2}")
    print(f"FFT Result: {V_pow2}")

    # Example with explicit n parameter
    V_explicit = fft([1, 2, 3], n=8)  # Zero-pad to length 8
    print(f"\nExplicit n=8: {V_explicit}")
