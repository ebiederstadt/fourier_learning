import numpy as np
from numpy.typing import ArrayLike

from fourier_transform.fft import ifft, fft


def multiply_polynomials_slow(A: ArrayLike, B: ArrayLike) -> ArrayLike:
    """
    Multiply two polynomials A and B using the naive O(n^2) method.

    Parameters:
        A : array-like, coefficients of the first polynomial
        B : array-like, coefficients of the second polynomial

    Returns:
        C : array-like, coefficients of the resulting polynomial after multiplication
    """

    # Make sure the input polynomials are numpy arrays
    A = np.asarray(A)
    B = np.asarray(B)

    if A.ndim != 1 or B.ndim != 1:
        raise ValueError("Input polynomials must be 1-dimensional arrays.")

    if len(A) == 0 or len(B) == 0:
        raise ValueError("Input polynomials cannot be empty.")

    n = len(A)
    m = len(B)
    C = np.zeros(n + m - 1, dtype=A.dtype)

    for i in range(n):
        for j in range(m):
            C[i + j] += A[i] * B[j]

    return C


def multiply_polynomials_fast(A: ArrayLike, B: ArrayLike) -> ArrayLike:
    """
    Multiply two polynomials A and B using the Fast Fourier Transform (FFT) method.

    Parameters:
        A : array-like, coefficients of the first polynomial
        B : array-like, coefficients of the second polynomial

    Returns:
        C : array-like, coefficients of the resulting polynomial after multiplication
    """

    # Make sure the input polynomials are numpy arrays
    A = np.asarray(A)
    B = np.asarray(B)

    if A.ndim != 1 or B.ndim != 1:
        raise ValueError("Input polynomials must be 1-dimensional arrays.")

    if len(A) == 0 or len(B) == 0:
        raise ValueError("Input polynomials cannot be empty.")

    n = len(A)
    m = len(B)

    # The result will have length n + m - 1
    result_length = n + m - 1

    # Pad both polynomials to the same length (at least result_length for proper convolution)
    # Use next power of 2 for better FFT performance
    padded_length = 2 ** int(np.ceil(np.log2(result_length)))

    A_padded = np.zeros(padded_length, dtype=A.dtype)
    B_padded = np.zeros(padded_length, dtype=B.dtype)

    A_padded[:n] = A
    B_padded[:m] = B

    A_fft = fft(A_padded)
    B_fft = fft(B_padded)

    C_fft = A_fft * B_fft

    # Compute the inverse FFT to get the coefficients of the resulting polynomial
    C = ifft(C_fft)

    # Return only the meaningful coefficients (trim to result_length)
    # For real inputs, return real part only; for complex inputs, return full complex result
    if np.iscomplexobj(A) or np.iscomplexobj(B):
        return C[:result_length]
    else:
        return C.real[:result_length]
