import numpy as np


def _next_power_of_2(n):
    """
    Find the next power of 2 greater than or equal to n.

    Parameters:
        n : int, input number

    Returns:
        int, next power of 2 >= n
    """

    if n <= 0:
        return 1
    if (n & (n - 1)) == 0:
        return n  # Already a power of 2

    power = 1
    while power < n:
        power <<= 1
    return power


def _omega(n, inverse=False):
    """
    Compute the nth root of unity raised to the power of k.
    This is used in the FFT algorithm to combine results from even and odd parts.

    Parameters:
        n : int, number of points in the FFT
        k : int, exponent
        inverse : bool, if True computes the inverse root of unity

    Returns:
        complex number representing the nth root of unity raised to the power of k
    """
    expr = -2 * np.pi * 1j / n
    if inverse:
        return np.exp(-expr)

    return np.exp(expr)


def _validate_and_pad_input(A):
    """
    Validate and pad the input signal A to ensure it is a 1D array of the correct shape.

    Parameters:
        A : array-like input signal

    Returns:
        A tuple containing:
        - A_padded : array-like, padded input signal
        - n : int, original length of the input signal
        - n_padded : int, length of the padded signal (next power of 2)
    """

    if not isinstance(A, np.ndarray):
        A = np.array(A)

    if len(A.shape) != 1:
        raise ValueError("Input signal must be a 1D array.")
    if len(A) == 0:
        raise ValueError("Input signal cannot be empty.")

    n = len(A)
    n_padded = _next_power_of_2(n)

    # Pad or truncate the signal as needed
    if len(A) < n_padded:
        A_padded = np.zeros(n_padded, dtype=A.dtype)
        A_padded[: len(A)] = A
    elif len(A) > n_padded:
        A_padded = A[:n_padded]
    else:
        A_padded = A.copy()

    return A_padded, n, n_padded
