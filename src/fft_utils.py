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


def _omega(n):
    """
    Compute the nth root of unity raised to the power of k.
    This is used in the FFT algorithm to combine results from even and odd parts.

    Parameters:
        n : int, number of points in the FFT
        k : int, exponent

    Returns:
        complex number representing the nth root of unity raised to the power of k
    """

    return np.exp(-2 * np.pi * 1j / n)
