import numpy as np
import scipy.fft as fft


class SpectralMethods:
    @staticmethod
    def fourier_derivative_1d(u, L, order: int = 1):
        """
        Computes the spatial derivative of periodic u using the Fourier Spectral Method.
        Properly zeroes the Nyquist mode for odd derivatives on even grids to prevent
        imaginary aliasing asymmetry.
        """
        if order < 1:
            raise ValueError("Derivative order must be a positive integer.")
        u_arr = np.asarray(u, dtype=float)
        N = len(u_arr)
        u_hat = fft.fft(u_arr)

        k = (2 * np.pi / L) * fft.fftfreq(N, d=1.0 / N)
        ik_pow = (1j * k) ** order

        # Zero the Nyquist mode for odd derivatives on even-length grids
        if N % 2 == 0 and order % 2 == 1:
            ik_pow[N // 2] = 0.0

        du_dx = np.real(fft.ifft(ik_pow * u_hat))
        return du_dx
