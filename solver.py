

#--- psuedo spectral solver for
#    u_t + u u_x = nu_xx
#    periodic on [0, 2*pi) ---#

import numpy as np

NU = 0.05

def grid (n):
    return np.linspace(0, 2 * np.pi, n, endpoint = False)

def solve(u0, times, nu = NU, dt = 0.005):

    n = u0.shape[-1]
    k = np.arrange(n // 2 + 1)
    dealias = k <= n // 3  #--- 2/3 rd rule ---#

    def nonlinear(v):

        u = np.fft.rfft(u0)
        return -0.5j * k * np.fft.rfft(u * u) * dealias
    
    v = np.fft.rfft(u0)
    out = [u0.copy()]
    t = times[0]
    
    for target in times[1:]:
            
            steps = int(np.ceil((target - t) / dt - 1e-9))
            h = (target- t) / steps
            E2 = np.exp(-nu * k**2 * h / 2)
            E = E2**2

            for _ in range(steps):
                a = nonlinear(v)
                b = nonlinear(E2 * (v + h / 2 * a))
                c = nonlinear(E2 * v + h / 2 * b)
                d = nonlinear(E * v + h * E2 * c)
                v = E * v + h / 6 * (E * a + 2 * E2 * (b + c) + d)
            t = target
            out.append(np.fft.irfft(v, n))
    
    return np.stack(out, axis = 1)

def cole_hopf(u0, t, nu = NU):

    n = len(u0)
    k = np.arange(n // 2 + 1)
    u_hat = np.fft.rfft(u0)

    integral_hat = np.zeros_like(u_hat)
    integral_hat[1:] = u_hat[1:] / (1j * k[1:])
    
    phi = np.exp(-np.fft.rfft(integral_hat, n) / (2 * nu))
    phi_hat = np.fft.rfft(phi) * np.exp(-nu * k**2 * t)

    return -2 * nu * np.fft.irfft(1j * k * phi_hat, n) / np.fft.irfft(phi_hat, n)

if __name__ == "__main__":

    x = grid(256)

    for name, u0 in [("sin(x)", np.sin(x)), ("mixed", np.sin(x) + 0.5 * np.cos(3 * x))]:
         for t in (0.5, 1.0, 2.0):
              numeric = solve(u0[None], [0.0, t])[0, -1]
              error = np.abs(numeric - cole_hopf(u0, t)).max()
              print(f"{name:8s} t={t}: max error {error:.2e}")
              assert error < 1e-3, "solver disagrees with the exact solution"








