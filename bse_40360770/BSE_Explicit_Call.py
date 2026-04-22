import numpy as np
import numba as nb

@nb.njit()
def bse_exp_call(sigma, risk_free_rate, time_to_exp, strike, num_steps, spatial_step, spot, option_type="Call"):
    s_max = max(3 * strike, 2.5 * spot)
    num_prices = int(s_max / spatial_step)
    delta_t = time_to_exp / num_steps

    t = np.linspace(0, time_to_exp, num_steps + 1)
    s = np.linspace(0, s_max, num_prices + 1)
    grid =  np.zeros((num_steps + 1, num_prices + 1), dtype=np.float64)

    # Terminal condition
    for i in range(grid.shape[1]):
        grid[num_steps, i] = max(spatial_step * i - strike, 0)

    # right boundary condition
    for j in range(grid.shape[0]):
        grid[j, -1] = s_max - strike * np.exp(-risk_free_rate * (time_to_exp - t[j]))

    a = np.zeros(num_prices + 1, dtype=np.float64)
    b = np.zeros(num_prices + 1, dtype=np.float64)
    c = np.zeros(num_prices + 1, dtype=np.float64)

    for j in range(1, num_prices):
        a[j] = 0.5 * delta_t * (sigma**2 * j**2 - risk_free_rate * j)
        b[j] = 1 - delta_t * (sigma**2 * j**2 + risk_free_rate)
        c[j] = 0.5 * delta_t * (sigma**2 * j**2 + risk_free_rate * j)

    for k in range(num_steps - 1, -1, -1):
        for i in range(1, num_prices):
            grid[k, i] = (
                a[i] * grid[k + 1, i - 1]
                + b[i] * grid[k + 1, i]
                + c[i] * grid[k + 1, i + 1]
            )

    return grid, t, s