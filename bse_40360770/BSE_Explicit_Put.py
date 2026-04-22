import numpy as np
import numba as nb

@njit
def bse_exp_put(sigma, risk_free_rate, time_to_exp, K, N, spatial_step, S0):
    Smax = max(3 * K, 2.5 * S0)

    M = int(Smax / spatial_step)
    delta_t = time_to_exp / N  # delta T
    t = np.linspace(0, time_to_exp, N + 1)  # Time axis N+1 points from t=0 to t=T
    S = np.linspace(0, Smax, M + 1)  # Stock price axis M+1 points from S=0 S=Smax

    # Setting up the boundaries where the value of the option will be V(t_k, S_i)
    grid = np.zeros((N + 1, M + 1), dtype=np.float64)

    for i in range(grid.shape[1]):
        grid[N, i] = max(K - (spatial_step * i), 0)

    for k in range(grid.shape[0]):
        grid[k, 0] = K * np.exp(-risk_free_rate * (time_to_exp - t[k]))

    # Set right Boundary Condition
    for i in range(grid.shape[0]):
        grid[i, -1] = 0

    A = np.zeros(M + 1, dtype=np.float64)
    B = np.zeros(M + 1, dtype=np.float64)
    C = np.zeros(M + 1, dtype=np.float64)
    # Calculate A_ki B_ki C_ki

    for j in range(1, M):
        A[j] = 0.5 * delta_t * (sigma ** 2 * j ** 2 - risk_free_rate * j)
        B[j] = 1 - delta_t * (sigma ** 2 * j ** 2 + risk_free_rate)
        C[j] = 0.5 * delta_t * (sigma ** 2 * j ** 2 + risk_free_rate * j)

    for k in range(N - 1, -1, -1):
        for i in range(1, M):
            grid[k, i] = (
                    A[i] * grid[k + 1, i - 1] +
                    B[i] * grid[k + 1, i] +
                    C[i] * grid[k + 1, i + 1]
            )
    return grid, t, S
