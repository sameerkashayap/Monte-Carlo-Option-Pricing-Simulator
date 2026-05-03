import numpy as np


class MonteCarloOptionPricer:
    """
    Monte Carlo option pricer using Geometric Brownian Motion.

    Simulates n_simulations price paths, each over n_steps time steps,
    then computes risk-neutral discounted expected payoffs.
    """

    def __init__(self, S0, K, T, r, sigma, n_simulations=10000, n_steps=252):
        self.S0 = float(S0)
        self.K = float(K)
        self.T = float(T)
        self.r = float(r)
        self.sigma = float(sigma)
        self.n_simulations = int(n_simulations)
        self.n_steps = int(n_steps)
        self.dt = self.T / self.n_steps
        self.paths = None

    def simulate_paths(self, seed=None, antithetic=False):
        """Generate price paths via vectorized Geometric Brownian Motion."""
        if seed is not None:
            np.random.seed(seed)

        if antithetic:
            half = self.n_simulations // 2
            Z_half = np.random.standard_normal((half, self.n_steps))
            Z = np.vstack([Z_half, -Z_half])
            if Z.shape[0] < self.n_simulations:
                extra = np.random.standard_normal((self.n_simulations - Z.shape[0], self.n_steps))
                Z = np.vstack([Z, extra])
        else:
            Z = np.random.standard_normal((self.n_simulations, self.n_steps))

        paths = np.zeros((self.n_simulations, self.n_steps + 1))
        paths[:, 0] = self.S0

        drift = (self.r - 0.5 * self.sigma ** 2) * self.dt
        diffusion = self.sigma * np.sqrt(self.dt)

        # Vectorized GBM
        increments = np.exp(drift + diffusion * Z)
        paths[:, 1:] = self.S0 * np.cumprod(increments, axis=1)

        self.paths = paths
        return paths

    def _ensure_paths(self):
        if self.paths is None:
            self.simulate_paths()

    def price_european_call(self):
        self._ensure_paths()
        S_T = self.paths[:, -1]
        payoffs = np.maximum(S_T - self.K, 0.0)
        discount = np.exp(-self.r * self.T)
        price = discount * np.mean(payoffs)
        std_err = discount * np.std(payoffs, ddof=1) / np.sqrt(self.n_simulations)
        return price, std_err

    def price_european_put(self):
        self._ensure_paths()
        S_T = self.paths[:, -1]
        payoffs = np.maximum(self.K - S_T, 0.0)
        discount = np.exp(-self.r * self.T)
        price = discount * np.mean(payoffs)
        std_err = discount * np.std(payoffs, ddof=1) / np.sqrt(self.n_simulations)
        return price, std_err

    def price_asian_call(self):
        """Arithmetic-average Asian call (path-dependent)."""
        self._ensure_paths()
        avg_price = np.mean(self.paths, axis=1)
        payoffs = np.maximum(avg_price - self.K, 0.0)
        return float(np.exp(-self.r * self.T) * np.mean(payoffs))

    def price_asian_put(self):
        self._ensure_paths()
        avg_price = np.mean(self.paths, axis=1)
        payoffs = np.maximum(self.K - avg_price, 0.0)
        return float(np.exp(-self.r * self.T) * np.mean(payoffs))

    def price_barrier_call(self, barrier, barrier_type="up-and-out"):
        """Knock-out / knock-in barrier call."""
        self._ensure_paths()
        S_T = self.paths[:, -1]

        if barrier_type == "up-and-out":
            valid = np.max(self.paths, axis=1) < barrier
        elif barrier_type == "down-and-out":
            valid = np.min(self.paths, axis=1) > barrier
        elif barrier_type == "up-and-in":
            valid = np.max(self.paths, axis=1) >= barrier
        elif barrier_type == "down-and-in":
            valid = np.min(self.paths, axis=1) <= barrier
        else:
            raise ValueError(f"Unknown barrier type: {barrier_type}")

        payoffs = np.where(valid, np.maximum(S_T - self.K, 0.0), 0.0)
        return float(np.exp(-self.r * self.T) * np.mean(payoffs))