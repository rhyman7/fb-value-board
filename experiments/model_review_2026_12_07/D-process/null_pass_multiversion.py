"""Null pass rate when a test tries k versions (correlated with each other, rho_v) and takes the one that passes
tuning with the best primary measure to the holdout, and when the 'holdout' has already been read by earlier tests
(modelled as a holdout correlated rho_h with tuning noise). m measures per period, within-period correlation rho.
Read-only Monte Carlo; numbers are rates per test with NO real effect."""
import numpy as np
rng = np.random.default_rng(1); N = 100_000
def sim(m=4, rho=0.6, k=1, rho_v=0.5, rho_h=0.0):
    cm = np.full((m, m), rho) + np.eye(m) * (1 - rho); L = np.linalg.cholesky(cm)
    def draw(shared=None):
        z = rng.standard_normal((N, k, m)) @ L.T
        common = rng.standard_normal((N, 1, m)) @ L.T
        return np.sqrt(rho_v) * common + np.sqrt(1 - rho_v) * z
    tune = draw()
    hold_ind = draw()
    hold = np.sqrt(rho_h) * tune + np.sqrt(1 - rho_h) * hold_ind
    ok_t = (tune < 0).all(2)                                  # versions passing tuning
    score = np.where(ok_t, tune[:, :, 0], np.inf); pick = score.argmin(1)
    any_t = ok_t.any(1)
    h = hold[np.arange(N), pick]
    passed = any_t & (h < 0).all(1) & (h[:, 0] <= -1)
    nb = (np.concatenate([tune[np.arange(N), pick], h], 1) < 0).sum(1)
    near = any_t & ~passed & (nb >= 2 * m - 1)
    return passed.mean(), near.mean()
for k in (1, 3, 7):
    for rho_h in (0.0, 0.3):
        p, n = sim(k=k, rho_h=rho_h)
        print(f"m=4 rho=0.6 versions k={k} holdout-reuse rho_h={rho_h}: P(pass)={p:.2%}  P(near-miss trade-off)={n:.2%}")
