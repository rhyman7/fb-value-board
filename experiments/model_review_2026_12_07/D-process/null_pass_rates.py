"""How often does a change with NO real effect pass the keep rule, or come out as a 'trade-off'
that Ryan could apply? Monte Carlo, read-only. Each test reports m measures on tuning and m on the
holdout; measure noise within a period is correlated (rho), tuning and holdout independent.
Pass = every one of the 2m measures better AND the primary holdout measure better by >= 1 SE.
Near-miss trade-off = better on all but one of the 2m measures (the "11 of 12", "14 of 15" kind)."""
import numpy as np
rng = np.random.default_rng(0)
N = 200_000
for m in (2, 3, 4, 6, 8):
    for rho in (0.3, 0.6, 0.8):
        cov = np.full((m, m), rho) + np.eye(m) * (1 - rho)
        L = np.linalg.cholesky(cov)
        tune = rng.standard_normal((N, m)) @ L.T
        hold = rng.standard_normal((N, m)) @ L.T
        better = np.concatenate([tune < 0, hold < 0], axis=1)   # negative = improvement, z units
        nb = better.sum(1)
        passed = (nb == 2 * m) & (hold[:, 0] <= -1)
        near = (nb == 2 * m - 1)
        print(f"m={m} per period, rho={rho}: P(pass)={passed.mean():.3%}  P(all-but-one better)={near.mean():.3%}  P(pass or near)={(passed|near).mean():.3%}")
# expected false passes in the number of football+basketball tests counted in the findings
for n_tests in (153, 190):
    print(f"\nWith {n_tests} null tests and P(pass) 1%-4%: expected false passes {n_tests*0.01:.1f}-{n_tests*0.04:.1f}")
