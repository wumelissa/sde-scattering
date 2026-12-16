
import numpy as np
import matplotlib.pyplot as plt
import timeit
from scipy.stats import gamma, kstest, ncx2, skewnorm, t
from scipy.optimize import minimize
from tqdm import tqdm

_TINY = 1e-300

def cir_logpdf_ncx2(x, rt, dt, b, a, sigma): # x = future, rt  = current
    x = np.asarray(x, float); rt = np.asarray(rt, float)
    if x.shape != rt.shape: raise ValueError("x and rt must match shape")
    if np.any(x < 0) or np.any(rt < 0):  # outside support
        return np.full_like(x, -1e300, dtype=float)

    eadt = np.exp(-a*dt)
    denom = (sigma**2) * (-np.expm1(-a*dt))             # σ^2(1-e^{-a dt}), stable
    c = (2.0*a) / np.maximum(denom, _TINY)

    df = np.maximum(4.0*a*b/(sigma**2), _TINY)          # = 2(ν+1)
    lam = 2.0*c*rt*eadt
    y   = 2.0*c*x

    logfy = ncx2.logpdf(y, df=df, nc=np.maximum(lam, 0.0))
    logfx = np.log(np.maximum(2.0*c, _TINY)) + logfy
    logfx[~np.isfinite(logfx)] = -1e300
    return logfx

def nll_theta_p(theta, x, rt, dt, p):
    """
    Negative log-likelihood in log-parameterization:
      theta = [log_a, log_b, log_sigma]
    """
    # log_a, log_b, log_sigma = theta
    log_a, log_b = theta
    a = np.exp(log_a)
    b = np.exp(log_b)
    
    # sigma = 2*np.exp(a+b)/p
    sigma = np.sqrt(2*a*b/p)
    # sigma = np.exp(log_sigma)
    # a, b, sigma = theta

    # sanity: avoid degenerate a ~ 0 causing division issues
    if not np.isfinite(a*b*sigma) or a <= 0 or b <= 0 or sigma <= 0:
        return 1e300

    lp = cir_logpdf_ncx2(x, rt, dt, b, a, sigma)
    S = lp.sum()
    if not np.isfinite(S):
        return 1e300
    return -S

def cir_mle_estimate(data_x,data_rt,deltat,p, x0_input, input_method = 'Nelder-Mead'):
    alpha0, b0 = x0_input

    # sigma0 = np.sqrt(2*alpha0*b0/p)
    x0 = (alpha0,b0)

    res = minimize(
            nll_theta_p, x0,
            args=(data_x, data_rt, deltat,p),
            method=input_method,
            # callback=callback_function,
            # Unbounded in log-space (but you can clamp if desired):
            bounds=[(None, None), (None,None),(None, None)])
    return res.x

def cir_transition_cdf(x0, y, kappa, theta, sigma, deltat):
    """
    CIR transition CDF F_dt(y | x0).

    x0 and y can be scalars or arrays.
    If x0 and y are arrays of the same shape, this returns pairwise CDF values.
    """

    x0 = np.maximum(np.asarray(x0, dtype=float), 0.0)
    y = np.maximum(np.asarray(y, dtype=float), 0.0)

    exp_kdt = np.exp(-kappa * deltat)

    c = 2 * kappa / (sigma**2 * (1 - exp_kdt))
    d = 4 * kappa * theta / sigma**2
    lam = 2 * c * x0 * exp_kdt
    z = 2 * c * y

    return ncx2.cdf(z, d, lam)

def simulate_cir_path(n_steps, x0, kappa, theta, sigma, dt, rng=None):
    """
    Exact CIR simulation via noncentral chi-square transitions.
    """
    if rng is None:
        rng = np.random.default_rng()

    if x0 is None:
        x0 = gamma.rvs(
        (2 * kappa * theta) / sigma**2,
        loc=0,
        scale=sigma**2 / (2 * kappa),
        random_state=rng
        )

    x = np.empty(n_steps + 1)
    x[0] = x0
    exp_kdt = np.exp(-kappa * dt)
    c = 2 * kappa / (sigma**2 * (1 - exp_kdt))
    d = 4 * kappa * theta / sigma**2  # dof

    for t in range(n_steps):
        lam = 2 * c * x[t] * exp_kdt
        z = ncx2.rvs(d, lam, random_state=rng)
        x[t+1] = z / (2 * c)
    return x

def simulate_cir_paths(n_steps, n_paths, x0, kappa, theta, sigma, dt, rng=None):
    """
    Exact CIR simulation via noncentral chi-square transitions.

    Returns
    -------
    x : ndarray, shape (n_paths, n_steps + 1)
        Simulated CIR paths.
    """
    if rng is None:
        rng = np.random.default_rng()

    if x0 is None:
        x0 = gamma.rvs(
        (2 * kappa * theta) / sigma**2,
        loc=0,
        scale=sigma**2 / (2 * kappa), size = n_paths,
        random_state=rng
        )

    x = np.empty((n_paths, n_steps + 1))
    x[:, 0] = x0

    exp_kdt = np.exp(-kappa * dt)
    c = 2 * kappa / (sigma**2 * (1 - exp_kdt))
    d = 4 * kappa * theta / sigma**2  # degrees of freedom

    for t in range(n_steps):
        lam = 2 * c * x[:, t] * exp_kdt
        z = ncx2.rvs(d, lam, size=n_paths, random_state=rng)
        x[:, t + 1] = z / (2 * c)

    return x
