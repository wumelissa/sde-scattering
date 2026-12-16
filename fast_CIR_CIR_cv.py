
import os
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import curve_fit
from scipy.stats import ecdf, gamma

from process.autocorr import calculate_acf_parallel
from process.dcs import singleExponential
from process.cir import simulate_cir_paths, cir_transition_cdf


# ============================================================
# Configuration
# ============================================================

tof_header = 'MP'
num_pls = 1000
mean_arr = np.array([0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08])
cv = 0.07

num_opt_reps = 100

sim_seed_arr = np.arange(1995,1996)
sim_boot_seed = 8225
sim_boot_end = sim_boot_seed + num_opt_reps - 1

base_direc_short = f'./short_sim_cv/'
base_direc_long = f'./long_sim_cv/'

dt = 1e-6
ntpts = 90000
sim_tpts = 200

B = 10000

num_cir_reps = 1000

seed_boot = 123

gamma_seed = 123
n_baseline = 1000

p0 = (0.2, 1e-5)
bounds = ([0, 0], [np.inf, np.inf])

num_workers = 20

# If True, save all CIR paths to a separate memory-mapped .npy file.
SAVE_CIR_PATHS = False


# ============================================================
# Wasserstein calculation
# ============================================================

def calculate_w1(samples, x0, kappa, theta, sigma, tau):

    emp_cdf = ecdf(samples)

    x_max = max(np.max(samples), theta, x0, 1e-12)

    for _ in range(100):
        cdf_max = cir_transition_cdf(
            x0, x_max, kappa, theta, sigma, tau
        )
        if np.isfinite(cdf_max) and cdf_max >= 1 - 1e-9:
            break
        x_max *= 2
    else:
        raise RuntimeError("Failed to extend CIR support")

    support = np.linspace(0, x_max, 20000)

    empirical_cdf = emp_cdf.cdf.evaluate(support)

    param_cdf = cir_transition_cdf(
        x0, support, kappa, theta, sigma, tau
    )

    return np.trapezoid(
        np.abs(empirical_cdf - param_cdf),
        support
    )


# ============================================================
# CIR worker
# ============================================================

def cir_worker(args):

    (repidx, child_seed, B, sim_tpts, x0,
     kappa, theta, sigma, dt, paths_file, gamma_quantiles) = args

    rng = np.random.default_rng(child_seed)

    cir_paths = simulate_cir_paths(
        sim_tpts - 1,
        B,
        x0,
        kappa,
        theta,
        sigma,
        dt,
        rng=rng
    )

    w1 = np.empty(sim_tpts - 1)
    w1_gamma = np.empty(sim_tpts - 1)

    for tptidx in range(1, sim_tpts):

        samples = cir_paths[:, tptidx]
        tau = dt * tptidx

        w1[tptidx - 1] = calculate_w1(
            samples, x0, kappa, theta, sigma, tau
        )

        # Empirical vs. stationary Gamma W1 via matched quantiles.
        w1_gamma[tptidx - 1] = np.mean(
            np.abs(np.sort(samples) - gamma_quantiles)
        )

    # Optional: write directly to disk, not to the parent process.
    if paths_file is not None:
        paths_memmap = np.load(paths_file, mmap_mode='r+')
        paths_memmap[repidx, :, :] = cir_paths
        paths_memmap.flush()
        del paths_memmap

    return repidx, w1, w1_gamma, cir_paths.mean(axis=0), cir_paths.var(axis=0)


# ============================================================
# Optical worker
# ============================================================

def optical_worker(args):

    (repidx, intensity_rep, sim_tpts,
     x0, kappa, theta, sigma, dt) = args

    w1 = np.empty(sim_tpts - 1)

    for tptidx in range(1, sim_tpts):

        samples = intensity_rep[:, tptidx]
        tau = dt * tptidx

        w1[tptidx - 1] = calculate_w1(
            samples, x0, kappa, theta, sigma, tau
        )

    return repidx, w1


# ============================================================
# Main
# ============================================================

def main(sim_seed):

    for mean_val in mean_arr:
        mean_val_label = f"{mean_val:.4e}"

        filename = (f'{base_direc_long}'
            f"{tof_header}_realizations_dist_mean_{mean_val_label}_"
            f"cv_{cv:.4e}_"
            f"seed{sim_seed}_boot{sim_boot_seed}_{num_pls}pls.npz")

        with np.load(filename) as data:
            intensities = data['intensity']

        acf, taus = calculate_acf_parallel(
            intensities.squeeze(),
            dt,
            ntpts * dt,
            max_lag=1e-3,
            disable_tqdm=True)

        popt, _ = curve_fit(
            singleExponential,
            taus,
            acf.mean(axis=0).squeeze(),
            p0=p0,
            bounds=bounds)

        kappa = float(1 / popt[1])
        theta = float(intensities.mean())
        sigma = float(np.sqrt(2 * kappa * theta))

        x0 = float(intensities[0, 0, 0])

        del intensities

        # ----------------------------------------------------
        # CIR W1
        # ----------------------------------------------------

        ss_boot = np.random.SeedSequence(seed_boot)
        child_seeds = ss_boot.spawn(num_cir_reps)

        w1_cir = np.empty((num_cir_reps, sim_tpts - 1))
        w1_cir_gamma = np.empty((num_cir_reps, sim_tpts - 1))
        cir_mean_reps = np.empty((num_cir_reps, sim_tpts ))
        cir_var_reps = np.empty((num_cir_reps, sim_tpts ))

        # Stationary CIR distribution: Gamma(shape, scale).
        shape = 2.0 * kappa * theta / sigma**2
        scale = sigma**2 / (2.0 * kappa)

        # Midpoint Gamma quantiles, computed once per SDS and shared with workers.
        u = (np.arange(B) + 0.5) / B
        gamma_quantiles = gamma.ppf(u, a=shape, scale=scale)

        # Finite-sample stationary W1 reference distribution.
        rng_gamma = np.random.default_rng(gamma_seed)
        w1_baseline = np.empty(n_baseline)
        for i in range(n_baseline):
            gamma_samples = rng_gamma.gamma(shape, scale, size=B)
            w1_baseline[i] = np.mean(
                np.abs(np.sort(gamma_samples) - gamma_quantiles))

        stationary_w1_mean = np.mean(w1_baseline)
        stationary_w1_threshold = np.percentile(w1_baseline, 95)

        paths_file = None

        if SAVE_CIR_PATHS:
            paths_file = (
                f'{base_direc_long}'
                f'{tof_header}_mean_{mean_val_label}_CIR_paths.npy'
            )

            arr = np.lib.format.open_memmap(
                paths_file,
                mode='w+',
                dtype=np.float64,
                shape=(num_cir_reps, B, sim_tpts)
            )
            del arr

        cir_args = (
            (
                repidx,
                child_seeds[repidx],
                B,
                sim_tpts,
                x0,
                kappa,
                theta,
                sigma,
                dt,
                paths_file,
                gamma_quantiles
            )
            for repidx in range(num_cir_reps)
        )

        with ProcessPoolExecutor(max_workers=num_workers) as executor:

            results = executor.map(
                cir_worker,
                cir_args,
                chunksize=1
            )

            for repidx, w1, w1_gamma, cir_mean_rep_tmp, cir_var_rep_tmp in tqdm(
                results,
                total=num_cir_reps,
                desc=f'Var {mean_val_label} CIR'
            ):
                w1_cir[repidx, :] = w1
                w1_cir_gamma[repidx, :] = w1_gamma
                cir_mean_reps[repidx,:] = cir_mean_rep_tmp
                cir_var_reps[repidx,:] = cir_var_rep_tmp

        # Overall mean across all CIR paths and repetitions
        cir_mean = cir_mean_reps.mean(axis=0)

        # Overall variance across all CIR paths and repetitions
        cir_var = cir_var_reps.mean(axis=0) + cir_mean_reps.var(axis=0)

        # ----------------------------------------------------
        # Optical W1
        # ----------------------------------------------------

        short_filename = (
            f'{base_direc_short}'
            f'{tof_header}_realizations_dist_mean_{mean_val_label}_'
            f'cv_{cv:.4e}_'
            f'seed{sim_seed}_boot{sim_boot_seed}_to_{sim_boot_end}_{num_pls}pls.npz')

        with np.load(short_filename) as data:
            intensities = data['intensity']

        assert intensities.shape[0] >= num_opt_reps
        assert intensities.shape[2] >= sim_tpts

        w1_opt = np.empty((num_opt_reps, sim_tpts - 1))

        opt_args = (
            (
                repidx,
                intensities[repidx, :, :sim_tpts],
                sim_tpts,
                x0,
                kappa,
                theta,
                sigma,
                dt
            )
            for repidx in range(num_opt_reps)
        )

        with ProcessPoolExecutor(max_workers=num_workers) as executor:

            results = executor.map(
                optical_worker,
                opt_args,
                chunksize=1
            )

            for repidx, w1 in tqdm(
                results,
                total=num_opt_reps,
                desc=f'Var {mean_val_label} Optical'
            ):
                w1_opt[repidx, :] = w1

        intensities_mean = intensities.mean(axis = (0,1))
        intensities_var = intensities.var(axis = (0,1))

        del intensities

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        save_filename = (
            f'{base_direc_long}'
            f'{tof_header}_mean_{mean_val_label}_'
            f'cv_{cv:.4e}_seed_{sim_seed}_CIR_CIR_base.npz')

        np.savez(
            save_filename,
            w1_cir=w1_cir,
            w1_cir_gamma=w1_cir_gamma,
            w1_baseline=w1_baseline,
            stationary_w1_mean=stationary_w1_mean,
            stationary_w1_threshold=stationary_w1_threshold,
            w1_opt=w1_opt,
            short_filename=short_filename,
            filename=filename,
            taus=taus,
            acf=acf,
            kappa=kappa,
            theta=theta,
            sigma=sigma,
            cir_mean = cir_mean, 
            cir_var = cir_var,
            intensities_mean = intensities_mean,
            intensities_var = intensities_var,
            cir_paths_file=paths_file if paths_file else ''
        )

        print(f'Saved {save_filename}')


if __name__ == '__main__':
    for sim_seed in sim_seed_arr:
        main(sim_seed)
