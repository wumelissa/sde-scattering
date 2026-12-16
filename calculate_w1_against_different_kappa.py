#%%

import numpy as np
import matplotlib.pyplot as plt
from process.autocorrelate import calculate_acf_parallel

from scipy.optimize import curve_fit
from process.dcs import singleExponential

from process.cir import simulate_cir_paths, cir_transition_cdf
from scipy.stats import ecdf
from tqdm import tqdm

#%%

sds = 20
tof_header = 'MP'

dt = 1e-6 # timestep

num_opt_reps = 200
sim_seed = 1995
boot_seed = 8225
boot_end = boot_seed + num_opt_reps - 1

B = 10000 # number of cir paths to simulate

num_cir_reps = 1000
sim_tpts = 400

seed_boot = 123

p0 = (0.2, 1e-5)  # initial guesses
bounds = ([0, 0], [np.inf, np.inf])

long_filename = (
    f'./simulations_fig8_param_est/{tof_header}'
    f'_realizations_{sds}_mm_seed{sim_seed}_boot{boot_seed}_1000pls.npz')

short_filename = (
    f'./simulations_fig8/{tof_header}'
    f'_realizations_{sds}_mm_seed{sim_seed}_boot{boot_seed}_to_{boot_end}_1000pls.npz')

cir_filename = (f'./long_simulations_{sim_seed}/{tof_header}'
    f'_{sds}mm_CIR_CIR_base.npz')

with np.load(cir_filename) as data:
    kappa = data['kappa']
    theta = data['theta']
    sigma = data['sigma']

# kappa_scale = np.arange(0.9, 1.1, 0.05)
kappa_scale = np.array([0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.05, 1.1, 1.2, 1.4, 1.6])

with np.load(short_filename) as data:
    intensities = data['intensity']

x0 = intensities[0,0,0]

for kappaidx, scaleval in tqdm(enumerate(kappa_scale), total = len(kappa_scale)):

    ss_boot = np.random.SeedSequence(seed_boot)
    child_seeds = ss_boot.spawn(num_cir_reps)

    # all_cir_paths = np.empty((num_cir_reps,B,sim_tpts))
    w1_cir = np.empty((num_cir_reps,sim_tpts-1))

    for repidx in tqdm(range(num_cir_reps)):
        rng = np.random.default_rng(child_seeds[repidx])
        cir_paths = simulate_cir_paths(sim_tpts-1, B, x0, 
                                    kappa*scaleval, 
                                    theta, sigma * np.sqrt(scaleval), dt, rng=rng)
        
        # all_cir_paths[repidx,:,:] = cir_paths
        
        for tptidx in range(1,sim_tpts):
            samples = cir_paths[:, tptidx]
            emp_cdf_optical = ecdf(samples)

            tau = dt * tptidx

            # Start at the largest empirical value
            x_max = max(np.max(samples), theta, x0, 1e-12)

            # Extend until the theoretical CDF is sufficiently close to 1
            while cir_transition_cdf(x0, x_max, kappa*scaleval, theta, sigma*np.sqrt(scaleval), tau) < 1 - 1e-9:
                x_max *= 2

            # Integration grid across the extended support
            supp_optical = np.linspace(0, x_max, 20000)

            # Evaluate both CDFs on the same grid
            empirical_cdf = emp_cdf_optical.cdf.evaluate(supp_optical)
            param_cdf = cir_transition_cdf(x0, supp_optical, kappa*scaleval, theta, sigma*np.sqrt(scaleval), tau)

            # Approximate W1
            w1_cir[repidx, tptidx-1] = np.trapezoid(np.abs(empirical_cdf - param_cdf),supp_optical)

    w1_opt = np.empty((num_opt_reps,sim_tpts-1))

    for repidx in range(num_opt_reps):
        for tptidx in range(1,sim_tpts):
            samples = intensities[repidx,:, tptidx].squeeze()
            emp_cdf_optical = ecdf(samples)

            tau = dt * tptidx

            # Start at the largest empirical value
            x_max = max(np.max(samples), theta, x0, 1e-12)

            # Extend until the theoretical CDF is sufficiently close to 1
            while cir_transition_cdf(x0, x_max, kappa*scaleval, theta, sigma*np.sqrt(scaleval), tau) < 1 - 1e-9:
                x_max *= 2

            # Integration grid across the extended support
            supp_optical = np.linspace(0, x_max, 20000)

            # Evaluate both CDFs on the same grid
            empirical_cdf = emp_cdf_optical.cdf.evaluate(supp_optical)
            param_cdf = cir_transition_cdf(x0, supp_optical, kappa*scaleval, theta, sigma*np.sqrt(scaleval), tau)

            # Approximate W1
            w1_opt[repidx, tptidx-1] = np.trapezoid(np.abs(empirical_cdf - param_cdf),supp_optical)

    np.savez((f'./simulations_fig8_param_est/{tof_header}_{sds}'
             f'mm_CIR_CIR_base_kappa_{scaleval}_sigma.npz'), 
            w1_cir = w1_cir, short_filename = short_filename, 
            long_filename = long_filename, cir_filename = cir_filename, 
            kappa = kappa*scaleval, 
            theta = theta, sigma = sigma, w1_opt = w1_opt)
# %%
