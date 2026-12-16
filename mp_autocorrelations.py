
#%%

import numpy as np
from tqdm import tqdm
from process.autocorrelate import calculate_acf_parallel
from scipy.optimize import curve_fit
from process.dcs import singleExponential

from process.cir import simulate_cir_paths, cir_transition_cdf
from scipy.stats import ecdf
import matplotlib.pyplot as plt
import pandas as pd

#%%

tof_header = 'MP'
sds_arr = np.arange(10, 50, 5)

dt = 1e-6 # timestep
ntpts = 90000

seed = 1995
boot_seed = 8225

p0 = (0.5, 1e-5)  # initial guesses
bounds = ([0, 0], [np.inf, np.inf])

num_reps = 1000

cir_seed = 123

base_direc = './simulations_fig8_param_est/'

for sdsidx, sds in tqdm(enumerate(sds_arr), total = len(sds_arr)):
    cir_filename = base_direc + \
        tof_header + '_' + str(sds) + 'mm_CIR_CIR_base.npz'

    filename = base_direc + tof_header + \
        '_realizations_' + str(sds) + '_mm_seed' +str(seed) + \
            '_boot' + str(boot_seed) + '_1000pls.npz' 

    with np.load(cir_filename) as data:
        kappa = data['kappa']
        theta = data['theta']
        sigma = data['sigma']
        acf = data['acf']

    with np.load(filename) as data:
        intensities = data['intensity']
    
    x0 = intensities[0,0,0]

    rng = np.random.default_rng(cir_seed)
    cir_paths = simulate_cir_paths(ntpts-1, num_reps, x0, 
                                kappa, theta, sigma, dt, rng=rng)

    cir_acf, taus = calculate_acf_parallel(cir_paths, dt, ntpts*dt, 
                                        max_lag = 1e-3, disable_tqdm=True)

    tauc_opt = np.empty((num_reps))
    tauc_cir = np.empty((num_reps))

    for idx in range(num_reps):
        popt, pcov, infodic, __, __, = curve_fit(
                singleExponential, taus, acf[idx,:,:].squeeze(),
                p0=p0, bounds=bounds,full_output=True)
        
        tauc_opt[idx] = 1/popt[1]

        popt, pcov, infodic, __, __, = curve_fit(
                        singleExponential, taus, cir_acf[idx,:,:].squeeze(),
                        p0=p0, bounds=bounds,full_output=True)
                
        tauc_cir[idx] = 1/popt[1]

    
    save_filename = base_direc + \
    tof_header + '_' + str(sds) + 'mm_acf.npz'

    np.savez(save_filename,
             tauc_opt = tauc_opt, 
             tauc_cir = tauc_cir,
             acf = acf, cir_acf = cir_acf, taus = taus,
             cir_paths = cir_paths, cir_seed = cir_seed,
             filename = filename, cir_filename = cir_filename)

#%% Make Table III

seed = 1995
base_direc = './simulations_fig8_param_est/'

sds_array = np.arange(10, 50, 5)
tof_header = 'MP'

tauc_opt_mean = np.empty(len(sds_array))
tauc_opt_std = np.empty(len(sds_array))

tauc_cir_mean = np.empty(len(sds_array))
tauc_cir_std = np.empty(len(sds_array))

for sdsidx, sds in enumerate(sds_array):

    filename = (base_direc + tof_header + '_' + str(sds) + 'mm_acf.npz')

    with np.load(filename) as data:
        tauc_opt = data['tauc_opt']
        tauc_cir = data['tauc_cir']

    tauc_opt_mean[sdsidx] = np.mean(tauc_opt)
    tauc_opt_std[sdsidx] = np.std(tauc_opt, ddof=1)

    tauc_cir_mean[sdsidx] = np.mean(tauc_cir)
    tauc_cir_std[sdsidx] = np.std(tauc_cir, ddof=1)

#%%

df = pd.DataFrame({
    'SDS (mm)': sds_array,
    r'Optical $\tau_c$': [
        rf'${m/1e4:.2f} \pm {s/1e4:.2f}$'
        for m, s in zip(tauc_opt_mean, tauc_opt_std)],
    r'CIR $\tau_c$': [
        rf'${m/1e4:.2f} \pm {s/1e4:.2f}$'
        for m, s in zip(tauc_cir_mean, tauc_cir_std)]})

df.to_latex('mp_autocorr.tex',
    index=False,
    escape=False,
    column_format='ccc')