
'''
This script is not meant to be run directly from the command line as a .py file, 
rather more like a Jupyter notebook

I have placed cell demarcations to divide the code into sections for generating data, results, and figures
They should be run one-by-one since I have not tested the viability of this script as a command-line .py call

Be sure to change max_workers depending on the server you are running the simulations on.
'''
#%%

import numpy as np
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from process.autocorr import calculate_acf_parallel
from scipy.optimize import curve_fit
from process.dcs import singleExponential
import matplotlib.pyplot as plt
from scipy.stats import gamma, ecdf

from process.cir import simulate_cir_paths
from simIntensity import simulateIntensity
import pandas as pd

#%% optical simulations
# Run this cell for nModes = 1 and nModes = 2 to generate the necessary data

Db = 7e-7
dt = 1e-6 # timestep
ntpts = 90000

# optical properties
rho_arr = np.array([20])

g=0.01 # anisotropy
n_in=1 # tissue refractive index
mua=0.005 # absorption coefficient, mm-1
mus_p= 0.99 # reduced scattering coefficient, mm-1
wv=785e-6 # wavelength, mm
k=2*np.pi*n_in/wv # wavenumber
num_pls = 1000
return_phase = 0

seed = 1234
max_workers = 20
rng = np.random.default_rng(seed)

eps = 1e-12
p0 = (0.2, 1e-5)  # initial guesses
bounds = ([0, 0], [np.inf, np.inf])

nModes = 2
chunk_size = 1000  # reduce if memory is still high

B = 1000

seed_boot = 123
ss_boot = np.random.SeedSequence(seed_boot)
child_seeds = ss_boot.spawn(B)

def get_pl_samples(Db, rho, dt, g, n, mua, mus_p, wv, k, num_pls, tof = 0, rng = None):
    if rng is None:
        rng = np.random.default_rng()

    expt1=simulateIntensity(mua=mua,mus_p=mus_p,rho=rho,n_in=n,wv=wv,g=g,dt=dt)
    pl_samples,pls,pld=expt1.sample_pld(num_pls=100000,num_samples=num_pls, rng = rng)

    if tof:
        pathlength = pls[np.argmax(pld)]
    else:
        pathlength = pl_samples

    npaths = len(pl_samples)

    numScatteringEvents = np.round(pathlength*mus_p)
    static_phase = pathlength*k

    varPhase = (4 * Db * k**2 * mus_p * pathlength * dt)

    phi0 = rng.uniform(0, 2*np.pi, size=npaths)

    return pathlength, pl_samples, numScatteringEvents, varPhase, static_phase, phi0

# INTENSITY does not all start at the same value
def simulate_one_realization_all_vars(args):
    (child_seed,
        y_by_var,
        static_phase,
        ntpts,
        num_pls,
        chunk_size,
        nModes) = args

    if nModes == None:
        nModes = 1

    if not (1 <= nModes <= num_pls):
        raise ValueError("nModes must be between 1 and num_pls")

    rng = np.random.default_rng(child_seed)

    nvars = y_by_var.shape[0]

    # Accumulate summed electric field for each var
    # Accumulate coherent field separately for each mode
    # shape: variable x mode x time
    E_sum = np.zeros((nvars, nModes, ntpts), dtype=np.complex128)

    mode_of_path = (np.arange(num_pls) * nModes // num_pls)

    mode_counts = np.bincount(mode_of_path, minlength=nModes)

    for j0 in range(0, num_pls, chunk_size):
        j1 = min(j0 + chunk_size, num_pls)
        nj = j1 - j0

        # Generate Brownian normal variates once for this realization/chunk
        # Shape: time x paths in chunk
        phasenorm = rng.standard_normal((ntpts, nj)).astype(np.float32)
        phasenorm[0, :] = 0.0

        # Note: use nj, not chunk_size, since the last chunk may be smaller
        phi0_j = rng.uniform(0, 2*np.pi, size=nj)

        if np.asarray(static_phase).ndim == 0:
            phase0_j = np.broadcast_to(static_phase + phi0_j, (nvars, nj))
        else:
            phase0_j = static_phase[:, j0:j1] + phi0_j

        # Mode belonging to each path in this chunk
        path_indices = np.arange(j0, j1)

        mode_indices = mode_of_path[j0:j1]

        # # Handles the case where num_pls is not exactly divisible by nModes
        # mode_indices = np.minimum(mode_indices, nModes - 1)

        for vidx in range(nvars):

            phase0 = phase0_j[vidx, :]
            varPhase_j = y_by_var[vidx, j0:j1]

            dphi = phasenorm * np.sqrt(varPhase_j)[None, :]
            phase_noise = np.cumsum(dphi, axis=0)

            phase = phase0[None, :] + phase_noise

            # shape: time x paths
            E = np.exp(1j * phase)

            # Coherently sum paths within each mode
            for modeidx in np.unique(mode_indices):
                mask = mode_indices == modeidx
                E_sum[vidx, modeidx, :] += np.sum(E[:, mask], axis=1)

    # Intensity from each mode
    mode_intensities = (np.abs(E_sum)**2/ mode_counts[None, :, None])

    # Modes add incoherently
    intensities = np.sum(mode_intensities, axis=1)

    return intensities, mode_intensities

nvars = len(rho_arr)

# This is small: shape is only (nvars, num_pls)
y_by_var = np.empty((nvars, num_pls), dtype=np.float64)
static_phase_by_var = np.empty_like(y_by_var)

# phi0 = rng.uniform(0, 2*np.pi, size=num_pls)

for rhoidx, rho in enumerate(rho_arr):

    rng = np.random.default_rng(seed)
    pathlength, pl_samples, numScatteringEvents, \
            varPhase, static_phase,___ = get_pl_samples(
                Db, rho, dt, g, n_in, mua, mus_p, wv, k,
                num_pls, tof=1, rng=rng)

    y_by_var[rhoidx, :] = varPhase
    static_phase_by_var[rhoidx,:] = static_phase

simargs = [(child_seed,
        y_by_var,
        static_phase_by_var,
        ntpts,
        num_pls,
        chunk_size, nModes)
    for child_seed in child_seeds]

with ProcessPoolExecutor(max_workers=max_workers) as ex:
    results = list(
        tqdm(ex.map(simulate_one_realization_all_vars, simargs),total=B))

intensities, mode_intensities = zip(*results)

# Shape from workers: B arrays of shape (nvars, ntpts)
intensities = np.stack(intensities, axis=0)

# Reorder to shape (nvars, B, ntpts)
intensities = np.transpose(intensities, (1, 0, 2))

for rhoidx, rho in enumerate(rho_arr):

    intensity = intensities[rhoidx,:,:]
    varPhase = y_by_var[rhoidx,:]
    static_phase = static_phase_by_var[rhoidx,:]
    
    np.savez('SP_realizations_' + str(rho) + '_mm_for_CIR_comparison_nModes_' + str(nModes) + '.npz', 
            intensity = intensity, Db = Db, dt = dt, ntpts = ntpts,
            rho = rho, g = g, n = n_in, mua = mua, mus_p = mus_p, wv = wv,
            k = k, num_pls = num_pls, seed = seed, seed_boot = seed_boot,
            varPhase = varPhase,  static_phase = static_phase)

acf, taus = calculate_acf_parallel(intensity, dt, ntpts*dt, 
                                    max_lag = 1e-3)
acf = acf.squeeze()

a = varPhase[0]/dt
mu = nModes
s = np.sqrt(2*mu*a/nModes)

rng = np.random.default_rng(seed)
cir_paths = simulate_cir_paths(ntpts, B, None, a, mu, s, dt, rng=rng)

acf_cir, taus = calculate_acf_parallel(cir_paths, dt, ntpts*dt, 
                                    max_lag = 1e-3)
acf_cir = acf_cir.squeeze()

tauc = np.empty(B)
tauc_cir = np.empty(B)

for idx in range(B):
    popt, pcov, infodic, __, __, = curve_fit(
            singleExponential, taus,acf[idx,:],
            p0=p0,
            bounds=bounds,

            full_output=True)

    tauc[idx] = 1/popt[1]

    popt, pcov, infodic, __, __, = curve_fit(
        singleExponential, taus,acf_cir[idx,:],
        p0=p0,
        bounds=bounds,

        full_output=True)

    tauc_cir[idx] = 1/popt[1]

Db_fit = tauc/(4*k**2*numScatteringEvents)
Db_fit_cir = tauc_cir/(4*k**2*numScatteringEvents)

np.savez('SP_realizations_' + str(rho) + '_mm_for_CIR_comparison_nModes_' + str(nModes) + '_acf_and_CIR.npz', 
        acf = acf, taus = taus, cir_paths = cir_paths, acf_cir = acf_cir, tauc = tauc,
        tauc_cir = tauc_cir, a = a, mu = mu, s = s, Db_fit = Db_fit, 
        Db_fit_cir = Db_fit_cir, numScatteringEvents = numScatteringEvents)

#%% Figure 6b

rho = 20

fsize = 12

with np.load('SP_realizations_' + str(rho) + '_mm_for_CIR_comparison_nModes_1_acf_and_CIR.npz') as data:
    acf = data['acf']
    acf_cir = data['acf_cir']
    Db_fit = data['Db_fit']
    Db_fit_cir = data['Db_fit_cir']
    taus = data['taus']

with np.load('SP_realizations_' + str(rho) + '_mm_for_CIR_comparison_nModes_2_acf_and_CIR.npz') as data:
    acf_pol = data['acf']
    acf_pol_cir = data['acf_cir']
    Db_fit_pol = data['Db_fit']
    Db_fit_pol_cir = data['Db_fit_cir']

acf = acf.squeeze()
acf_cir = acf_cir.squeeze()

acf_pol = acf_pol.squeeze()
acf_pol_cir = acf_pol_cir.squeeze()

mean_intensity = acf.mean(axis=0)
std_intensity = acf.std(axis=0)
mean_cir = acf_cir.mean(axis=0)
std_cir = acf_cir.std(axis=0)

mean_intensity_pol = acf_pol.mean(axis=0)
std_intensity_pol = acf_pol.std(axis=0)
mean_cir_pol = acf_pol_cir.mean(axis=0)
std_cir_pol = acf_pol_cir.std(axis=0)

fig, ax = plt.subplots(figsize = (4,4))

ax.plot(taus, mean_intensity, linewidth = 3, label = 'p = 1, Optical')
ax.plot(taus, mean_cir, ':', color = 'k', linewidth = 3,label = 'p = 1, CIR')
ax.plot(taus, mean_cir+std_cir, ':', color = 'tab:gray')
ax.plot(taus, mean_cir-std_cir, ':', color = 'tab:gray')
ax.fill_between(taus, mean_intensity - std_intensity,
                 mean_intensity + std_intensity, color = 'tab:blue',alpha=0.4)

ax.plot(taus, mean_intensity_pol, linewidth = 3, color = 'tab:green',
       label = 'p = 2, Optical')
ax.fill_between(taus, mean_intensity_pol - std_intensity_pol,
                 mean_intensity_pol + std_intensity_pol, color = 'tab:green',alpha=0.2)
ax.plot(taus, mean_cir_pol, ':', 
        linewidth = 2,
        color = 'honeydew', label = 'p = 2, CIR')
ax.plot(taus, mean_cir_pol + std_cir_pol, ':', 
        color = 'darkseagreen')
ax.plot(taus, mean_cir_pol - std_cir_pol, ':', 
        color = 'darkseagreen')

ax.legend(loc = 'lower left',bbox_to_anchor=(0.45,0.55), fontsize = 14)
# ax.legend(fontsize = 14)
ax.set_xscale('log')
ax.tick_params(axis='both', labelsize=fsize)
plt.savefig('SP_validation_acf_' + str(rho) + 'mm.png',dpi = 300,
    bbox_inches='tight', pad_inches=0.1)

#%% ACF decay calculation

rho = 20
n_in=1 # tissue refractive index
wv=785e-6 # wavelength, mm
k=2*np.pi*n_in/wv # wavenumber
Db = 7e-7

with np.load('SP_realizations_' + str(rho) + '_mm_for_CIR_comparison_nModes_1_acf_and_CIR.npz') as data:
    acf = data['acf']
    acf_cir = data['acf_cir']
    Db_fit = data['Db_fit']
    Db_fit_cir = data['Db_fit_cir']
    tauc = Db_fit*4*k**2*data['numScatteringEvents']
    tauc_cir = Db_fit_cir*4*k**2*data['numScatteringEvents']
    print('Input alpha: ' + str(Db*4*k**2*data['numScatteringEvents']))

with np.load('SP_realizations_' + str(rho) + '_mm_for_CIR_comparison_nModes_2_acf_and_CIR.npz') as data:
    acf_pol = data['acf']
    acf_pol_cir = data['acf_cir']
    Db_fit_pol = data['Db_fit']
    Db_fit_pol_cir = data['Db_fit_cir']
    tauc_pol = Db_fit_pol*4*k**2*data['numScatteringEvents']
    tauc_pol_cir = Db_fit_pol_cir*4*k**2*data['numScatteringEvents']

for name, arr in {
    "Db_fit": Db_fit,
    "Db_fit_cir": Db_fit_cir,
    "tauc": tauc,
    "tauc_cir": tauc_cir,
    "Db_fit_pol": Db_fit_pol,
    "Db_fit_pol_cir": Db_fit_pol_cir,
    "tauc_pol": tauc_pol,
    "tauc_pol_cir": tauc_pol_cir,
}.items():
    print(f"{name:<18} mean = {np.mean(arr):.6e}, std = {np.std(arr):.6e}")

def format_stats(arr, scale):
    mean = np.mean(arr) / scale
    std = np.std(arr) / scale
    return rf'${mean:.2f} \pm {std:.2f}$'

index = pd.MultiIndex.from_tuples([
    ('One-mode', 'Optical'),
    ('One-mode', 'CIR'),
    ('Two-mode', 'Optical'),
    ('Two-mode', 'CIR')], names=['Mode', 'Simulation'])

df = pd.DataFrame({
    r'$\tau_c$ ($10^4$)': [
        format_stats(tauc, 1e4),
        format_stats(tauc_cir, 1e4),
        format_stats(tauc_pol, 1e4),
        format_stats(tauc_pol_cir, 1e4)],
    r'$D_b$ ($10^{-7}$)': [
        format_stats(Db_fit, 1e-7),
        format_stats(Db_fit_cir, 1e-7),
        format_stats(Db_fit_pol, 1e-7),
        format_stats(Db_fit_pol_cir, 1e-7)]}, index=index)

print(df.to_latex('sp_autocorr.tex',
    escape=False,
    multirow=True,
    sparsify=True,
    column_format='llcc'))

#%% W1 calculation

with np.load('SP_realizations_' + str(rho) + '_mm_for_CIR_comparison_nModes_1.npz') as data:
    intensity = data['intensity']
    varPhase = data['varPhase']

with np.load('SP_realizations_' + str(rho) + '_mm_for_CIR_comparison_nModes_1_acf_and_CIR.npz') as data:
    cir = data['cir_paths']

with np.load('SP_realizations_' + str(rho) + '_mm_for_CIR_comparison_nModes_2.npz') as data:
    intensity_pol = data['intensity']

with np.load('SP_realizations_' + str(rho) + '_mm_for_CIR_comparison_nModes_2_acf_and_CIR.npz') as data:
    cir_pol = data['cir_paths']

#%%

B = 1000
dt = 1e-6 

w1_optical = np.empty(B)
w1_cir = np.empty(B)
w1_optical_pol = np.empty(B)
w1_cir_pol = np.empty(B)

for idx in tqdm(range(B)):

    # one mode
    p = 1
    a = varPhase[0]/dt
    mu = p
    s = np.sqrt(2*mu*a/p)

    shape = max(2.0*a*mu/(s**2), 1e-6)
    scale = (s**2)/(2.0*a)
    emp_cdf_optical = ecdf(intensity[idx,:])
    supp_optical = emp_cdf_optical.cdf.quantiles
    F_edges = gamma.cdf(supp_optical, a = shape, scale = scale)

    w1_optical[idx] = np.trapz(np.abs(emp_cdf_optical.cdf.probabilities - F_edges),supp_optical)

    emp_cdf_cir = ecdf(cir[idx,:])
    supp_cir = emp_cdf_cir.cdf.quantiles
    F_edges = gamma.cdf(supp_cir, a = shape, scale = scale)

    w1_cir[idx] = np.trapz(np.abs(emp_cdf_cir.cdf.probabilities - F_edges),supp_cir)

        # one mode
    p = 2
    mu = p
    s = np.sqrt(2*mu*a/p)

    shape = max(2.0*a*mu/(s**2), 1e-6)
    scale = (s**2)/(2.0*a)
    emp_cdf_optical = ecdf(intensity_pol[idx,:])
    supp_optical = emp_cdf_optical.cdf.quantiles
    F_edges = gamma.cdf(supp_optical, a = shape, scale = scale)

    w1_optical_pol[idx] = np.trapz(np.abs(emp_cdf_optical.cdf.probabilities - F_edges),supp_optical)

    emp_cdf_cir = ecdf(cir_pol[idx,:])
    supp_cir = emp_cdf_cir.cdf.quantiles
    F_edges = gamma.cdf(supp_cir, a = shape, scale = scale)

    w1_cir_pol[idx] = np.trapz(np.abs(emp_cdf_cir.cdf.probabilities - F_edges),supp_cir)

np.savez('SP_realizations_' + str(rho) + '_gamma_W1.npz',
        w1_cir = w1_cir, w1_optical = w1_optical,
        w1_cir_pol = w1_cir_pol, w1_optical_pol = w1_optical_pol)

#%%

rho = 20

with np.load('SP_realizations_' + str(rho) + '_gamma_W1.npz') as data:
        w1_cir = data['w1_cir']
        w1_optical = data['w1_optical']
        w1_cir_pol = data['w1_cir_pol']
        w1_optical_pol = data['w1_optical_pol']

def format_stats(arr, scale):
    mean = np.mean(arr) / scale
    std = np.std(arr) / scale
    return rf'${mean:.2f} \pm {std:.2f}$'

index = pd.MultiIndex.from_tuples([
    ('One-mode', 'Optical'),
    ('One-mode', 'CIR'),
    ('Two-mode', 'Optical'),
    ('Two-mode', 'CIR')], names=['Mode', 'Simulation'])

df = pd.DataFrame({
    r'$\tau_c$ ($10^4$)': [
        format_stats(w1_optical, 1e-2),
        format_stats(w1_cir, 1e-2),
        format_stats(w1_optical_pol, 1e-2),
        format_stats(w1_cir_pol, 1e-2)],}, index=index)

print(df.to_latex('sp_w1.tex',
    escape=False,
    multirow=True,
    sparsify=True,
    column_format='llcc'))
#%% Figure 6a

with np.load('SP_realizations_' + str(rho) + '_mm_for_CIR_comparison_nModes_2.npz') as data:
    intensity_pol = data['intensity']

with np.load('SP_realizations_' + str(rho) + '_mm_for_CIR_comparison_nModes_2_acf_and_CIR.npz') as data:
    cir_pol = data['cir_paths']
    a = data['a']
    mu = data['mu']
    s = data['s']

shape = max(2.0*a*mu/(s**2), 1e-6)
scale = (s**2)/(2.0*a)

fsize = 12

x = np.linspace(0, 15, 1000)

fig, (ax1, ax2) = plt.subplots(2, 1,
    figsize=(4, 4),
    sharex=True)

# Optical simulation
ax1.hist(
    intensity_pol[0, :],
    bins='fd',
    alpha=0.5,
    color='tab:olive',
    density=True,
    label='Optical simulation')

ax1.plot(x,
    gamma.pdf(x, a=shape, loc=0, scale=scale),
    linewidth=2,
    color='k',
    label='Parametric gamma')

# ax1.set_ylabel('Probability density')
ax1.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2))
ax1.tick_params(axis='both', labelsize=fsize)
ax1.legend(fontsize = fsize)

# CIR simulation
ax2.hist(cir_pol[0, :],
    bins='fd',
    alpha=0.5,
    color='tab:purple',
    density=True,
    label='CIR simulation')

ax2.plot(x,
    gamma.pdf(x, a=shape, loc=0, scale=scale),
    linewidth=2,
    color='k',
    label='Parametric gamma')

# ax2.set_ylabel('Probability density')
# ax2.set_xlabel('Intensity (a.u.)')
ax2.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2))
ax2.tick_params(axis='both', labelsize=fsize)
ax2.legend(fontsize = fsize)

fig.tight_layout()
plt.savefig('SP_' + str(rho) + '_mm_sim_vs_parametric_gamma.png', dpi = 300)

#%% Fig. 6c

startidx = 800
endidx = 1300

repidx = 0

time_arr = np.arange(len(intensity[repidx,startidx:endidx]))

plt.figure(figsize = (8.5,3))
plt.plot(time_arr,intensity[0,startidx:endidx], 
color = 'tab:olive', label = 'Optical simulation')
plt.plot(time_arr,cir[repidx, startidx:endidx],'--', 
color = 'tab:purple', label = 'CIR simulation')
plt.legend(fontsize = 12)
# plt.ylabel('Intensity (a.u.)')
# plt.xlabel('Time (microseconds)')
plt.tick_params(axis='both', labelsize=12)
plt.savefig('SP_' + str(rho) + '_mm_example_trace.png', dpi = 300)