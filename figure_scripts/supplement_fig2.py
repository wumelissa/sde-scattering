#%%

import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

#%%

base_direc = './simulations_fig8_param_est/'

nreps_cir = 1000
nreps_opt = 200
ntpts = 399

kappa_scale = np.array([0.6, 0.8, 0.9, 0.95,
    1.0, 1.05, 1.1, 1.2, 1.4])

base_idx = 4

w1_cir = np.empty((len(kappa_scale), nreps_cir, ntpts))
w1_opt = np.empty((len(kappa_scale), nreps_opt, ntpts))
kappas = np.empty(len(kappa_scale))
sigmas = np.empty(len(kappa_scale))
station_times_cir = np.empty(len(kappa_scale))
station_times_opt = np.empty(len(kappa_scale))

for kappaidx, kappa in tqdm(
    enumerate(kappa_scale), total=len(kappa_scale)
):
    if kappaidx == base_idx:
        filename = 'MP_20mm_CIR_CIR_base.npz'

    else:
        filename = ('MP_20mm_CIR_CIR_base_kappa_'
            + str(kappa) + '_sigma.npz')

    with np.load(base_direc + filename) as data:
        w1_cir[kappaidx, :, :] = data['w1_cir']
        w1_opt[kappaidx, :, :] = data['w1_opt']
        kappas[kappaidx] = data['kappa']
        sigmas[kappaidx] = data['sigma']
        station_times_cir[kappaidx] = \
            np.where(data['w1_cir_gamma'].mean(axis=0) < data['stationary_w1_threshold'])[0][0]
        station_times_opt[kappaidx] = None

#%% Plot

time_arr = np.arange(1, ntpts + 1)

# Select kappa scales from 0.6 to 1.4 (inclusive)
indices = np.where(
    (kappa_scale >= 0.6) & (kappa_scale <= 1.4))[0]

colors = plt.cm.berlin(np.linspace(0, 1, len(indices)))

fig, axes = plt.subplots(3, 3, figsize=(10, 8),
    sharex=True, sharey=True)

for ax, kappaidx, color in zip(
    axes.flat, indices, colors
):
    trace = w1_opt[kappaidx, :, :].mean(axis=0)
    trace = trace / trace.max()

    is_base = (kappaidx == base_idx)

    ax.plot(
        time_arr,
        trace,
        color='k' if is_base else color,
        linewidth=2.5 if is_base else 1.0
    )

    ax.set_title(
        rf'$\kappa/\kappa_0 = {kappa_scale[kappaidx]:g}$',
        fontweight='bold' if is_base else 'normal',
        fontsize=12
    )

    ax.set_xscale('log')
    ax.set_xlim(1, 270)
    ax.tick_params(labelsize=10)
    ax.ticklabel_format(
        axis='y', style='sci', scilimits=(0, 0)
    )

fig.supxlabel('Time (microseconds)', fontsize=14)
fig.supylabel('Normalized mean $W_1$', fontsize=14)

plt.tight_layout()
# plt.show()
plt.savefig('w1_vs_kappa_norm.png', dpi = 300)

#%% Plot

dt = 1e-6

time_arr = np.arange(1, ntpts + 1)

# Select kappa scales from 0.6 to 1.4 (inclusive)
indices = np.where(
    (kappa_scale >= 0.6) & (kappa_scale <= 1.4)
)[0]

# colors = plt.cm.berlin(np.linspace(0, 1, len(indices)))

fig, axes = plt.subplots(3, 3, figsize=(10, 8),
    sharex=True)

for ax, kappaidx in zip(
    axes.flat, indices):
    trace = w1_opt[kappaidx, :, :].mean(axis=0)
    cir_trace = w1_cir[kappaidx, :, :].mean(axis=0)

    upp_perc = np.percentile(w1_opt[kappaidx, :, :], 90, axis=0)
    lower_perc = np.percentile(w1_opt[kappaidx, :, :], 10, axis=0)

    upp_perc_cir = np.percentile(w1_cir[kappaidx, :, :], 90, axis=0)
    lower_perc_cir = np.percentile(w1_cir[kappaidx, :, :], 10, axis=0)

    is_base = (kappaidx == base_idx)

    ax.plot(time_arr,trace,
        color = 'tab:blue',
        linewidth=2.5 if is_base else 1.0)

    ax.fill_between(time_arr, lower_perc, 
                    upp_perc, alpha=0.2, 
                    color = 'tab:blue')

    ax.plot(time_arr, cir_trace,linestyle = '--',
        color = 'k',
        linewidth=2.5 if is_base else 1.5)

    ax.fill_between(time_arr, lower_perc_cir, 
                    upp_perc_cir, alpha=0.2, 
                    color='gray' )

    ax.axvline(1/(kappas[kappaidx]*dt), color = 'maroon')
    ax.axvline(station_times_cir[kappaidx],linestyle = ':',
               linewidth = 3,color = 'gray')

    ax.set_title(rf'$\alpha/\alpha_0 = {kappa_scale[kappaidx]:g}$',
        fontweight='bold' if is_base else 'normal',
        fontsize=12)

    ax.set_xscale('log')
    # ax.set_xlim(1, 270)
    ax.tick_params(labelsize=10)
    ax.ticklabel_format(
        axis='y', style='sci', scilimits=(0, 0))

fig.supxlabel('Time (microseconds)', fontsize=14)
fig.supylabel('$W_1$', fontsize=14)

for ax in axes.flat:  # for a 2D array of subplots
    ax.tick_params(axis="both", labelsize=14)

plt.tight_layout()
# plt.show()
plt.savefig('w1_vs_kappa.png', dpi = 300)
