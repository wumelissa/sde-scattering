#%%

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gamma
from matplotlib.ticker import ScalarFormatter, FuncFormatter
from pathlib import Path

# Simulation parameters
sim_seed = 1995
dist = 'gamma'
dt = 1e-6

# Gamma path-length distribution parameters
fixed_mean = 0.08
fixed_variance = 0.00022021
fixed_cv = 0.07  # Set this to the CV used for the third-row simulations.

variances = np.array([
    0.00010845, 0.00022021, 0.00035121,
    0.00049419, 0.00064514, 0.00080161, 0.00112559])

means = np.array([0.020797,
    0.03040632, 0.04038539, 0.05058886,
    0.06093837, 0.07138939, 0.08191221])

cv_means = np.array([0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08])

# Each row defines the mean/variance pairs used in its Gamma PDFs.
# filename_label controls how the processed W1 files are named.
configs = [
    {
        'params': variances,
        'sweep': 'variance',
        'filename_label': 'var',
        'base_direc': Path(f'./long_sim_vary_std_{dist}/'),
        'row_label': 'Varying variance',
    },
    {
        'params': means,
        'sweep': 'mean',
        'filename_label': 'mean',
        'base_direc': Path(f'./long_sim_vary_mean_{dist}/'),
        'row_label': 'Varying mean',
    },
    {
        'params': cv_means,
        'sweep': 'fixed_cv',
        'filename_label': 'mean',
        'base_direc': Path('./long_sim_cv/'),
        'row_label': fr'Fixed CV = {fixed_cv:g}',
    },
]

fig, axes = plt.subplots(3, 4, figsize=(18, 10), sharex='col')

for row, config in enumerate(configs):
    param_arr = config['params']
    filename_label = config['filename_label']
    base_direc = config['base_direc']

    colors = plt.cm.viridis(np.linspace(0, 0.9, len(param_arr)))
    lws = np.linspace(0.8, 3, len(param_arr))
    pdf_upper = 0.0

    for sval, color, lw in zip(param_arr, colors, lws):
        # -----------------------------------------
        # Column 1: Gamma PDFs
        # -----------------------------------------
        if config['sweep'] == 'variance':
            mean = fixed_mean
            var = sval
            label = fr'$v_\alpha = {var/1e-4:.2f}\times 10^{{-4}}$'
        elif config['sweep'] == 'mean':
            mean = sval
            var = fixed_variance
            label = fr'$\mu_\alpha = {mean:.3f}$'
        else:
            mean = sval
            var = (fixed_cv * mean)**2
            label = fr'$\mu_\alpha = {mean:.3f}$'

        shape = mean**2 / var
        scale = var / mean
        pdf_upper = max(pdf_upper, mean + 6 * np.sqrt(var))
        x = np.linspace(0, mean + 6 * np.sqrt(var), 1000)

        axes[row, 0].plot(
            x, gamma.pdf(x, a=shape, scale=scale),
            color=color, linewidth=lw, label=label)

        # -----------------------------------------
        # Load Wasserstein-distance data
        # -----------------------------------------
        idx_label = f'{sval:.4e}'
        cv_label = f'_cv_{fixed_cv:.4e}' if row == 2 else ''

        filename = (
            f'MP_{filename_label}_{idx_label}{cv_label}'
            f'_seed_{sim_seed}_CIR_CIR_base.npz')
            
        filepath = base_direc / filename
        if not filepath.is_file():
            raise FileNotFoundError(
                f'Missing W1 file: {filepath}\n'
                'Check the processed filename convention and directory.'
            )

        with np.load(filepath) as data:
            w1_cir = data['w1_cir']
            w1_optical = data['w1_opt']
            kappa = float(data['kappa'])
            w1_cir_gamma = data['w1_cir_gamma']
            stationary_w1_threshold = float(data['stationary_w1_threshold'])

        # Flatten any leading repetition dimensions; keep time as the last axis.
        w1_cir = w1_cir.reshape(-1, w1_cir.shape[-1])
        w1_optical = w1_optical.reshape(-1, w1_optical.shape[-1])
        w1_cir_gamma = w1_cir_gamma.reshape(-1, w1_cir_gamma.shape[-1])

        mean_cir = w1_cir.mean(axis=0)
        mean_opt = w1_optical.mean(axis=0)

        if mean_opt.size != mean_cir.size or mean_cir.size != w1_cir_gamma.shape[-1]:
            raise ValueError(f'Mismatched W1 time dimensions in {filepath}')
        if not np.isfinite(kappa) or kappa <= 0:
            raise ValueError(f'Invalid kappa in {filepath}: {kappa}')

        n_time = mean_opt.size
        time_steps = np.arange(1, n_time + 1)
        time_us = time_steps * dt * 1e6
        kappa_time = kappa * time_steps * dt

        # The first W1 index (0) represents time dt, not time 0.
        stationary_indices = np.flatnonzero(
            w1_cir_gamma.mean(axis=0) < stationary_w1_threshold)
        stationary_step = (
            int(stationary_indices[0]) + 1
            if stationary_indices.size else min(199, n_time))
        stationary_time_us = stationary_step * dt * 1e6
        stationary_kappa_time = kappa * stationary_step * dt

        # -----------------------------------------
        # Column 2: Optical W1 versus physical time
        # -----------------------------------------
        axes[row, 1].plot(time_us, mean_opt, color=color, linewidth=lw)
        axes[row, 1].axvline(1e6 / kappa, linestyle = ':',alpha = 0.9,
                             color=color, linewidth=lw)
        # axes[row, 1].axvline(
        #     stationary_time_us, linestyle='--', color=color, linewidth=lw)

        # -----------------------------------------
        # Column 3: Normalized W1 versus physical time
        # -----------------------------------------
        normalized_w1 = np.divide(
            mean_opt, mean_cir,
            out=np.full_like(mean_opt, np.nan, dtype=float),
            where=mean_cir != 0
        )
        axes[row, 2].plot(time_us, normalized_w1, color=color, linewidth=lw)
        # axes[row, 2].axvline(1e6 / kappa, color=color, linewidth=lw)
        # print(stationary_time_us)
        if stationary_time_us < 198:
            axes[row, 2].axvline(
                stationary_time_us, linestyle='--',alpha = 0.9,
                color=color, linewidth=lw)

        # -----------------------------------------
        # Column 4: Normalized W1 versus kappa * time
        # -----------------------------------------
        axes[row, 3].plot(
            kappa_time, normalized_w1, color=color, linewidth=lw)
        if stationary_time_us < 198:
            axes[row, 3].axvline(
                stationary_kappa_time, linestyle='--',alpha = 0.9,
                color=color, linewidth=lw)

    axes[row, 0].set_xlim(0, 0.2)
    axes[row, 0].set_ylim(bottom=0)
    axes[row, 0].legend(fontsize=9, frameon=False)

    for col in (1, 2, 3):
        axes[row, col].set_xscale('log')
        axes[row, col].set_ylim(bottom=0)

    for col in (2, 3):
        axes[row, col].axhline(
            1, color='k', linestyle='--', linewidth=1, alpha=0.6
        )

    # All curves have kappa * time = 1 at the relaxation time.
    axes[row, 3].axvline(
        1, color='k', linestyle=':', linewidth=2, alpha=0.8)

    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((0, 0))
    axes[row, 1].yaxis.set_major_formatter(formatter)

    # axes[row, 0].set_ylabel(
    #     f"{config['row_label']}\nProbability density", fontsize=12)
    # axes[row, 1].set_ylabel(r'$W_{1,\mathrm{opt}}$', fontsize=13)
    # axes[row, 2].set_ylabel(
    #     r'$W_{1,\mathrm{opt}}/W_{1,\mathrm{CIR}}$', fontsize=12)
    # axes[row, 3].set_ylabel(
    #     r'$W_{1,\mathrm{opt}}/W_{1,\mathrm{CIR}}$', fontsize=12)

# Reference mean in the fixed-mean sweep
axes[0, 0].axvline(fixed_mean, color='k', linestyle='--', linewidth=1)

# axes[0, 0].set_title('Gamma path-length PDFs', fontsize=14)
# axes[0, 1].set_title('Optical W1', fontsize=14)
# axes[0, 2].set_title('Normalized W1', fontsize=14)
# axes[0, 3].set_title(r'Normalized W1 vs. $\kappa\tau$', fontsize=14)

ax = axes[2, 1]
ax.set_yticks([0, 2e-2, 4e-2, 6e-2, 8e-2, 10e-2])
ax.ticklabel_format(axis='y', style='sci', scilimits=(-2,-2), useMathText=True)

for col in (2, 3):
    axes[0, col].set_yticks([0, 1e2, 2e2, 3e2])
    axes[0, col].ticklabel_format(axis='y', style='sci', scilimits=(2,2), useMathText=True)
    axes[1, col].set_yticks([0, 2e2, 4e2, 6e2, 8e2])
    axes[1, col].ticklabel_format(axis='y', style='sci', scilimits=(2,2), useMathText=True)

axes[1, 1].set_yticks([0, 4, 8, 12])
axes[1, 1].ticklabel_format(axis='y', style='plain')

axes[2, 0].set_yticks([0, 1e2, 2e2, 3e2])
axes[2, 0].ticklabel_format(axis='y', style='sci', scilimits=(2,2), useMathText=True)

axes[2, 0].set_xticks([0, 5e-2, 10e-2, 15e-2, 20e-2])
axes[2, 0].ticklabel_format(axis='x', style='sci', scilimits=(-2,-2), useMathText=True)

# axes[2, 0].set_xlabel(r'Path length $L$', fontsize=13)
# axes[2, 1].set_xlabel(r'Time ($\mu$s)', fontsize=13)
# axes[2, 2].set_xlabel(r'Time ($\mu$s)', fontsize=13)
# axes[2, 3].set_xlabel(r'$\kappa\tau$', fontsize=13)

plt.rcParams.update({
    'font.size': 16,
    'axes.labelsize': 16,
    'axes.titlesize': 16,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 13})

fig.tight_layout()
fig.savefig('gamma_w1_parameter_comparison_3x4.png', dpi=300, bbox_inches='tight')
plt.show()
