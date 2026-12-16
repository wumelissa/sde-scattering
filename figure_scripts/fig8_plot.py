#%%

import numpy as np
from tqdm import tqdm

from process.cir import cir_transition_cdf
from scipy.stats import ecdf
import matplotlib.pyplot as plt
from scipy.stats import gamma
from matplotlib.lines import Line2D

#%% FIGURE 8

sim_seed = 1995
SDS = 20

base_direc = '../simulations_fig8_param_est/'
dt = 1e-6
sds_arr = np.arange(10,50,5)

# Load the two datasets
files = ['SP_' + str(SDS) + 'mm_CIR_CIR_base.npz', \
         'MP_' + str(SDS) + 'mm_CIR_CIR_base.npz']
titles = ["SP " + str(SDS) + ' mm', "MP " + str(SDS) + ' mm']

fig, axes = plt.subplots(1, 2, figsize=(6, 3), sharex=True, sharey=True)

for ax, filename, title in zip(axes, files, titles):

    with np.load(base_direc + filename) as data:
        w1_cir = data["w1_cir"]
        w1_optical = data["w1_opt"]
        kappa = data['kappa']
        w1_cir_gamma = data['w1_cir_gamma']
        stationary_w1_mean = data['stationary_w1_mean']
        stationary_w1_threshold = data['stationary_w1_threshold']
        w1_baseline = data['w1_baseline']

    # Flatten repeat and realization dimensions if necessary
    w1_cir = w1_cir.reshape(-1, w1_cir.shape[-1])
    w1_optical = w1_optical.reshape(-1, w1_optical.shape[-1])

    # Calculate statistics
    upp_perc = np.percentile(w1_cir, 90, axis=0)
    lower_perc = np.percentile(w1_cir, 10, axis=0)

    mean_val = w1_cir.mean(axis=0)
    std_val = w1_cir.std(axis=0)

    mean_opt = w1_optical.mean(axis=0)
    std_opt = w1_optical.std(axis=0)

    upp_opt = np.percentile(w1_optical, 90, axis=0)
    lower_opt = np.percentile(w1_optical, 10, axis=0)

    stationary_time = np.where(w1_cir_gamma.mean(axis=0) < stationary_w1_threshold)[0][0]
    time_arr = np.arange(1, w1_cir.shape[-1] + 1)

    # Plot
    ax.plot(time_arr, mean_val, 'k--',linewidth=1, label="CIR")
    ax.fill_between(time_arr, lower_perc, upp_perc, alpha=0.2, color='gray')
    ax.plot(time_arr, mean_opt,linewidth = 1.2,label="Optical")
    ax.fill_between(time_arr, lower_opt, upp_opt, alpha=0.2, color='tab:blue')
    ax.axvline(1/(kappa*dt), color = 'tab:red',linewidth = 1)
    ax.axvline(time_arr[stationary_time], linestyle = ':',color = 'tab:gray',
               linewidth = 1.8)
    ax.tick_params(labelsize=14)
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    ax.set_xlim((-5,270))
    # ax.set_xscale('log')
    # ax.set_xlabel("Time", fontsize=14)
    # ax.set_title(title, fontsize=14)
    # ax.legend()

# axes[0].set_ylabel("W1", fontsize=14)

plt.tight_layout()
# plt.show()
plt.savefig('W1_' + str(SDS) + 'mm_for_paper.png', dpi = 300)

# %% Supplement Fig. 

dt = 1e-6
sim_seed = 1995

sim_tpts = 399
sds_arr = np.arange(10,50,5)
time_arr = np.arange(1,400)

all_w1_cir = np.empty((len(sds_arr), sim_tpts))
all_w1_optical = np.empty((len(sds_arr), sim_tpts))

base_direc = '../simulations_fig8_param_est/'

for sdsidx, sds in enumerate(sds_arr):

    filename = 'MP_' + str(sds) + 'mm_CIR_CIR_base.npz'

    with np.load(base_direc + filename) as data:
        w1_cir = data["w1_cir"]
        w1_optical = data["w1_opt"]
        kappa = data['kappa']
        theta = data['theta']
        w1_cir_gamma = data['w1_cir_gamma']
        stationary_w1_mean = data['stationary_w1_mean']
        stationary_w1_threshold = data['stationary_w1_threshold']
        w1_baseline = data['w1_baseline']

        intensities_mean = data['intensities_mean']
        intensities_var = data['intensities_var']
        cir_mean = data['cir_mean']
        cir_var = data['cir_var']

    # Flatten repeat and realization dimensions if necessary
    w1_cir = w1_cir.reshape(-1, w1_cir.shape[-1])
    w1_optical = w1_optical.reshape(-1, w1_optical.shape[-1])
    
    all_w1_cir[sdsidx,:] = w1_cir.mean(axis=0)
    all_w1_optical[sdsidx,:] = w1_optical.mean(axis=0)

linewidths = np.linspace(4, 1, len(sds_arr))

indices = range(len(sds_arr))
colors = np.flipud(plt.cm.viridis(np.linspace(0, 1, len(sds_arr))))

fig, ax = plt.subplots(2,1,figsize=(6, 5), sharex = True)
for sdsidx, blue, lw in zip(indices,colors,linewidths):
    ax[0].plot(time_arr,all_w1_optical[sdsidx,:], color = blue, linewidth = lw)
    ax[1].plot(time_arr,all_w1_optical[sdsidx,:]/all_w1_cir[sdsidx,:],
                color = blue, linewidth = lw)

ax[0].set_xscale('log') 
ax[0].set_xlim((-5, 400))
ax[0].tick_params(labelsize=14)
ax[0].ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

ax[1].set_xscale('log')
ax[1].set_xlim((-5, 400))
ax[1].tick_params(labelsize=14)

# Grey legend handles showing linewidth only
legend_handles = [
    Line2D(
        [0], [0],
        color=color,
        linewidth=lw,
        label=str(sds_arr[sds_idx]) + ' mm'
    )
    for sds_idx, lw, color in zip(indices, linewidths, colors)]

ax[0].legend(
    handles=legend_handles,
    title='Source-detector',
    loc='center left',
    bbox_to_anchor=(1.02, 0.5),
    frameon=False
)

plt.tight_layout()

plt.savefig(
    'W1_with_different_SDS.png',
    dpi=300,
    bbox_inches='tight'
)






    