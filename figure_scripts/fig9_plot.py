
#%%

import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import os
from scipy.stats import ks_2samp

#%%

sim_tpts = 199
nreps = 100
cir_reps = 1000
all_seeds = np.arange(1957, 2457)

w1 = np.empty((len(all_seeds), nreps, sim_tpts))
w1_cir = np.empty((len(all_seeds), cir_reps, sim_tpts))
w1_cir_gamma_all = np.empty((len(all_seeds), cir_reps, sim_tpts))

stationary_thres = np.empty(len(all_seeds))
kappas = np.empty(len(all_seeds))
x0 = np.empty(len(all_seeds))

base_direc = '../simulations_phi0_param_est/'

def load_seed(args):
    seedidx, seed = args

    filename1 = os.path.join(
        base_direc, f'MP_20mm_seed_{seed}_CIR_CIR_base.npz')
    filename2 = os.path.join(
        base_direc, f'MP_realizations_20_mm_seed{seed}_boot8225_1000pls.npz')

    with np.load(filename1) as data:
        w1[seedidx] = data['w1_opt']
        w1_cir[seedidx] = data['w1_cir']
        w1_cir_gamma_all[seedidx] = data['w1_cir_gamma']
        kappas[seedidx] = data['kappa']
        stationary_thres[seedidx] = data['stationary_w1_threshold']

    with np.load(filename2) as data:
        x0[seedidx] = data['intensity'][0, 0, 0]

num_workers = 20

with ThreadPoolExecutor(max_workers=num_workers) as executor:
    list(tqdm(
        executor.map(load_seed, enumerate(all_seeds)),
        total=len(all_seeds),
        desc="Loading simulations"))

np.savez(base_direc + 'group_data.npz', x0 = x0, w1 = w1, 
         w1_cir = w1_cir, w1_cir_gamma_all = w1_cir_gamma_all, 
         kappas = kappas, stationary_thres = stationary_thres)

#%%

dt = 1e-6

w1_mean = w1.mean(axis=1)
w1_cir_mean = w1_cir.mean(axis=1)
w1_plot = w1_mean/w1_mean.max(axis=1, keepdims = True)

kappa_mean = kappas.mean()

time_arr = np.arange(1,sim_tpts + 1)

# %%

seeds_with_min = np.zeros(len(all_seeds))

for seedidx, seed in tqdm(enumerate(all_seeds), total = len(all_seeds)):

    stationary_time = np.where(w1_cir_gamma_all[seedidx,:,:].mean(axis=0) < stationary_thres[seedidx])[0]
    if len(stationary_time) > 1:
        stationary_time = stationary_time[0]
    else:
        stationary_time = 199

    trace = w1_plot[seedidx,:]
    smoothed = gaussian_filter1d(trace, sigma=2)
    mins, _ = find_peaks(-smoothed, prominence=0.05)
    mins = mins[mins<stationary_time]
    min = mins[0] if len(mins) > 0 else None

    if len(mins) == 0:
        smoothed = gaussian_filter1d(w1_mean[seedidx,:], sigma=2)
        # np.sort(np.abs(w1_mean[seedidx,:] - w1_cir_mean[seedidx,:]))
        indices = np.where(np.abs(smoothed - w1_cir_mean[seedidx, :]) < 2e-4)[0]

        valid_indices = indices[indices < stationary_time]

        if len(valid_indices) > 0:
            mins = np.array([valid_indices[0]])
            
    if len(mins)>0:
        seeds_with_min[seedidx] = mins[0]

#%% Fig. 9b

decay_times = 1/(kappas*dt)
decay_mean = decay_times.mean()
decay_left = decay_mean - decay_times.std()
decay_right = decay_mean - decay_times.std()

fig, ax = plt.subplots(figsize = (5.5,3.2))
for seedidx, seed in enumerate(all_seeds):
    if seeds_with_min[seedidx]:
        timeidx = int(seeds_with_min[seedidx])
        ax.plot(time_arr, w1_plot[seedidx], color='tab:blue',
                alpha=0.15, linewidth=0.7)

        ax.plot(time_arr[timeidx], w1_plot[seedidx,timeidx], marker = '.', color = 'tab:blue',
                markersize = 3)
        if w1_plot[seedidx,timeidx]>0.6:
            print(seedidx)
    else:
        ax.plot(time_arr, w1_plot[seedidx], color='silver',
            alpha=0.2, linewidth=0.7)

ax.axvline(decay_mean, linewidth = 1.3, color = 'tab:red')
ax.set_xscale('log')
ax.set_xlim([1,200])
ax.set_ylim([0,1.02])
# ax.set_xlabel('Time (s)')
# ax.set_ylabel('W1')
ax.tick_params(labelsize=15)
plt.tight_layout()
plt.savefig('all_w1.png', dpi = 300)

#%% Fig. 9c left 

min_indices = np.where(seeds_with_min>0)[0]

# Calculate common bin edges using the full dataset
bin_edges = np.histogram_bin_edges(x0, bins='fd')

fig, ax = plt.subplots(figsize=(5, 3))

n1, bins1, patches1 = ax.hist(x0, bins=bin_edges, alpha=0.4,
    density=True, color='tab:blue')

# Dark blue outline
ax.hist(x0, bins=bin_edges, density=True, histtype='step',
    color='royalblue', linewidth=0.5)

n2, bins2, patches2 = ax.hist(x0[min_indices],
    bins=bin_edges, alpha=0.4, density=True, color='tab:orange')

n2, bins2, patches2 = ax.hist(x0[min_indices], bins=bin_edges,
    histtype = 'step', density=True, color='darkorange')

ax.axvline(1,color = 'k', linestyle = '--')
ax.tick_params(labelsize=15)
ax.spines[['right', 'top']].set_visible(False)
plt.savefig('x0_histogram.png', dpi = 300)

#%% Fig. 9c right

w1_maxes = w1_mean.max(axis=1)

# Calculate common bin edges using the full dataset
bin_edges = np.histogram_bin_edges(w1_maxes, bins='fd')

fig, ax = plt.subplots(figsize=(5, 3))

n1, bins1, patches1 = ax.hist(w1_maxes, bins=bin_edges, alpha=0.4,
    density=True, color='tab:blue')

# Dark blue outline
ax.hist(w1_maxes, bins=bin_edges, density=True, histtype='step',
    color='royalblue', linewidth=0.5)

n2, bins2, patches2 = ax.hist(w1_maxes[min_indices],
    bins=bin_edges, alpha=0.4, density=True, color='tab:orange')

n2, bins2, patches2 = ax.hist(w1_maxes[min_indices], bins=bin_edges,
    histtype = 'step', density=True, color='darkorange')

ax.tick_params(labelsize=15)
ax.spines[['right', 'top']].set_visible(False)
plt.savefig('max_w1_histogram_for_phi0.png', dpi = 300)

#%% Not all I_0 < 0.25 contain dip

# Get counts in each bin
counts1, _ = np.histogram(x0, bins=bin_edges)
counts2, _ = np.histogram(x0[min_indices], bins=bin_edges)

# Percentage of original first-bin points retained in the subset
percentage = 100 * counts2[0] / counts1[0] if counts1[0] > 0 else np.nan

print(f"Percentage in first bin: {percentage:.2f}%")

#%% statistics of dip simulations

# the time array is offset by 0
# i.e. index 0 corresponds to the w1 distance at 1 us
subset = seeds_with_min[min_indices] + 1 

print(f"Dips min:  {subset.min():.4f}")
print(f"Dips max:  {subset.max():.4f}")
print(f"Dips mean: {subset.mean():.4f}")
print(f"Dips std:  {subset.std():.4f}")

print(f"Decorr mean:  {decay_times.mean():.4f}")
print(f"Dips std:  {decay_times.std():.4f}")
print(f"Alpha mean:  {kappas.mean():.4f}")
print(f"Alpha std:  {kappas.std():.4f}")

#%% not all I_0 < 0.25 has dip

indices_less_than_1 = set(np.where(x0 < 1)[0])

indices_less_than_1.issubset(set(min_indices))

#%% check if dip algo is working

seedidx = 10

stationary_time = np.where(w1_cir_gamma_all[seedidx,:,:].mean(axis=0) < stationary_thres[seedidx])[0]
if len(stationary_time) > 1:
    stationary_time = stationary_time[0]
else:
    stationary_time = 199

trace = w1_plot[seedidx,:]
smoothed = gaussian_filter1d(trace, sigma=2)
mins, _ = find_peaks(-smoothed, prominence=0.05)
mins = mins[mins<stationary_time]
min = mins[0] if len(mins) > 0 else None

if len(mins) == 0:
    smoothed = gaussian_filter1d(w1_mean[seedidx,:], sigma=2)
    indices = np.where(np.abs(smoothed - w1_cir_mean[seedidx, :]) < 2e-4)[0]

    valid_indices = indices[indices < stationary_time]

    if len(valid_indices) > 0:
        mins = valid_indices[0]

# plt.plot(time_arr, w1_mean[seedidx,:])
plt.plot(time_arr, w1_mean[seedidx,:])
plt.plot(time_arr, w1_cir_mean[seedidx,:])
plt.plot(time_arr[mins], w1_mean[seedidx,mins],'o')
plt.axvline(stationary_time,color = 'k')
plt.title(seedidx)

#%% Fig. 9a

seed_num = 40

filename = 'MP_20mm_seed_' + str(all_seeds[seed_num]) + '_CIR_CIR_base.npz'

with np.load(base_direc + filename) as data:
    w1_cir = data["w1_cir"]
    w1_optical = data["w1_opt"]
    kappa = data['kappa']
    theta = data['theta']
    sigma = data['sigma']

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

opt_mean = w1_optical.mean(axis=0)
timeidx = np.argmin(opt_mean[:50])

fig, axes = plt.subplots(figsize = (6,3.5))

# Plot
axes.plot(time_arr, mean_val, 'k--',linewidth=1, label="CIR")
axes.fill_between(time_arr, lower_perc, upp_perc, alpha=0.2, color='gray')
axes.plot(time_arr, mean_opt,linewidth = 1.2,label="Optical")
axes.fill_between(time_arr, lower_opt, upp_opt, alpha=0.2, color='tab:blue')
axes.axvline(1/(kappas[seed_num]*dt), color = 'tab:red')
axes.axvline(stationary_time, linestyle = ':',linewidth = 1.8,color = 'tab:gray')
axes.tick_params(labelsize=15)
axes.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
# axes.set_xscale('log')

plt.savefig('w1_plot_seed' + str(all_seeds[seed_num]) + '.png',dpi=300)
print(x0[seed_num])

