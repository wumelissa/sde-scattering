#!/usr/bin/env python

import numpy as np
import psutil
from scipy.sparse import csr_array, issparse, load_npz
from memory_profiler import memory_usage
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import os

def calculate_acf_quick(chunk, tau_indices):

    '''
    internal, called by calculate_acf_parallel
    '''
    # if test:
    #     chunk = chunk.astype('float64')
    # else:

    acfs = []
    for tau_idx in tau_indices:
        product = chunk[:, tau_idx+1:] * chunk[:, :-tau_idx-1]
        acf = np.mean(product, axis=1)
        acfs.append(acf)
            
    acfs = np.stack(acfs,axis=1)
    return acfs

def calculate_acf_parallel(input_signal,
                                  dt,
                                  integration_time,
                                  overlap = 1,
                                  use_jit = 1,
                                  normalize = 1,
                                  free_mem_prop_to_use = 0.5,
                                  max_lag=1e-2,
                                  num_taus = 50,
                                  maxw=10, 
                                  disable_tqdm = True):
    '''
    calculate ACF throughout time
    need to test GPU acceleration
    '''

    temporal = input_signal.shape[1]
    # memory calculation
    total_bytes = psutil.virtual_memory().free * free_mem_prop_to_use

    # calculating timepoints
    num_tpts_sampled = int(np.floor(integration_time / dt))
    total_timepts = int(np.floor(temporal / (num_tpts_sampled/overlap)))

    # calculating lags
    time_arr = np.arange(1, temporal)*dt
    lag_arr=np.logspace(np.log10(dt),np.log10(max_lag),num=num_taus)
    lag_indices = [np.argmin(np.abs(tau - time_arr)) for tau in lag_arr]
    lag_indices,unique_indices=np.unique(lag_indices,return_index=True)
    valid_indices = lag_indices<num_tpts_sampled-1
    lag_indices = lag_indices[valid_indices].astype(int)
    lag_arr = time_arr[lag_indices]

    start_indices = np.array([int((num_tpts_sampled/overlap)*tpt_idx) for tpt_idx in range(total_timepts)])
    valid_indices = start_indices+num_tpts_sampled<temporal+1
    start_indices = start_indices[valid_indices]
    

    # calculate how much memory a single chunk takes up
    start_idx = 0
    chunk = input_signal[:, start_idx:start_idx + num_tpts_sampled]    
    if issparse(chunk):
        if normalize:
            chunk = csr_array((chunk.T/chunk.mean(axis=1)).T)
        mem_usage = memory_usage((calculate_acf_quick,(chunk,lag_indices)))*1048576 # output is in MiB, convert to bytes
    else:
        if normalize:
            chunk=np.asarray(chunk/chunk.mean(axis=1,keepdims=True))
        else:
            chunk = np.asarray(chunk)
        
        mem_usage = memory_usage((calculate_acf_quick,(chunk,tuple([int(lag_idx) for lag_idx in lag_indices]))))*1048576 # output is in MiB, convert to bytes

    # set number of workers
    max_parall_proc = int(np.floor(total_bytes/max(mem_usage))) # maximum parallel processes that RAM can take at once
    maxw = min(maxw,os.cpu_count()) # make sure default maxw is less than number of cpus
    nworkers = min(maxw,max_parall_proc) # set number of workers based off defind maxw and memory constraints

    results = [None] * len(start_indices)  

    with ThreadPoolExecutor(max_workers=nworkers) as executor:
        
        future_to_index = {}
        
        # submit parallel jobs
        for tpt_idx in tqdm(range(len(start_indices)),desc = 'Autocorrelating', disable = disable_tqdm):
            start_idx = start_indices[tpt_idx]
            chunk = input_signal[:, start_idx:start_idx + num_tpts_sampled]
            if issparse(chunk):
                if normalize:
                    chunk = csr_array((chunk.T/chunk.mean(axis=1)).T)
                future = executor.submit(calculate_acf_quick, chunk,lag_indices)
            else:
                if normalize:
                    chunk=np.asarray(chunk/chunk.mean(axis=1,keepdims=True))
                else:
                    chunk = np.asarray(chunk)
                
                future = executor.submit(calculate_acf_quick, chunk,tuple([int(lag_idx) for lag_idx in lag_indices]))

            # future = executor.submit(calculate_acf_quick, chunk,lag_indices)
            future_to_index[future] = tpt_idx

        # reorder them to correct point in time
        for future in as_completed(future_to_index):
            result = future.result()
            tpt_idx = future_to_index[future]  # Retrieve the index mapped to this future
            results[tpt_idx] = result  # Store the result at the correct index
    
    # breakpoint()
    # results will be npix x nlags x ntpts array
    results = np.stack(results,axis=2)

    return results, lag_arr

def calculate_acf(input_signal,
                  dt,
                  max_lag=1e-2,
                  num_taus = 50):
    
    """ 
    calculates unbiased autocorrelation of 2D array

    Input:
    input_signal: input signal
    time_arr: time array of signal
    max_lag: maximum lag value

    Output:
    acf: autocorrelation
    lag_arr: lag array

    """
    spatial = input_signal.shape[0]

    time_arr = np.arange(1, input_signal.shape[1])*dt
    lag_arr=np.logspace(np.log10(dt),np.log10(max_lag),num=num_taus)
    lag_indices = [np.argmin(np.abs(tau - time_arr)) for tau in lag_arr]
    lag_indices,unique_indices=np.unique(lag_indices,return_index=True)
    lag_indices = lag_indices.astype(int)
    lag_arr=lag_arr[unique_indices]

    if issparse(input_signal):
        # JAX sparse calculations cannot handle large arrays operations for now, tabling usage of BCOO sparse
        # avg = input_signal.mean(axis=1)
        # jinput = sparse.BCOO.from_scipy_sparse(input_signal)
        # jinput = (jinput.T/avg).T
        input_signal = csr_array((input_signal.T/input_signal.mean(axis=1)).T)
    else:
        input_signal=input_signal/input_signal.mean(axis=1,keepdims=True)

    acf=np.empty((spatial,len(lag_indices)))

    for idx, lag in enumerate(tqdm(lag_indices)):
        # set_trace()
        acf[:,idx] = (input_signal[:,lag+1:]*input_signal[:,:-lag-1]).mean(axis=1)

    return acf, lag_arr


'''
This should be used with jax.vmap()!!!
'''
def calculate_single_acf(input_signal,
                  dt,
                  max_lag=1e-2,
                  num_taus = 50):
    
    """ 
    calculates unbiased autocorrelation of 1D array

    Input:
    input_signal: input signal
    time_arr: time array of signal
    max_lag: maximum lag value

    Output:
    acf: autocorrelation
    lag_arr: lag array

    """

    time_arr = np.arange(1, len(input_signal))*dt
    lag_arr=np.logspace(np.log10(dt),np.log10(max_lag),num = num_taus)
    
    input_signal=input_signal/input_signal.mean()

    lag_indices = [np.argmin(np.abs(tau - time_arr)) for tau in lag_arr]
    lag_indices,unique_indices=np.unique(lag_indices,return_index=True)
    lag_indices = [int(lag) for lag in lag_indices]
    lag_arr=time_arr[lag_indices]
    
    acf=np.empty(len(lag_indices))

    for idx, lag in enumerate(lag_indices):
        acf[idx] = (input_signal[lag+1:]*input_signal[:-lag-1]).mean()

    return acf, lag_arr