This repository provides all code and figure scripts associated with the manuscript "Stochastic differential equation models of laser speckle applied to dynamic light scattering and diffusing wave spectroscopy: theory and simulation". This was created in an effort to contribute to open-source science and maintain reproducibility of results. As it is currently presented, this repository is not yet a polished software package meant for large-scale use. I am mostly providing this as a reference for the methodology and analyses that were used in the above publication. If the interested reader has questions or concerns about any of the code, please feel free to email wu dot melissa dot m at gmail dot com. 

The dependencies for the code are listed in the import statements at the top of the Python scripts.

### Figure 6

All of the data generation, analysis, and figure code for Fig. 6 can be found in `sp_validation.py`. The script is not meant to be run directly from the command line, more like a Jupyter notebook; I have demarcated cell lines for the code snippets that should be run together.  

### Figure 8

The simulation and analysis follows the steps in the transition density analysis described in Appendix F.

**Data reproduction**: Run the following lines in the terminal to generate the necessary data (this is going to take a while and be sure to change max_workers depending on the server you use):

Step 1:
`python run_feld_sim_repeat_seed.py --config sim_config_record_fig8.json --repeats 200`

Step 2:
`python run_feld_sim_repeat_seed.py --config sim_config_record_fig8_param_est.json`

Step 3 (run only after first two steps have been completed, and importantly change the parameters at the top of the script to be consistent with the above config and repetition number):
`python fast_CIR_CIR_noise_loop.py`

**Figure generation**: Run the code in `./figure_scripts/fig8_plot.py`

### Figure 9

The simulation and analysis follows the steps in the transition density analysis described in Appendix F.

**Data reproduction**: Run the following lines in the terminal to generate the necessary data (this is going to take a while and be sure to change max_workers depending on the server you use):

Step 1:
`python run_feld_sim_repeat_seed.py --config sim_config_record_fig9.json --repeats 100`

Step 2:
`python run_feld_sim_repeat_seed.py --config sim_config_record_fig9_param_est.json`

Step 3 (run only after first two steps have been completed, and importantly change the parameters at the top of the script to be consistent with the above config and repetition number):
`python fast_CIR_CIR_noise_loop.py`

**Figure generation**: Run the code in `./figure_scripts/fig9_plot.py`.

### Table 3

After generating the data for Fig. 8 and Supplement Fig. 4 (all in the Fig. 8 data reproduction instructions), run the code in `mp_autocorrelations.py`.

### Supplement Fig. 2

After generating the data for Fig. 8 and Supplement Fig. 4 (all in the Fig. 8 data reproduction instructions), run the code in `calculate_w1_against_different_kappa.py` and run the last section in `./figure_scripts/fig8_plot.py`.

### Supplement Fig. 3

**Data reproduction**: Data needs to be produced for three phase diffusion distribution trials as shown in the three rows of Supplement Fig. 3. 

**Fixed mean different variance**:

Step 1:
`python run_feld_sim_uniform_gamma_mp_vary_std.py --config sim_config_gamma_vary_std.json --repeats 100`

Step 2:
`python run_feld_sim_uniform_gamma_mp_vary_std.py --config sim_config_gamma_vary_std_param_est.json` 

Step 3:
`python fast_CIR_CIR_noise_vary_std.py` 

**Fixed variances different means**:

Step 1:
`python run_feld_sim_uniform_gamma_mp_vary_means.py --config sim_config_gamma_vary_mean.json --repeats 100`

Step 2:
`python run_feld_sim_uniform_gamma_mp_vary_means.py --config sim_config_gamma_vary_mean_param_est.json` 

Step 3:
`python fast_CIR_CIR_noise_vary_mean.py` 

**Fixed coeff. of variation**:

Step 1:
`python run_feld_sim_uniform_gamma_mp_fixed_cv.py --config sim_config_gamma_fix_cv.json --repeats 100`

Step 2:
`python run_feld_sim_uniform_gamma_mp_fixed_cv.py --config sim_config_gamma_fix_cv_param_est.json` 

Step 3:
`python fast_CIR_CIR_cv.py` 

After all the results for all three trials are finished generating, run the code in the figure script, `./supplement_fig3`.

### Supplement Fig. 4

Same data generation, analysis, and figure script as Fig. 8.