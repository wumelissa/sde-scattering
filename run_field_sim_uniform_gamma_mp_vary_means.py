
"""
Run MP optical-field simulations from a JSON config.

Usage:
    python run_field_sim_uniform_gamma_mp_only.py --config sim_config.json
    python run_field_sim_uniform_gamma_mp_only.py --config sim_config.json --phase-seeds 1957 1958 1959

Across mean conditions, photon paths are generated from shared uniform
quantiles and Brownian increments are held fixed for each realization.
A separate cfg['seed_paths'] can override the photon-path seed
(default: cfg['seed']).
"""

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
import numpy as np
from tqdm import tqdm
from scipy.stats import gamma

def simulate_one_realization_all_vars(args):
    (child_seed, variances, phi0_by_seed,
     ntpts, chunk_size) = args

    rng = np.random.default_rng(child_seed)

    nvars = variances.shape[0]
    nphase_seeds, num_pls = phi0_by_seed.shape

    # Each phase seed gets its own field, with the SAME Brownian trajectory.
    field_sum = np.zeros((nphase_seeds, nvars, ntpts), dtype=np.complex128)

    for j0 in range(0, num_pls, chunk_size):
        j1 = min(j0 + chunk_size, num_pls)
        nj = j1 - j0

        # Independent Brownian increments for each phasor,
        # shared across all means AND all initial-phase seeds.
        normal = rng.standard_normal((ntpts - 1, nj)).astype(np.float32)

        # The only difference between seed variants is the initial phasor.
        # Shape: (nj, nphase_seeds). Apply to the same exp(i * phase_noise).
        initial_phasors = np.exp(1j * phi0_by_seed[:, j0:j1]).T

        for vidx in range(nvars):

            # Path-dependent MP variances
            var_j = variances[vidx, j0:j1]

            increments = normal * np.sqrt(var_j)

            phase_noise = np.empty((ntpts, nj), dtype=np.float64)

            phase_noise[0] = 0.0
            phase_noise[1:] = np.cumsum(increments, axis=0)

            # Matrix multiplication combines this one Brownian trajectory
            # with all starting-phase configurations simultaneously.
            phase_phasors = np.exp(1j * phase_noise)
            field_sum[:, vidx, :] += (phase_phasors @ initial_phasors).T

    intensities = np.abs(field_sum) ** 2 / num_pls

    return intensities.astype(np.float32)

def sample_paths_uniform(cfg, num_pls, seed_paths):
    means = np.asarray(cfg["means"], dtype=np.float64)
    variance = float(cfg["variance"])

    rng = np.random.default_rng(seed_paths)

    # Fixed variance; bounds shift with the prescribed mean.
    half_width = np.sqrt(3 * variance)
    lower = means - half_width
    upper = means + half_width

    if np.any(lower <= 0):
        raise ValueError("Uniform distribution has non-positive lower bounds.")

    # Shared uniform quantiles across mean conditions.
    u = rng.uniform(0, 1, size=num_pls)

    # Shape: (n_means, num_pls)
    samples = lower[:, None] + (upper - lower)[:, None] * u[None, :]

    if np.any(samples <= 0):
        raise ValueError(f"Array contains {np.count_nonzero(samples <= 0)} non-positive values!")

    return samples

def sample_paths_gamma(cfg, num_pls, seed_paths):
    means = np.asarray(cfg["means"], dtype=np.float64)
    variance = float(cfg["variance"])

    shape = means**2 / variance
    scale = variance / means

    rng = np.random.default_rng(seed_paths)

    # Shared uniform quantiles across mean conditions.
    u = rng.uniform(0, 1, size=num_pls)

    # Shape: (n_means, num_pls)
    samples = gamma.ppf(u[None, :], a=shape[:, None], scale=scale[:, None])

    if np.any(~np.isfinite(samples)) or np.any(samples <= 0):
        raise ValueError("Gamma samples must be finite and strictly positive.")

    return samples

def run_one(cfg, num_pls, executor, repeats=1, phase_seeds=None):
    """
    Run all MP realizations and mean conditions
    for one photon-path count.
    Combine all seed_boot repetitions into one file per mean and phase seed.
    Brownian increments are generated ONCE per realization, then reused
    across all initial-phase configurations.
    """

    k = 2 * np.pi * cfg["n_in"] / cfg["wv"]

    seed_paths = int(cfg.get("seed_paths", cfg["seed"]))
    if phase_seeds is None:
        phase_seeds = [int(cfg["seed"])]
    phase_seeds = [int(seed) for seed in phase_seeds]

    if cfg['phase_diffusion_dist'] == 'gamma':
        variances = sample_paths_gamma(cfg, num_pls, seed_paths)
    elif cfg['phase_diffusion_dist'] == 'uniform':
        variances = sample_paths_uniform(cfg, num_pls, seed_paths)
    else:
        raise ValueError('Only gamma and uniform phase diffusion distributions supported')

    # Initial random phase shared across means and bootstrap realizations,
    # but different for each phase seed. Shape (nphase_seeds, num_pls).
    phi0_by_seed = np.stack([
        np.random.default_rng(seed).uniform(0, 2 * np.pi, size=num_pls)
        for seed in phase_seeds])

    nvars = len(cfg["means"])
    B = cfg["B"]
    ntpts = cfg["ntpts"]

    outdir = Path(cfg["output_dir"])
    outdir.mkdir(parents=True, exist_ok=True)

    # Different bootstrap seed for each repetition
    boot_seeds = np.arange(cfg["seed_boot"], cfg["seed_boot"] + repeats)

    batch_size = cfg["batch_size"]

    out_shape = (len(phase_seeds), nvars, repeats, B, ntpts)

    if repeats == 1:
        boot_label = f"boot{cfg['seed_boot']}"
    else:
        boot_label = f"boot{boot_seeds[0]}_to_{boot_seeds[-1]}"

    # With several phase seeds, a temporary .npy memory map keeps the
    # additional output from consuming all available RAM. It is deleted
    # once the per-seed, per-mean .npz files have been written.
    with tempfile.TemporaryDirectory(prefix="phase_sweep_", dir=outdir) as tmpdir:
        intensities_all = np.lib.format.open_memmap(
            Path(tmpdir) / "intensities.npy", mode="w+",
            dtype=np.float32, shape=out_shape)

        with tqdm(total=B * repeats, desc=f"MP {num_pls} paths", unit="realization") as progress:

            for repeat in range(repeats):

                boot_seed = int(boot_seeds[repeat])

                print(f"\nRepetition {repeat + 1}/{repeats}, seed_boot={boot_seed}", flush=True)

                # Independent realization seeds for this repetition;
                # independent of the phase seeds.
                # Keep the legacy MP seed stream (mode_seed = 0).
                seeds = np.random.SeedSequence([boot_seed, 0, num_pls]).spawn(B)

                for start in range(0, B, batch_size):
                    stop = min(start + batch_size, B)

                    tasks = (
                        (seeds[i], variances, phi0_by_seed, ntpts, cfg["chunk_size"])
                        for i in range(start, stop)
                    )

                    results = executor.map(simulate_one_realization_all_vars, tasks)

                    for offset, intensities in enumerate(results):

                        # intensities shape: (phase_seeds, means, ntpts)
                        intensities_all[:, :, repeat, start + offset, :] = intensities

                        progress.update(1)

        intensities_all.flush()

        # Save same legacy array shape (repeats, B, ntpts) per seed/mean.
        for seed_idx, phase_seed in enumerate(phase_seeds):
            for sidx, mean in enumerate(cfg["means"]):

                # Keep distinct mean values distinct in filenames.
                mean_label = f"{mean:.4e}"

                filename = (
                    f"MP_realizations_dist_mean_{mean_label}_"
                    f"seed{phase_seed}_{boot_label}_{num_pls}pls.npz")

                outfile = outdir / filename

                np.savez(outfile,
                    intensity=intensities_all[seed_idx, sidx],
                    Db=cfg["Db"],
                    dt=cfg["dt"],
                    ntpts=ntpts,
                    g=cfg["g"],
                    n=cfg["n_in"],
                    mua=cfg["mua"],
                    mus_p=cfg["mus_p"],
                    wv=cfg["wv"],
                    k=k,
                    num_pls=num_pls,
                    seed=phase_seed,
                    seed_paths=seed_paths,
                    seed_boot=cfg["seed_boot"],
                    seed_boot_values=boot_seeds,
                    repeats=repeats,
                    B=B,
                    pl_mean=mean,
                    pl_variance=cfg["variance"],
                    phase_diffusion_dist=cfg["phase_diffusion_dist"],
                    varPhase=variances[sidx])

                print(f"Saved {outfile}", flush=True)

        del intensities_all


def validate(cfg):
    """Validate basic configuration parameters."""

    if cfg["total_pls"] < 1:
        raise ValueError("total_pls must be positive")

    if any(n < 1 or n > cfg["total_pls"]
           for n in cfg["pl_counts"]):
        raise ValueError(
            "Every pl_counts value must be between "
            "1 and total_pls")

    for key in ("B", "ntpts", "batch_size",
                "chunk_size", "max_workers"):
        if cfg[key] < 1:
            raise ValueError(f"{key} must be positive")

    if cfg["wv"] <= 0 or cfg["dt"] <= 0:
        raise ValueError("wv and dt must be positive")

    means = np.asarray(cfg["means"], dtype=float)
    variance = float(cfg["variance"])

    if means.ndim != 1 or means.size == 0:
        raise ValueError("means must be a nonempty array of path-length means.")
    if np.any(~np.isfinite(means)) or np.any(means <= 0):
        raise ValueError("All target means must be finite and positive.")
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("The fixed path-length variance must be finite and positive.")
    if cfg["phase_diffusion_dist"] not in ("uniform", "gamma"):
        raise ValueError("Only gamma and uniform distributions supported.")
    if cfg["phase_diffusion_dist"] == "uniform" and np.any(means <= np.sqrt(3 * variance)):
        raise ValueError("For positive uniform path lengths, every mean must exceed sqrt(3 * variance).")
    if len({f"{mean:.4e}" for mean in means}) != means.size:
        raise ValueError("Two means produce the same filename at .4e precision.")


def main():

    parser = argparse.ArgumentParser(description="Run MP optical-field simulations")

    parser.add_argument("--config", required=True, help="Path to JSON configuration file")
    parser.add_argument("--repeats", type=int, default=1, help="Number of repetitions with different seed_boot values")
    parser.add_argument(
        "--phase-seeds", type=int, nargs="+", default=None,
        help="Initial-phase seeds to sweep while reusing Brownian increments "
             "(default: cfg['phase_seeds'] or [cfg['seed']])"
    )

    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats must be positive")

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)

    validate(cfg)

    phase_seeds = args.phase_seeds
    if phase_seeds is None:
        phase_seeds = cfg.get("phase_seeds")
    if phase_seeds is None:
        if "phase_seed_start" in cfg and "n_phase_seeds" in cfg:
            start = cfg["phase_seed_start"]
            phase_seeds = list(range(start, start + cfg["n_phase_seeds"]))
        else:
            phase_seeds = [cfg["seed"]]
    if not phase_seeds or len(set(phase_seeds)) != len(phase_seeds):
        parser.error("phase seeds must be a nonempty list of distinct integers")
    if any(not isinstance(seed, (int, np.integer)) or seed < 0 for seed in phase_seeds):
        parser.error("phase seeds must be nonnegative integers")

    print(
        f"Phase seeds: {phase_seeds}; "
        f"path seed: {cfg.get('seed_paths', cfg['seed'])}; "
        f"bootstrap start seed: {cfg['seed_boot']}", flush=True
    )

    # Reuse one process pool across all simulations
    with ProcessPoolExecutor(max_workers=cfg["max_workers"]) as executor:

        for num_pls in cfg["pl_counts"]:

            print(f"\nRunning MP, num_pls={num_pls}, repeats={args.repeats}", flush=True)

            run_one(
                cfg, num_pls, executor,
                repeats=args.repeats, phase_seeds=phase_seeds
            )
    src = Path(args.config).resolve()
    dst = (Path(cfg["output_dir"]) / src.name).resolve()

    if src != dst:
        shutil.copy2(src, dst)

if __name__ == "__main__":
    main()
