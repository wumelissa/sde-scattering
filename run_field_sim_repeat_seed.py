
"""
Run SP and MP optical-field simulations from a JSON config.

Usage:
    python run_field_sim_perc.py --config sim_config.json
    python run_field_sim_perc.py --config sim_config.json --phase-seeds 1957 1958 1959

The optional phase-seed sweep holds the sampled photon paths and Brownian
increments fixed, varying only the initial random phases.  A separate
cfg['seed_paths'] can override the photon-path seed (default: cfg['seed']).
"""

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm
from simIntensity import simulateIntensity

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

def simulate_one_realization_all_vars(args):
    (child_seed, variances, phi0_by_seed,
     ntpts, chunk_size) = args

    rng = np.random.default_rng(child_seed)

    nvars = variances.shape[0]
    nphase_seeds, num_pls = phi0_by_seed.shape

    is_sp = variances.shape[1] == 1

    # Each phase seed gets its own field, with the SAME Brownian trajectory.
    field_sum = np.zeros((nphase_seeds, nvars, ntpts), dtype=np.complex128)

    for j0 in range(0, num_pls, chunk_size):
        j1 = min(j0 + chunk_size, num_pls)
        nj = j1 - j0

        # Independent Brownian increments for each phasor,
        # shared across rho values AND all initial-phase seeds.
        normal = rng.standard_normal((ntpts - 1, nj)).astype(np.float32)

        # The only difference between seed variants is the initial phasor.
        # Shape: (nj, nphase_seeds). Apply to the same exp(i * phase_noise).
        initial_phasors = np.exp(1j * phi0_by_seed[:, j0:j1]).T

        for vidx in range(nvars):

            if is_sp:
                # Single SP variance shared by all phasors
                var_j = variances[vidx, 0]
            else:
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


def sample_paths(cfg, tof, num_pls, k, mode_seed, seed_paths):
    """
    SP: One varPhase, attenuation, and static phase
        per rho, shared by all contributing phasors.

    MP: Stratified random selection of num_pls paths,
        preserving correspondence between properties.
    """

    rho_arr = cfg["rho_arr"]
    nvars = len(rho_arr)

    ncols = 1 if tof else num_pls

    variances = np.empty((nvars, ncols), dtype=np.float64)
    static_phases = np.empty_like(variances)

    for ridx, rho in enumerate(rho_arr):

        # Use the same photon-path sample for every initial-phase seed.
        # Preserve the original per-rho RNG behavior for a single seed.
        pool_rng = np.random.default_rng(seed_paths)

        (pathlength, pl_samples, numScatteringEvents,
         varPhase, static_phase, __) = get_pl_samples(
            cfg["Db"], rho, cfg["dt"], cfg["g"],
            cfg["n_in"], cfg["mua"], cfg["mus_p"],
            cfg["wv"], k, cfg["total_pls"],
            tof=tof, rng=pool_rng)

        if tof:
            # SP: expect one common value per property
            def single_value(x, name):
                x = np.asarray(x).reshape(-1)

                if x.size != 1:
                    raise ValueError(
                        f"SP expected one {name} value "
                        f"for rho={rho}, got {x.size}")

                return x[0]
            
            # att = 1
            variances[ridx, 0] = single_value(varPhase, "varPhase")
            static_phases[ridx, 0] = single_value(
                static_phase, "static_phase")

        else:
            # MP: select actual photon paths
            varPhase = np.asarray(varPhase).reshape(-1)
            static_phase = np.asarray(static_phase).reshape(-1)

            if not (len(varPhase) == len(static_phase)
                    == cfg["total_pls"]):
                raise ValueError(
                    "Unexpected number of MP photon paths")

            # Select paths at evenly spaced percentiles of varPhase
            sorted_idx = np.argsort(varPhase)

            percentiles = (np.arange(num_pls) + 0.5) / num_pls
            positions = np.rint(percentiles * (len(varPhase) - 1)).astype(int)

            idx = sorted_idx[positions]

            variances[ridx] = varPhase[idx]
            static_phases[ridx] = static_phase[idx]

    if np.any(variances < 0):
        raise ValueError("Negative phase variance")

    return variances, static_phases


def run_one(cfg, mode, num_pls, executor, repeats=1, phase_seeds=None):
    """
    Run all realizations and source-detector separations
    for one simulation mode and photon-path count.
    Combine all seed_boot repetitions into one file per rho and phase seed.
    Brownian increments are generated ONCE per realization, then reused
    across all initial-phase configurations.
    """

    tof = int(mode == "SP")
    mode_seed = 1 if tof else 0

    k = 2 * np.pi * cfg["n_in"] / cfg["wv"]

    seed_paths = int(cfg.get("seed_paths", cfg["seed"]))
    if phase_seeds is None:
        phase_seeds = [int(cfg["seed"])]
    phase_seeds = [int(seed) for seed in phase_seeds]

    variances, static_phases = sample_paths(
        cfg, tof, num_pls, k, mode_seed, seed_paths
    )

    # Initial random phase shared across rho and bootstrap realizations,
    # but different for each phase seed. Shape (nphase_seeds, num_pls).
    phi0_by_seed = np.stack([
        np.random.default_rng(seed).uniform(0, 2 * np.pi, size=num_pls)
        for seed in phase_seeds
    ])

    nvars = len(cfg["rho_arr"])
    B = cfg["B"]
    ntpts = cfg["ntpts"]

    outdir = Path(cfg["output_dir"])
    outdir.mkdir(parents=True, exist_ok=True)

    # Different bootstrap seed for each repetition
    boot_seeds = np.arange(cfg["seed_boot"], cfg["seed_boot"] + repeats)

    batch_size = cfg["batch_size"]

    out_shape = (len(phase_seeds), nvars, repeats, B, ntpts)

    # With several phase seeds, a temporary .npy memory map keeps the
    # additional output from consuming all available RAM. It is deleted
    # once the usual per-seed, per-rho .npz files have been written.
    with tempfile.TemporaryDirectory(prefix="phase_sweep_", dir=outdir) as tmpdir:
        intensities_all = np.lib.format.open_memmap(
            Path(tmpdir) / "intensities.npy", mode="w+",
            dtype=np.float32, shape=out_shape
        )

        with tqdm(total=B * repeats, desc=f"{mode} {num_pls} paths", unit="realization") as progress:

            for repeat in range(repeats):

                boot_seed = int(boot_seeds[repeat])

                print(f"\nRepetition {repeat + 1}/{repeats}, seed_boot={boot_seed}", flush=True)

                # Independent realization seeds for this repetition;
                # independent of the phase seeds.
                seeds = np.random.SeedSequence([boot_seed, mode_seed, num_pls]).spawn(B)

                for start in range(0, B, batch_size):
                    stop = min(start + batch_size, B)

                    tasks = (
                        (seeds[i], variances, phi0_by_seed, ntpts, cfg["chunk_size"])
                        for i in range(start, stop)
                    )

                    results = executor.map(simulate_one_realization_all_vars, tasks)

                    for offset, intensities in enumerate(results):

                        # intensities shape: (phase_seeds, rho, ntpts)
                        intensities_all[:, :, repeat, start + offset, :] = intensities

                        progress.update(1)

        intensities_all.flush()

        # Save same legacy array shape (repeats, B, ntpts) per seed/rho.
        for seed_idx, phase_seed in enumerate(phase_seeds):
            for ridx, rho in enumerate(cfg["rho_arr"]):

                rho_label = f"{rho:g}"

                if repeats == 1:
                    boot_label = f"boot{cfg['seed_boot']}"
                else:
                    boot_label = f"boot{boot_seeds[0]}_to_{boot_seeds[-1]}"

                filename = (
                    f"{mode}_realizations_{rho_label}_mm_"
                    f"seed{phase_seed}_{boot_label}_{num_pls}pls.npz"
                )

                outfile = outdir / filename

                np.savez(outfile,
                    intensity=intensities_all[seed_idx, ridx],
                    Db=cfg["Db"],
                    dt=cfg["dt"],
                    ntpts=ntpts,
                    rho=rho,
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
                    varPhase=variances[ridx],
                    static_phase=static_phases[ridx])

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

    if any(mode not in ("SP", "MP")
           for mode in cfg["modes"]):
        raise ValueError(
            "modes must contain only SP and MP")

    for key in ("B", "ntpts", "batch_size",
                "chunk_size", "max_workers"):
        if cfg[key] < 1:
            raise ValueError(f"{key} must be positive")

    if cfg["wv"] <= 0 or cfg["dt"] <= 0:
        raise ValueError("wv and dt must be positive")


def main():

    parser = argparse.ArgumentParser(description="Run SP and MP optical-field simulations")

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

    cfg["phase_seeds"] = list(range(
    cfg["phase_seed_start"],
    cfg["phase_seed_start"] + cfg["n_phase_seeds"]))

    validate(cfg)

    phase_seeds = args.phase_seeds
    if phase_seeds is None:
        phase_seeds = cfg.get("phase_seeds", [cfg["seed"]])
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

        for mode in cfg["modes"]:
            for num_pls in cfg["pl_counts"]:

                print(f"\nRunning {mode}, num_pls={num_pls}, repeats={args.repeats}", flush=True)

                run_one(
                    cfg, mode, num_pls, executor,
                    repeats=args.repeats, phase_seeds=phase_seeds
                )

if __name__ == "__main__":
    main()
