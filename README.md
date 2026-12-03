# ADTDHF.jl

[English](README.md) · [日本語](README.ja.md)

ADTDHF.jl solves static and time-dependent Hartree–Fock equations for atomic nuclei on an NVIDIA GPU. It implements two ways to evaluate the action of a Skyrme Hamiltonian on occupied orbitals. One differentiates the discrete energy with Enzyme.jl. The other uses explicit derivatives. You can run either method or compare them on the same physical inputs.

## Choose a calculation

Run the commands from the repository root. The output paths below are relative to the result directory printed by the launcher.

| What do you want to calculate? | Arguments to `python3 scripts/run.py` | Default input | First result to read |
|---|---|---|---|
| Compare the ground-state energy and convergence of ¹⁶O | `oxygen-hf --method compare` | [oxygen16.toml](configs/oxygen16.toml), 40³ HF grid | `comparison.toml` → `final_energy_ad_minus_manual_MeV`. The `ad` and `manual` tables give final energies, iteration counts and maximum HF residuals. |
| Follow a ¹⁶O + ¹⁶O collision | `oxygen-collision --method ad` | [oxygen16.toml](configs/oxygen16.toml), 96³ grid, 100 MeV center-of-mass energy, 2 fm impact parameter, 400 fm/c | `observables.tsv` gives energy, radius and fragment separation over time. `collision.toml` gives completion status and the density-frame index. |
| Find the isovector dipole resonance of ⁴⁸Ca | `calcium-dipole --method ad` | [calcium48.toml](configs/calcium48.toml), 48³ grid, 2000 fm/c each for the control and kicked trajectories | `strength.tsv` gives strength versus energy. In `spectrum.toml`, the `resonance` table gives peaks and 10–30 MeV band centroids for each window. |

## Run the ¹⁶O comparison

Use a Linux GPU compute host with Julia **1.13.2**, Python **3.11 or later**, and a working NVIDIA CUDA driver. The pinned environment uses CUDA.jl **6.2.2** and Enzyme.jl **0.13.211**. The ¹⁶O HF comparison and a 10 fm/c collision comparison have been run on an NVIDIA RTX 5000 Ada Generation. [Pinned project](environments/linux/Project.toml) · [Manifest](environments/linux/Manifest.toml)

```sh
julia --startup-file=no --project=environments/linux -e 'using Pkg; Pkg.instantiate()'
python3 scripts/run.py oxygen-hf --method compare
```

The launcher uses the first visible GPU. Set `CUDA_VISIBLE_DEVICES` to select one on a multi-GPU host. Each invocation creates a new directory under `runs/`. Set `ADTDHF_OUTPUT` to use another output root. For the HF example, open `comparison.tsv` to follow both energies and residuals iteration by iteration. The individual minimization histories are in `A/hf.toml` and `C/hf.toml`.

## Choose the derivative method

For a complex orbital `ψ = x + iy`, **`--method ad` (A)** applies Enzyme reverse mode to the scalar discrete energy as a function of the real and imaginary parts of **all occupied orbitals**. For orbital *k*, the Hamiltonian action is `hψₖ = (∂E/∂xₖ + i ∂E/∂yₖ) / (2 w nₖ)`, where *w* is the grid-cell volume and *nₖ* is its occupation. See `whole_gradient!` and `whole_action!` in the [whole-orbital AD backend](src/backend/gpu/WholeOrbitalAD.jl).

**`--method manual` (C)** evaluates the same action using explicitly implemented derivatives. Both methods advance real time with classical fourth-order Runge–Kutta (RK4). **`--method compare`** runs A and C sequentially, saves their individual results in `A/` and `C/`, and writes `comparison.tsv` and `comparison.toml` at the result root. [Comparison code](src/backend/analysis/Comparison.jl)

| Comparison | Shared starting point | What to compare |
|---|---|---|
| ¹⁶O HF | Both minimizations start independently from the same orbital seed. | Final energy and residual for each path, plus the largest energy difference over matched iterations. |
| ¹⁶O + ¹⁶O | Both trajectories use the same converged A ground state, fragment placement and boost. | `max_absolute_difference` in `comparison.toml`. For timings, read `evolution_seconds_including_observations` from each path's `collision.toml`. Check `boundary.tsv` when interpreting late-time density slices. |
| ⁴⁸Ca dipole | Both paths share a ground state. Each path evolves an unperturbed control and a kicked copy, then subtracts the control signal. | `max_dipole_difference_fm` and the per-window peak energies and strength differences in `comparison.toml`. |

For calcium, `[calculation].hf_method = "match"` uses the selected method for ground-state preparation (A in compare mode). The other preparation options are `"ad"`, `"manual"` and `"structured"` (density-level AD, path B). The `method` setting selects the time-evolution path.

## Estimate memory before a long run

Use the same example, method and configuration as the planned calculation. On the GPU host, `auto` reads available device memory once. To evaluate a hypothetical capacity, supply a number in GiB. The numeric mode needs only Julia's standard library.

```sh
julia --startup-file=no --project=environments/linux scripts/estimate_memory.jl oxygen-collision --method compare --capacity-gib auto
julia --startup-file=no scripts/estimate_memory.jl oxygen-collision --method compare --capacity-gib 24
```

The estimate uses the largest sequential phase. `fits` includes an allowance for temporary storage. `tight` means persistent arrays fit but temporary allocations could exhaust memory. `insufficient` returns exit code 1. Every simulation also records its startup estimate in `gpu_memory.toml`. FFT plans, allocator overhead and any separate CUDA.jl allocator cap affect usable memory.

The Python launcher uses one Julia thread and one BLAS thread, and enforces wall-time and host-memory limits. For one method the wall limits are 30 minutes for HF, 8 hours for the collision and 6 hours for dipole response. Compare mode doubles the wall limit. [Launcher](scripts/run.py)

## Change physical inputs

Pass a complete calculation TOML with `--config`. This example writes a 10 fm/c input alongside the supplied files so its relative parameter paths still resolve, then runs the short collision comparison.

```sh
julia --startup-file=no -e '
    using TOML
    config = TOML.parsefile("configs/oxygen16.toml")
    config["duration_fm_c"] = 10.0
    TOML.print(config)
' > configs/oxygen-short.toml &&
python3 scripts/run.py oxygen-collision --method compare --config configs/oxygen-short.toml
```

- Grid spacing, time step, kick, oscillator width, solver tolerances and collision cases live in the calculation TOML. Lengths are in fm, time in fm/c and energies in MeV. A command-line `--method` overrides `[calculation].method`.
- Set `[calculation].parameters` and `[calculation].coulomb` to select the force and charge files. Paths resolve relative to the calculation TOML. The top-level `profile` selects `reference_minimal` or `force_central`. [SLy4 parameters](configs/sly4.toml) · [Coulomb parameters](configs/coulomb.toml) · [EDF profile assembly](src/frontend/edf/Profile.jl)
- The examples generate their initial HF orbitals. To supply your own, set `[calculation].initial_orbitals` to a little-endian, column-major `ComplexF64` file of shape `(grid points, 2, occupied orbitals)`. The x grid index varies fastest and neutron orbitals precede proton orbitals. The Julia API also accepts an array via `initial_orbitals`. Each run saves its effective configuration, parameters and the SHA-256 of the starting orbitals. Keep the original seed and custom EDF source when reproducing such runs.

## Extend the EDF from Julia

To try an extra local energy density, supply a GPU-compatible function of neutron density, proton density and parameters. For example, add `k(ρₙ − ρₚ)²` to the energy density. Whole-orbital AD differentiates this contribution along with the built-in terms. For a manual or comparison run, also supply its two analytical density derivatives.

Start Julia from the repository root with `julia --startup-file=no --project=environments/linux` after the setup above.

```julia
include("src/ADTDHF.jl")
using .ADTDHF

energy(n, p, k) = k * (n - p)^2
partials(n, p, k) = (2k * (n - p), -2k * (n - p))
term = LocalDensityTerm(energy, 10.0; partials=partials)
input = load_calculation("oxygen-hf"; method=:compare)
result_dir = run_simulation(input; local_term=term)
```

For an AD-only run, use `LocalDensityTerm(energy, 10.0)` and `method=:ad`. The CLI accepts a trusted Julia file through `--local-edf FILE`. The supplied example reads `C_extra` (MeV fm³) from the force parameters. Add this key to your own parameter file and select that file in the calculation TOML. Pass the same `--config` and `--local-edf` to the memory estimator when planning the run. [CLI extension example](examples/local_density.jl)

For a new interaction, the [EDF extension skill](.agents/skills/adtdhf-extend-edf/SKILL.md) explains when this interface applies, how to compare derivatives, and where to implement terms that need other densities or spatial operators.

## Source map

| To change | Start here |
|---|---|
| **Frontend** — input keys, EDF definitions and the Julia API | [Input reader](src/frontend/Inputs.jl) · [EDF definitions](src/frontend/edf/) · [Simulation entry point](src/frontend/Run.jl) |
| **Backend** — whole-orbital AD, explicit derivatives and GPU kernel optimization | [Whole-orbital AD](src/backend/gpu/WholeOrbitalAD.jl) · [Optimized EDF](src/backend/gpu/OptimizedEDF.jl) · [GPU kernels](src/backend/gpu/) |
| HF minimization, time evolution or observables | [HF solver](src/backend/static/StaticHF.jl) · [Time integration](src/backend/dynamics/) · [Workflow implementations](src/backend/simulations/) · [Analysis](src/backend/analysis/) |
| CPU reference kernels and regression tests | [CPU backend](src/backend/cpu/) · [CPU source generator](scripts/generate_cpu_backend.py) · [Test entry point](test/runtests.jl) |

A term involving new densities, gradients or nonlocal operators also needs the corresponding density construction and operators in the backend. The three supplied simulation workflows run on the GPU.

## License

[MIT License](LICENSE).
