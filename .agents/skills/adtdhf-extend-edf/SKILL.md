---
name: adtdhf-extend-edf
description: Extend the energy density functional (EDF) in ADTDHF.jl. Use when adding an interaction or preparing a whole-orbital AD and manual comparison for a new EDF term.
---

# Extend an EDF in ADTDHF.jl

Start from the energy **density** to be added. Identify its arguments, units, coupling constants, and the requested derivative method. The [README](../../../README.md) and [日本語版](../../../README.ja.md) give commands for the three supplied calculations.

## An extra function of neutron and proton number densities

1. Use the public [`LocalDensityTerm` interface](../../../src/frontend/edf/LocalDensityTerm.jl). Implement `energy(ρn, ρp, parameters)` as a GPU-compatible scalar Julia function returning MeV fm⁻³. The backend supplies the grid-cell weight. Put editable couplings in the force TOML. The term passed to the GPU must be `isbits`. The [worked example](../../../examples/local_density.jl) reads a numeric coupling from the host dictionary before constructing the term.
2. For whole-orbital AD (A), supply the energy function. [`local_point_energy`](../../../src/frontend/edf/SkyrmeLocal.jl) includes it in the [discrete orbital energy](../../../src/backend/gpu/WholeOrbitalAD.jl) that Enzyme differentiates. A needs no hand-coded field for the new term. For a manual run (C), a comparison, or a calcium run with `hf_method = "manual"`, also supply `partials(ρn, ρp, parameters)`. Return the analytical derivatives of the same energy density in **neutron, proton** order, in MeV. Keep this implementation independent of Enzyme so the comparison can detect a derivative error.
3. For the Julia API, pass the term as `run_simulation(input; local_term=term)`. For the CLI, the **last expression** in the extension file must evaluate to a factory accepting the force-parameter dictionary and returning the term. Use a copy of the force TOML and point `[calculation].parameters` in the calculation TOML to that copy. Paths in the TOML are relative to that file. `--local-edf` takes the path to the trusted Julia extension source.
4. To check the new term on a chosen GPU, start with `oxygen-hf`. With analytical partials, use `python3 scripts/run.py oxygen-hf --method compare --config INPUT.toml --local-edf TERM.jl` and substitute the two file paths. Check both HF residuals in `comparison.toml` and the matched-iteration energy differences in `comparison.tsv`. A zero coupling should recover the original energy. Use a nonzero coupling and a state that actually exercises the new term for the derivative comparison. For example, an isovector term proportional to $(ρn−ρp)^2$ can give a weak signal in a nearly symmetric nucleus. Without analytical partials, a centered finite difference of the discrete energy along an orbital perturbation can independently check the AD directional derivative.

## Spin, spatial derivatives, and nonlocal terms

The two-density callback receives only scalar neutron and proton number densities at one point. For a proposed tensor, higher-derivative or nonlocal term, first map its individual densities and operators to the [existing EDF definitions](../../../src/frontend/edf/) and their [assembly into a profile](../../../src/frontend/edf/Profile.jl). Reuse those already represented. Keep a new physical definition and its parameters in the frontend. Implement any missing grid operations and buffers in the backend.

For A, trace the added energy through [`WholeOrbitalAD.jl`](../../../src/backend/gpu/WholeOrbitalAD.jl) down to the orbitals so Enzyme differentiates the full dependence. For a requested C comparison, trace the matching explicit action from [`OptimizedEDF.jl`](../../../src/backend/gpu/OptimizedEDF.jl). If a changed GPU source also generates a CPU reference, use the [source generator](../../../scripts/generate_cpu_backend.py) and its `--check` mode. If the extension adds persistent arrays, update the [GPU memory estimate](../../../src/backend/GPUMemoryEstimate.jl).
