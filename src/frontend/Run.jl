"""
    run_simulation(calculation; initial_orbitals=nothing, local_term=nothing, output_root=...)

Run the selected calculation and return the new result directory. Supply an optional
complex HF seed with shape (grid points, 2 spin components, occupied orbitals),
or set `initial_orbitals` in the input TOML. Orbitals are ordered neutrons first.
A `LocalDensityTerm` extends the selected EDF with a Julia function of neutron and
proton densities. Supply its partial derivatives to enable a manual comparison.
"""
function run_simulation(calculation::Calculation; initial_orbitals=nothing, local_term=nothing,
                        output_root=get(ENV, "ADTDHF_OUTPUT", joinpath(PACKAGE_ROOT, "runs")))
    validate_inputs(calculation, local_term)
    profile = full_profile(calculation.parameters, calculation.coulomb,
                           Symbol(calculation.options["profile"]); local_term)
    memory = preflight_gpu_memory(calculation, local_term)
    seed = prepare_hf_seed(calculation, initial_orbitals)
    mkpath(output_root)
    directory = mktempdir(abspath(output_root); prefix=calculation.example * "-", cleanup=false)
    println("Output directory: ", directory)
    write_toml(joinpath(directory,"gpu_memory.toml"),memory)
    record_inputs(directory, calculation, seed, local_term)
    run_gpu_calculation(directory, calculation, profile, seed)
    return directory
end
