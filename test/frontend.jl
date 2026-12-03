using TOML

@testset "Calculation inputs and method selection" begin
    for example in ("oxygen-hf","oxygen-collision","calcium-dipole")
        @test load_calculation(example).method === :ad
        @test load_calculation(example; method="C").method === :manual
        compare = load_calculation(example; method=:compare)
        @test ADTDHF.evolution_paths(compare.method) == (:A,:C)
        @test ADTDHF.preparation_path(compare) === :A
        @test ADTDHF.preparation_path(load_calculation(example;method=:manual)) === :C
    end
    @test_throws ArgumentError load_calculation("oxygen-hf"; method="B")
    mktempdir() do dir
        base = load_calculation("oxygen-collision")
        force = merge(base.parameters, Dict("name"=>"custom", "t0"=>-2000.0))
        ADTDHF.write_toml(joinpath(dir,"force.toml"),force)
        setup = Dict("parameters"=>"force.toml", "method"=>"manual", "collision_case"=>"central",
                     "initial_orbitals"=>"seed.c128")
        filename = joinpath(dir,"input.toml")
        ADTDHF.write_toml(filename,merge(base.options,Dict("calculation"=>setup)))
        input = load_calculation("oxygen-collision";config=filename)
        @test input.parameters == force
        @test input.method === :manual
        @test input.collision_case == "central"
        @test input.orbital_file == joinpath(dir,"seed.c128")
        @test load_calculation("oxygen-collision";config=filename,method="A").method === :ad
    end
end

_test_energy(n,p,k) = k*(n-p)^2
_test_fields(n,p,k) = (2*k*(n-p),-2*k*(n-p))
@testset "Optional density term reaches scalar energy and independent manual fields" begin
    input = load_calculation("oxygen-hf";method="compare")
    term = LocalDensityTerm(_test_energy,3.0;partials=_test_fields)
    base = full_profile(input.parameters,input.coulomb,:reference_minimal)
    extra = full_profile(input.parameters,input.coulomb,:reference_minimal;local_term=term)
    args = (0.12,0.04,0.,0.,0.,0.,0.,0.)
    energy = ADTDHF.SkyrmeLocal.local_point_energy
    manual = ADTDHF.GPUSpinorLocal.local_isospin_point
    e0, f0 = manual(args...,base.lm)
    e1, f1 = manual(args...,extra.lm)
    @test energy(args...,extra.lc)-energy(args...,base.lc) ≈ term.energy(args[1],args[2],3.0)
    @test e1-e0 ≈ term.energy(args[1],args[2],3.0)
    @test collect(f1[1:2]) .- collect(f0[1:2]) ≈ collect(term.partials(args[1],args[2],3.0))
    @test f0[3:end] == f1[3:end]
    ad_only = LocalDensityTerm(_test_energy,3.0)
    @test_throws ErrorException ADTDHF.validate_inputs(input,ad_only)
    @test isnothing(ADTDHF.validate_inputs(load_calculation("oxygen-hf"),ad_only))
end
