@testset "GPU capacity preflight without GPU allocation" begin
    phases = ADTDHF.gpu_memory_phases(load_calculation("oxygen-collision"; method=:compare))
    @test [s.path for s in phases] == [:A,:C,:A,:C]
    @test [s.label for s in phases] == ["HF","initial manual reference","collision RK4","collision RK4"]
    # Printed persistent sizes from the 96³, 32-orbital run on the RTX 5000 Ada.
    @test round(phases[3].persistent / 1024^3; digits=3) == 16.394
    @test round(phases[4].persistent / 1024^3; digits=3) == 20.369
    minimum_arrays = maximum(s -> s.persistent, phases)
    with_reserve = maximum(s -> s.recommended, phases)
    @test ADTDHF.gpu_memory_fit(phases,minimum_arrays-1) === :insufficient
    @test ADTDHF.gpu_memory_fit(phases,minimum_arrays) === :tight
    @test ADTDHF.gpu_memory_fit(phases,with_reserve-1) === :tight
    @test ADTDHF.gpu_memory_fit(phases,with_reserve) === :fits

    hf = load_calculation("oxygen-hf"; method=:compare)
    @test [s.path for s in ADTDHF.gpu_memory_phases(hf)] == [:A,:C]
    hf.options["hf_grid_shape"] = [32,32,32]
    @test first(ADTDHF.gpu_memory_phases(hf)).persistent < first(phases).persistent
    calcium = load_calculation("calcium-dipole"; method=:compare)
    @test [s.path for s in ADTDHF.gpu_memory_phases(calcium)] == [:A,:A,:C]
    oxygen = load_calculation("oxygen-collision"; method=:ad)
    @test [s.path for s in ADTDHF.gpu_memory_phases(oxygen; manual_reference=false)] == [:A,:A]
end
