@testset "Manual density-dependent fields in the vacuum tail" begin
    input = load_calculation("oxygen-hf")
    tail = 2.0^(-600)
    @test tail > 0 && iszero(tail^2)
    densities = (0.75, 0.25, 0.25, -0.125, 0.375, 0.125, 0.125, -0.125)
    for include_spin in (false, true)
        # Isolate t3 so every field scales as density^(1 + alpha).
        p = ADTDHF.manual_local_constants(input.parameters, :combined; include_spin)
        t3 = merge(p, (c0r=0.0, c1r=0.0, c0s=0.0, c1s=0.0))
        for point in (ADTDHF.GPUSpinorLocal.local_isospin_point,
                      ADTDHF.CPUSpinorLocal.local_isospin_point)
            _, reference = point(densities..., t3)
            energy, fields = point((tail .* densities)..., t3)
            @test isfinite(energy) && all(isfinite, fields)
            for (field, ordinary) in zip(fields, reference)
                @test isapprox(field, ordinary * (tail * tail^t3.a); rtol=1e-13, atol=0.0)
            end
            energy0, fields0 = point(ntuple(_ -> 0.0, 8)..., t3)
            @test iszero(energy0) && all(iszero, fields0)
        end
    end
end
