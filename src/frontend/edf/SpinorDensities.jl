module SpinorDensities

export spinor_point_densities, species_spin_densities!, spin_field_energy,
       validate_spinor_config, spinor_geometry

# State arrays: (flattened x-fastest grid, spin up/down, orbital).
# Species: 1 neutron, 2 proton. Occupations count individual spinors, not pairs.
@inline function spinor_point_densities(xu, yu, xd, yd)
    up, down = xu*xu + yu*yu, xd*xd + yd*yd
    return (up + down, 2*(xu*xd + yu*yd), 2*(xu*yd - yu*xd), up - down)
end

function species_spin_densities!(rho, spin, x, y, occupations, species)
    fill!(rho, zero(eltype(rho)))
    fill!(spin, zero(eltype(spin)))
    for k in axes(x, 3), a in axes(x, 1)
        @inbounds begin
            r, sx, sy, sz = spinor_point_densities(x[a,1,k], y[a,1,k], x[a,2,k], y[a,2,k])
            q, n = species[k], occupations[k]
            rho[a,q] += n*r
            spin[a,1,q] += n*sx
            spin[a,2,q] += n*sy
            spin[a,3,q] += n*sz
        end
    end
    return nothing
end

# A diagnostic external scalar + Pauli field, not a self-consistent EDF term.
# fields[a,1:4,q] = (V, Bx, By, Bz), in MeV; weights in fm^3.
function spin_field_energy(x, y, weights, occupations, species, fields)
    value = zero(eltype(x))
    for k in axes(x, 3), a in axes(x, 1)
        @inbounds begin
            r, sx, sy, sz = spinor_point_densities(x[a,1,k], y[a,1,k], x[a,2,k], y[a,2,k])
            q = species[k]
            value += weights[a]*occupations[k]*(fields[a,1,q]*r + fields[a,2,q]*sx + fields[a,3,q]*sy + fields[a,4,q]*sz)
        end
    end
    return value
end

function spinor_geometry(config)
    return Tuple(Int.(config["grid_shape"])), Tuple(Float64.(config["spacings_fm"]))
end

function validate_spinor_config(config)
    shape, spacings = spinor_geometry(config)
    length(shape) == 3 && all(n -> iseven(n) && n >= 6, shape) || error("Three even grid dimensions >= 6 required")
    prod(shape) <= 1024 || error("The dense CPU reference is limited to 1024 grid points")
    length(spacings) == 3 && all(d -> isfinite(d) && d > 0, spacings) || error("Three positive spacings required")
    count, occupations, species = config["orbitals"], config["occupations"], config["species"]
    count isa Integer && count >= 2 && length(occupations) == count == length(species) || error("Orbital metadata mismatch")
    all(n -> isfinite(n) && 0 < n <= 1, occupations) || error("Positive single-spinor occupations <= 1 required")
    all(q -> q isa Integer && q in (1,2), species) && Set(species) == Set((1,2)) || error("Both neutron=1 and proton=2 species required")
    coefficients = config["probe_kinetic_coefficients_mev_fm2"]
    length(coefficients) == 2 && all(v -> isfinite(v) && v > 0, coefficients) || error("Two positive kinetic coefficients required")
    for name in ("absolute_tolerance", "relative_tolerance", "directional_tolerance")
        isfinite(config[name]) && config[name] > 0 || error("Positive finite $name required")
    end
    epsilons = config["directional_epsilons"]
    length(epsilons) >= 2 && all(e -> isfinite(e) && e > 0, epsilons) || error("At least two positive directional steps required")
    all(diff(epsilons) .< 0) || error("Directional steps must decrease")
    return nothing
end

end
