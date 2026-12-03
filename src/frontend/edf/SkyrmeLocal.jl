module SkyrmeLocal

using ..LocalDensityTerms: ExtendedLocal
using ..SpinorDensities: spinor_point_densities
using ..SpinorKinetic: spinor_kinetic_energy
export LocalCouplings, local_couplings, select_local_terms, local_point_energy,
       skyrme_local_energy, skyrme_local_kinetic_energy

struct LocalCouplings
    rho0_total::Float64
    rho0_species::Float64
    spin0_total::Float64
    spin0_species::Float64
    rho3_total::Float64
    rho3_species::Float64
    spin3_total::Float64
    spin3_species::Float64
    alpha::Float64
end

function local_couplings(parameters)
    t0,t3,x0,x3 = (Float64(parameters[k]) for k in ("t0","t3","x0","x3"))
    alpha = parameters["alpha_numerator"]/parameters["alpha_denominator"]
    isfinite(alpha) && alpha > 0 || error("Positive finite density exponent required")
    all(isfinite,(t0,t3,x0,x3)) || error("Finite local parameters required")
    return LocalCouplings(t0*(2+x0)/4,-t0*(2*x0+1)/4,t0*x0/4,-t0/4,
        t3*(2+x3)/24,-t3*(2*x3+1)/24,t3*x3/24,-t3/24,alpha)
end

function select_local_terms(c, term; include_spin=true)
    term in (:rho_t0,:spin_t0,:rho_t3,:spin_t3,:combined) || error("Unknown local term: $term")
    r0 = term in (:rho_t0,:combined)
    s0 = include_spin && term in (:spin_t0,:combined)
    r3 = term in (:rho_t3,:combined)
    s3 = include_spin && term in (:spin_t3,:combined)
    return LocalCouplings(r0*c.rho0_total,r0*c.rho0_species,s0*c.spin0_total,s0*c.spin0_species,
        r3*c.rho3_total,r3*c.rho3_species,s3*c.spin3_total,s3*c.spin3_species,c.alpha)
end

@inline function local_point_energy(rn,rp,snx,sny,snz,spx,spy,spz,c)
    rho = rn+rp
    rho_species_squared = rn*rn+rp*rp
    spin_total_squared = (snx+spx)^2+(sny+spy)^2+(snz+spz)^2
    spin_species_squared = snx^2+sny^2+snz^2+spx^2+spy^2+spz^2
    f0 = c.rho0_total*rho*rho+c.rho0_species*rho_species_squared +
         c.spin0_total*spin_total_squared+c.spin0_species*spin_species_squared
    # Physical vacuum: all densities vanish and the first derivative has limit 0.
    # Avoid evaluating rho^(alpha-1) at zero in generated reverse code.
    rho == 0 && return f0
    f3 = c.rho3_total*rho*rho+c.rho3_species*rho_species_squared +
         c.spin3_total*spin_total_squared+c.spin3_species*spin_species_squared
    return f0 + rho^c.alpha*f3
end

@inline function local_point_energy(rn,rp,snx,sny,snz,spx,spy,spz,c::ExtendedLocal)
    return local_point_energy(rn,rp,snx,sny,snz,spx,spy,spz,c.base) + c.term.energy(rn,rp,c.term.parameters)
end

function skyrme_local_energy(x,y,weight,occupations,species,c)
    value = zero(eltype(x))
    for a in axes(x,1)
        rn,rp,snx,sny,snz,spx,spy,spz = ntuple(_ -> zero(eltype(x)),8)
        for k in axes(x,3)
            @inbounds begin
                r,sx,sy,sz = spinor_point_densities(x[a,1,k],y[a,1,k],x[a,2,k],y[a,2,k])
                n = occupations[k]
                if species[k] == 1
                    rn += n*r; snx += n*sx; sny += n*sy; snz += n*sz
                else
                    rp += n*r; spx += n*sx; spy += n*sy; spz += n*sz
                end
            end
        end
        value += weight*local_point_energy(rn,rp,snx,sny,snz,spx,spy,spz,c)
    end
    return value
end

function skyrme_local_kinetic_energy(x,y,weight,occupations,species,c,shape,spacings,kinetic)
    return skyrme_local_energy(x,y,weight,occupations,species,c) +
        spinor_kinetic_energy(x,y,shape,spacings,occupations,species,kinetic)
end

end
