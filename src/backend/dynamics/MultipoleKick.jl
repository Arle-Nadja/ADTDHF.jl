module MultipoleKick

using LinearAlgebra
export multipole_fields, multipole_kick, multipole_moments, response_diagnostics

"""Cell-centred Cartesian isoscalar fields in fm^2, with a fixed origin.

Q0 = r^2 and Q20 = 2z^2-x^2-y^2. No spherical-harmonic factors, cutoff,
moving centre, or species weights are implicit in these definitions.
"""
function multipole_fields(shape,h)
    length(shape)==length(h)==3 && all(n->n isa Integer && n>=2,shape) || error("Three-dimensional grid required")
    all(d->isfinite(d) && d>0,h) || error("Positive spacings required")
    xyz=[vec([((i[a]-1)-(shape[a]-1)/2)*h[a] for i in CartesianIndices(Tuple(shape))]) for a in 1:3]
    x,y,z=xyz
    return Dict("monopole"=>x.^2 .+ y.^2 .+ z.^2,"quadrupole"=>2 .*z.^2 .- x.^2 .- y.^2)
end

"""Apply psi' = exp(+i eta q) psi, eta in fm^-2, to every occupied spinor."""
function multipole_kick(state,q,eta)
    ndims(state)==3 && size(state,2)==2 && size(state,1)==length(q) || error("Spinor/field shape mismatch")
    isfinite(eta) && all(isfinite,q) && all(isfinite,state) || error("Nonfinite kick input")
    return state .* reshape(cis.(eta.*q),:,1,1)
end

function multipole_moments(rho,fields,w)
    size(rho,2)==2 && isfinite(w) && w>0 && all(isfinite,rho) || error("Invalid density metric")
    total=vec(sum(rho;dims=2))
    return Dict(name=>w*dot(q,total) for (name,q) in fields)
end

"""Compare whole sampled traces, avoiding divisions at response zero crossings.

The unexcited trace has the same time grid and middle step as the two strengths.
Returned errors are dimensionless; the signal is a moment per particle in fm^2.
"""
function response_diagnostics(control,weak,strong,middle,fine,eta,particles,c)
    all(a->length(a)==length(control) && all(isfinite,a),(control,weak,strong,middle,fine)) || error("Invalid response traces")
    isfinite(eta) && eta>0 && particles>0 || error("Invalid response normalization")
    a=(weak.-control)./particles
    b=(strong.-control)./(2*particles)
    signal=maximum(abs,a)
    floor=c["minimum_response_signal_per_particle_fm2"]
    scale=max(signal,floor)
    linearity=maximum(abs,a.-b)/scale
    time_error=maximum(abs,middle.-fine)/(particles*scale)
    resolved=signal>=floor
    return Dict("peak_signal_per_particle_fm2"=>signal,"signal_resolved"=>resolved,
        "strength_linearity_relative_error"=>linearity,"time_step_response_relative_error"=>time_error,
        "normalized_response_fm4"=>a./eta,
        "targets_met"=>resolved && linearity<=c["maximum_strength_linearity_relative_error"] &&
            time_error<=c["maximum_time_response_relative_error"])
end

end
