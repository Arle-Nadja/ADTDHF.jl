module StaticHF

using LinearAlgebra
export lowdin!, project_out!, hf_metrics, species_density, minimize!, oxygen16_state,
    fd_kinetic_symbol, density_observables, validate_options

# All columns have occupation one. Species occupy disjoint, contiguous blocks.
# Only the small occupied-space matrices are transferred to the host on a GPU.
function check_groups(x,groups,w)
    isfinite(w) && w>0 || error("Positive cell volume required")
    vcat(collect.(groups)...) == collect(axes(x,2)) || error("Species blocks must partition the columns")
    all(g -> !isempty(g),groups) || error("Empty species block")
end

function device_small(x,a)
    b = similar(x,eltype(x),size(a))
    copyto!(b,a)
    return b
end

function lowdin!(x,groups,w;polish=false)
    check_groups(x,groups,w)
    for cols in groups
        z = copy(view(x,:,cols))
        gram = w.*Array(z'*z)
        all(isfinite,gram) || error("Nonfinite Gram matrix")
        f = eigen(Hermitian((gram+gram')/2))
        minimum(f.values)>1e-12*maximum(f.values) || error("Linearly dependent occupied orbitals")
        transform = f.vectors*Diagonal(inv.(sqrt.(f.values)))*f.vectors'
        view(x,:,cols) .= z*device_small(x,transform)
        # Nearly degenerate occupied Gram matrices can leave O(1e-13) metric
        # errors after the eigensolver. With negative occupied energies this
        # biases the total energy enough to defeat a near-stationary line
        # search. One inverse-square-root Newton correction removes the
        # first-order metric error without changing the occupied subspace.
        if polish
            normalized = copy(view(x,:,cols))
            metric = w.*Array(normalized'*normalized)
            all(isfinite,metric) || error("Nonfinite normalized Gram matrix")
            correction = Matrix{eltype(metric)}(I,length(cols),length(cols))
            correction .-= ((metric+metric')/2-I)./2
            view(x,:,cols) .= normalized*device_small(x,correction)
        end
    end
    return x
end

function project_out!(out,x,v,groups,w)
    for cols in groups
        z,b = copy(view(x,:,cols)),copy(view(v,:,cols))
        # v can alias out; the occupied-space projection is species-specific.
        view(out,:,cols) .= b .- z*(w.*(z'*b))
    end
    return out
end

function hf_metrics(x,h,r,groups,w)
    gram_error,hermiticity = 0.0,0.0
    spectra = Vector{Float64}[]
    for cols in groups
        z,b = copy(view(x,:,cols)),copy(view(h,:,cols))
        gram = w.*Array(z'*z)
        gram_error = max(gram_error,maximum(abs,gram-I))
        occupied = w.*Array(z'*b)
        hermiticity = max(hermiticity,maximum(abs,occupied-occupied'))
        push!(spectra,eigvals(Hermitian((occupied+occupied')/2)))
    end
    project_out!(r,x,h,groups,w)
    norms = sqrt.(max.(0.0,w.*vec(Array(sum(abs2,r;dims=1)))))
    return (;gram_error,hermiticity,residual_max=maximum(norms),residual_rms=sqrt(sum(abs2,norms)/length(norms)),spectra)
end

function species_density(x,groups)
    iseven(size(x,1)) || error("Spinor rows must be even")
    points = size(x,1)÷2
    rho = similar(x,Float64,points,length(groups))
    for (q,cols) in enumerate(groups)
        z = reshape(copy(view(x,:,cols)),points,2,length(cols))
        view(rho,:,q) .= vec(sum(abs2,z;dims=(2,3)))
    end
    return rho
end

function validate_options(o)
    get(o,"orthogonality_polish",false) isa Bool || error("Invalid orthogonality_polish option")
    for key in ("residual_tolerance_mev","gram_tolerance","density_relative_tolerance","energy_change_per_particle_mev",
            "initial_step","maximum_step","minimum_step")
        v=o[key];v isa Real && isfinite(v) && v>0 || error("Invalid solver option $key")
    end
    0<o["armijo"]<1 || error("Invalid Armijo constant")
    o["minimum_step"]<=o["initial_step"]<=o["maximum_step"] || error("Invalid step bounds")
    for key in ("maximum_iterations","maximum_backtracks","stable_iterations")
        o[key] isa Integer && o[key]>=1 || error("Invalid iteration limit $key")
    end
    return nothing
end

"""Preconditioned projected descent with a species-wise Löwdin retraction.

energy(x) is a separate primal; action!(h,x) returns h psi, not the Euclidean
gradient. precondition!(d,r) returns a positive preconditioner applied to r.
The slope includes 2*cell_volume. No energy-only stopping rule is permitted.
"""
function minimize!(x,energy,action!,precondition!,groups,w,o;observe=(args...)->nothing)
    validate_options(o);polish=get(o,"orthogonality_polish",false)
    lowdin!(x,groups,w;polish)
    h,r,d,trial = similar(x),similar(x),similar(x),similar(x)
    e = energy(x)
    isfinite(e) || error("Initial energy is not finite")
    old_e,old_rho = e,species_density(x,groups)
    stable,step,backtracks = 0,Float64(o["initial_step"]),0
    history = Dict{String,Any}[]
    status = "maximum_iterations"
    for iteration in 0:o["maximum_iterations"]
        action!(h,x)
        all(isfinite,h) || error("Nonfinite HF action")
        m = hf_metrics(x,h,r,groups,w)
        rho = species_density(x,groups)
        delta_rho = norm(rho-old_rho)/max(norm(rho),eps(Float64))
        delta_e = abs(e-old_e)/size(x,2)
        small = m.residual_max<=o["residual_tolerance_mev"] && m.gram_error<=o["gram_tolerance"] &&
            delta_rho<=o["density_relative_tolerance"] && delta_e<=o["energy_change_per_particle_mev"]
        stable = small ? stable+1 : 0
        row = Dict{String,Any}("iteration"=>iteration,"energy_mev"=>e,"energy_change_per_particle_mev"=>delta_e,
            "density_relative_change"=>delta_rho,"residual_max_mev"=>m.residual_max,"residual_rms_mev"=>m.residual_rms,
            "gram_error"=>m.gram_error,"occupied_hermiticity_error_mev"=>m.hermiticity,"stable_count"=>stable,
            "step"=>(iteration==0 ? 0.0 : step),"backtracks"=>backtracks)
        push!(history,row)
        observe(row,x,h)
        if stable>=o["stable_iterations"]
            status="converged";break
        end
        iteration==o["maximum_iterations"] && break
        old_e=e;copyto!(old_rho,rho)
        if m.residual_max<=o["residual_tolerance_mev"] && m.gram_error<=o["gram_tolerance"]
            # Confirm stability at a stationary iterate, including an exact start.
            step=0.0;backtracks=0;continue
        end
        precondition!(d,r)
        project_out!(d,x,d,groups,w)
        d .*= -1
        slope = 2*w*real(dot(h,d))
        isfinite(slope) && slope<0 || error("Preconditioner did not produce a descent direction")
        alpha = min(o["maximum_step"],max(o["initial_step"],step*1.4))
        accepted=false
        trials=Dict{String,Any}[]
        for attempt in 0:o["maximum_backtracks"]
            alpha<o["minimum_step"] && break
            trial .= x .+ alpha.*d
            lowdin!(trial,groups,w;polish)
            candidate = energy(trial)
            slack = 16*eps(Float64)*max(abs(e),1)
            push!(trials,Dict("attempt"=>attempt,"alpha"=>alpha,"candidate_energy_mev"=>candidate,
                "armijo_bound_mev"=>e+o["armijo"]*alpha*slope+slack))
            if isfinite(candidate) && candidate<=e+o["armijo"]*alpha*slope+slack
                copyto!(x,trial);e=candidate;step=alpha;backtracks=attempt;accepted=true;break
            end
            alpha/=2
        end
        if !accepted
            row["line_search_failure"]=Dict("energy_mev"=>e,"slope"=>slope,
                "energy_slack_mev"=>16*eps(Float64)*max(abs(e),1),"trials"=>trials)
            status="line_search_failed";break
        end
    end
    return (;status,history,x,h)
end

function oxygen16_state(shape,h,width)
    all(n->n>=6,shape) && all(>(0),h) && isfinite(width) && width>0 || error("Invalid oscillator grid")
    coordinates = [vec([((index[a]-1)-(shape[a]-1)/2)*h[a] for index in CartesianIndices(shape)]) for a in 1:3]
    gaussian = exp.(-sum(c.^2 for c in coordinates)./(2*width^2))
    spatial = (gaussian,(c.*gaussian./width for c in coordinates)...)
    state = zeros(ComplexF64,prod(shape),2,16)
    for q in 0:1,m in 1:4,s in 1:2
        state[:,s,8*q+2*(m-1)+s] .= spatial[m]
    end
    lowdin!(reshape(state,2*prod(shape),16),(1:8,9:16),prod(h))
    return state
end

function fd_kinetic_symbol(shape,h,kappa,shift;order=4)
    shift>0 && all(>(0),kappa) || error("Positive kinetic preconditioner required")
    order isa Integer && order in (4,6,8) || error("Finite-difference order must be 4, 6 or 8")
    k = zeros(Float64,shape)
    for index in CartesianIndices(k)
        if order == 4
            k[index] = sum((30-32*cospi(2*(index[a]-1)/shape[a])+2*cospi(4*(index[a]-1)/shape[a]))/(12*h[a]^2) for a in 1:3)
        else
            weights = order == 6 ? (3/2,-3/20,1/90) : (8/5,-1/5,8/315,-1/560)
            k[index] = sum(4*weights[l]*sinpi(l*(index[a]-1)/shape[a])^2/h[a]^2 for a in 1:3 for l in eachindex(weights))
        end
    end
    return cat((1 ./ (shift .+ t.*k) for t in kappa)...;dims=4)
end

function density_observables(rho,shape,h;edge_cells=2)
    all(isfinite,rho) && minimum(rho)>=0 || error("Invalid particle density")
    size(rho)==(prod(shape),2) || error("Density shape mismatch")
    w=prod(h)
    coordinates = [vec([((i[a]-1)-(shape[a]-1)/2)*h[a] for i in CartesianIndices(shape)]) for a in 1:3]
    counts = w.*vec(sum(rho;dims=1))
    minimum(counts)>0 || error("Missing species density")
    total = vec(sum(rho;dims=2));number=sum(counts)
    center = [w*dot(c,total)/number for c in coordinates]
    radius2 = sum((c.-r).^2 for (c,r) in zip(coordinates,center))
    radii = [sqrt(w*dot(radius2,rho[:,q])/counts[q]) for q in 1:2]
    edge = vec([any(a -> i[a]<=edge_cells || i[a]>shape[a]-edge_cells,1:3) for i in CartesianIndices(shape)])
    return Dict("particle_numbers"=>counts,"matter_center_fm"=>center,"point_rms_radii_fm"=>radii,
        "matter_rms_radius_fm"=>sqrt(w*dot(radius2,total)/number),"edge_cells"=>edge_cells,
        "edge_particle_fractions"=>[w*sum(rho[edge,q])/counts[q] for q in 1:2],
        "maximum_density_fm3"=>maximum(total),"radius_definition"=>"point densities about common matter center; no charge-size correction")
end

end
