# Default launch policy for the public simulation and lower-level entry points.
with_launch_defaults(cfg) = haskey(cfg,"cuda_threads") ? cfg : merge(cfg,Dict("cuda_threads"=>128))

# Production whole-orbital energy graph (also used for the 48Ca trajectory).
function whole_orbital_problem(state,cfg,profile,kernel)
    g=GPUWholeOrbitalAD
    config=merge(with_launch_defaults(cfg),Dict("compact_orbital_densities"=>true,"fused_orbital_stencils"=>true))
    p=g.whole_ad_problem(state,config,profile,kernel;backend=:fft)
    owned=g.owned_density_problem(p,config,4;inline_calls=true)
    prepared = g.deferred_owned_reset_problem(g.split_owned_density_problem(owned))
    return prepared.metadata.order === Val(8) && iseven(prepared.metadata.shape[3]) ? g.paired_spatial_problem(prepared) : prepared
end

function whole_hf_operators(state,cfg,profile,kernel)
    a=whole_orbital_problem(state,cfg,profile,kernel)
    function load_state!(x)
        z=reshape(x,size(a.x))
        a.x .= real.(z)
        a.y .= imag.(z)
    end
    function energy(x)
        load_state!(x)
        GPUWholeOrbitalAD.whole_energy(a)
    end
    function action!(out,x)
        load_state!(x)
        GPUWholeOrbitalAD.whole_action!(reshape(out,size(a.x)),a)
    end
    return energy,action!
end

# Compute the initial manual control once and return only its host result.
# The manual and whole-AD collision workspaces must not coexist on the GPU.
function oxygen_manual_reference(state,cfg,profile,kernel)
    edf=gpu_full_workspace(state,cfg,kernel;local_component=get(profile,:local_term,nothing)!==nothing)
    gpu_full_gradient!(edf,profile;path=:C,threads=cfg["cuda_threads"])
    all(isone,cfg["occupations"]) || error("Oxygen collision requires unit occupations")
    Array(complex.(edf.gx,edf.gy)./(2*prod(cfg["spacings_fm"])))
end

function oxygen_whole_evolution(state,cfg,profile,kernel)
    if !has_manual_fields(get(profile,:local_term,nothing))
        a = whole_orbital_problem(state,cfg,profile,kernel)
        gate = Dict("paths"=>["A"], "manual_reference"=>"no manual fields supplied for this EDF")
        return whole_collision_evolution(a,cfg,gate)
    end
    reference=oxygen_manual_reference(state,cfg,profile,kernel)
    CUDA.synchronize();GC.gc(true);CUDA.reclaim()
    a=whole_orbital_problem(state,cfg,profile,kernel)
    CUDA.synchronize();GC.gc(true);CUDA.reclaim()
    out=similar(a.x,ComplexF64)
    GPUWholeOrbitalAD.whole_action!(out,a)
    candidate=reshape(Array(out),size(reference))
    err=mapreduce((u,v)->abs(u-v),max,candidate,reference)
    scale=maximum(abs,reference)
    isfinite(scale) && isfinite(err) && err<=cfg["action_absolute_tolerance"]+cfg["action_relative_tolerance"]*scale ||
        error("Initial whole-orbital A/manual C action disagreement: $err")
    CUDA.unsafe_free!(out)
    gate=Dict("paths"=>["C","A"],"maximum_action_difference_mev_fm_minus3half"=>err,
        "maximum_reference_action_mev_fm_minus3half"=>scale)
    return whole_collision_evolution(a,cfg,gate)
end

function whole_collision_evolution(a,cfg,gate)
    hbar=cfg["hbar_c_mev_fm"]
    p=(;x=a.x,y=a.y,weight=a.metadata.weight,hbar,work=rk4_workspace(a.x,a.y))
    function observe()
        energy=GPUWholeOrbitalAD.whole_energy(a)
        points=a.metadata.points
        return energy,Array(a.work.rho),reshape(Array(a.work.current),points,3,2),reshape(Array(a.work.spin),points,3,2)
    end
    rhs! = (dx,dy,x,y)->GPUWholeOrbitalAD.whole_rhs!(dx,dy,x,y,a,hbar)
    bytes=GPUWholeOrbitalAD.owned_bytes(a)
    rk_bytes=sum(sizeof(eltype(v))*length(v) for v in values(p.work))
    return (;p,gate,rhs!,observe,edf_bytes=bytes,persistent_bytes=bytes+rk_bytes)
end
