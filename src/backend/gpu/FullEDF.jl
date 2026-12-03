module GPUFullEDF

using CUDA
using ..GPUSpinorLocal
using ..GPUSpinorGradient
using ..GPUCoulombFFT
using ..SkyrmeLocal: local_point_energy
using ..SkyrmeGradient: surface_point_energy, momentum_point_energy
using ..SkyrmeSpinGradient: spin_gradient_point_energy
using ..IsolatedCoulomb: slater_point_energy

export FULL_ENERGY_NAMES, gpu_full_workspace, gpu_full_gradient!, gpu_full_energy!,
    gpu_full_components, gpu_full_workspace_bytes

const FULL_ENERGY_NAMES = ("kinetic", "rho_t0", "spin_t0", "rho_t3", "spin_t3",
    "density_surface", "momentum_current", "spin_surface", "spin_kinetic_tensor",
    "spin_orbit", "coulomb_direct", "coulomb_exchange")

function gpu_full_workspace(state,config,kernel; local_component=false)
    method=get(config,"spatial_derivative","finite_difference")
    method in ("finite_difference","fourier") || error("Unknown spatial derivative: $method")
    return gpu_full_workspace(state,config,kernel,Val(Symbol(method)),local_component)
end

function gpu_full_workspace(state,config,kernel,::Val{:finite_difference},local_component=false)
    return full_workspace_from_nuclear(gpu_gradient_workspace(state,config),kernel,local_component)
end

function full_workspace_from_nuclear(nuclear,kernel,local_component=false)
    base = nuclear.base
    operator = gpu_coulomb_operator(base.shape,base.h,kernel)
    density = gpu_coulomb_density_workspace(base.shape)
    # Both sectors read the same orbitals and metadata. Count this storage once.
    coulomb = (;base,operator,density,gx=similar(base.x),gy=similar(base.y))
    names = local_component ? (FULL_ENERGY_NAMES..., "additional_local_density") : FULL_ENERGY_NAMES
    return (;nuclear,coulomb,names,gx=similar(base.x),gy=similar(base.y),
        components=CUDA.zeros(Float64,base.points,length(names)))
end

function gpu_full_gradient!(p,c;path=:B,threads=128,observer=nothing)
    path in (:B,:C) || error("Unknown full EDF path: $path")
    if observer===nothing
        # Preserve the existing interface for other workspace backends (Fourier).
        gpu_nuclear_action!(p.nuclear,c.gc,c.sc,c.lc,c.gm,c.sm,c.lm,c.kinetic;path,threads)
    else
        gpu_nuclear_action!(p.nuclear,c.gc,c.sc,c.lc,c.gm,c.sm,c.lm,c.kinetic;path,threads,observer)
    end
    observer===nothing || observer(:before,:coulomb_action)
    gpu_coulomb_gradient!(p.coulomb,c.cc;path,threads)
    observer===nothing || observer(:after,:coulomb_action)
    observer===nothing || observer(:before,:full_gradient_merge)
    p.gx .= p.nuclear.buffers.gx .+ p.coulomb.gx
    p.gy .= p.nuclear.buffers.gy .+ p.coulomb.gy
    observer===nothing || observer(:after,:full_gradient_merge)
    return nothing
end

# Energy only: no AD, manual fields or pullbacks. Also used as the primal of
# the optional host-side whole-energy AD experiment.
function components_kernel!(out,x,y,kx,ky,n,q,rho,spin,krho,tau,current,v,potential,w,lt,gt,st,cc,kinetic,local_term)
    a = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if a <= size(x,1)
        @inbounds begin
            value = 0.0
            for k in axes(x,3),s in 1:2
                value += n[k]*kinetic[q[k]]*(x[a,s,k]*kx[a,s,k]+y[a,s,k]*ky[a,s,k])
            end
            out[a,1] = w*value
            rn,rp = rho[a,1],rho[a,2]
            for j in 1:4
                out[a,1+j] = w*local_point_energy(rn,rp,spin[a,1,1],spin[a,2,1],spin[a,3,1],
                    spin[a,1,2],spin[a,2,2],spin[a,3,2],lt[j])
            end
            out[a,6] = w*surface_point_energy(rn,rp,krho[a,1],krho[a,2],gt[1])
            out[a,7] = w*momentum_point_energy(rn,rp,tau[a,1],tau[a,2],
                current[a,1,1],current[a,2,1],current[a,3,1],current[a,1,2],current[a,2,2],current[a,3,2],gt[2])
            for j in 1:3
                out[a,7+j] = w*spin_gradient_point_energy(v,a,st[j])
            end
            out[a,11] = cc.direct ? w*rp*potential[a]/2 : 0.0
            out[a,12] = w*slater_point_energy(rp,cc)
            if local_term !== nothing
                out[a,13] = w*local_term.energy(rn,rp,local_term.parameters)
            end
        end
    end
    return nothing
end

function gpu_full_energy!(p,c;threads=128)
    size(p.components,2) == length(FULL_ENERGY_NAMES) + (get(c,:local_term,nothing) !== nothing) || error("EDF and workspace component counts differ")
    gpu_gradient_densities!(p.nuclear;threads)
    z,b = p.nuclear.base,p.nuclear.buffers
    d,op = p.coulomb.density,p.coulomb.operator
    copyto!(d.rho,view(z.buffers.rho,:,2))
    if c.cc.direct
        gpu_coulomb_apply!(d.potential,d.rho,op,c.cc.e2;threads)
    else
        fill!(d.potential,0.0)
    end
    CUDA.@cuda threads=threads blocks=cld(z.points,threads) components_kernel!(p.components,z.x,z.y,
        z.buffers.kx,z.buffers.ky,z.occupations,z.species,z.buffers.rho,z.buffers.spin,b.krho,b.tau,b.current,b.v,
        d.potential,z.weight,c.lterms,c.gterms,c.sterms,c.cc,c.kinetic,get(c,:local_term,nothing))
    return sum(p.components)
end

gpu_full_components(p) = Dict(name=>sum(view(p.components,:,i)) for (i,name) in enumerate(p.names))


function gpu_full_workspace_bytes(p)
    return gpu_gradient_workspace_bytes(p.nuclear)+gpu_coulomb_workspace_bytes(p.coulomb)-
        gpu_workspace_bytes(p.nuclear.base)+sum(sizeof(eltype(a))*length(a) for a in (p.gx,p.gy,p.components))
end

end
