module GPUOptimizedEDF
using CUDA
using Enzyme
using ..SpinorKinetic: spinor_kinetic_point_energy
using ..IsolatedCoulomb: CoulombCouplings,coulomb_point_energy
using ..SpinorRealTime: spinor_rhs_from_gradient!
import ..GPUSpinorLocal, ..GPUSpinorGradient, ..GPUCoulombFFT, ..GPUFullEDF, ..GPURealTime
export gpu_optimized_problem,gpu_optimized_rhs!,gpu_optimized_gradient!

# Exact structural adjoint for the standalone quadratic kinetic energy:
# E = w*n*c <psi,K psi>, with real symmetric K and spatially constant w,n,c.
# The two orbital occurrences contribute equally. Enzyme differentiates the
# unchanged point energy with K*psi held fixed; doubling adds the adjoint term.
# This rule is not valid for a nonlinear K or spatially varying kinetic c.
function kinetic_ad_reduced_kernel!(gx,gy,terms,x,y,kx,ky,n,species,w,kinetic)
    index = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if index <= length(x)
        k=div(index-1,2*size(x,1))+1
        @inbounds begin
            ds=Enzyme.autodiff_deferred(Enzyme.Reverse,Enzyme.Const(spinor_kinetic_point_energy),Enzyme.Active,
                Enzyme.Active(x[index]),Enzyme.Active(y[index]),Enzyme.Const(kx[index]),Enzyme.Const(ky[index]),
                Enzyme.Const(w),Enzyme.Const(n[k]),Enzyme.Const(kinetic[species[k]]))[1]
            gx[index],gy[index]=2*ds[1],2*ds[2]
            terms[index]=spinor_kinetic_point_energy(x[index],y[index],kx[index],ky[index],w,n[k],kinetic[species[k]])
        end
    end
    nothing
end

# For E_dir=w/2*rho' L rho, L is the fixed symmetric isolated convolution.
# The local AD rho derivative contains V/2; L'*(rho/2)=V/2 is reused from
# the forward potential. Slater exchange is still differentiated by Enzyme.
# The half-potential correction is a structural adjoint, not a general EDF rule.
function coulomb_ad_reduced_kernel!(terms,field,rho,potential,w,c)
    a = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if a <= length(rho)
        @inbounds begin
            ds=Enzyme.autodiff_deferred(Enzyme.Reverse,Enzyme.Const(coulomb_point_energy),Enzyme.Active,
                Enzyme.Active(rho[a]),Enzyme.Const(potential[a]),Enzyme.Const(c))[1]
            field[a]=ds[1]+(c.direct ? potential[a]/2 : 0.)
            terms[a]=w*coulomb_point_energy(rho[a],potential[a],c)
        end
    end
    nothing
end

function gpu_optimized_problem(state,config,c,kernel)
    get(config,"spatial_derivative","finite_difference")=="finite_difference" || error("Optimized rules require the periodic finite-difference backend")
    c.kinetic isa NTuple{2,Float64} || error("Optimized kinetic adjoint requires constant neutron/proton coefficients")
    all(isfinite,c.kinetic) || error("Finite kinetic coefficients required")
    c.cc isa CoulombCouplings || error("Optimized Coulomb rule supports only the stated direct quadratic plus Slater functional")
    all(isfinite,kernel) && eltype(kernel)==Float64 || error("Fixed real Coulomb kernel required")
    GPURealTime.gpu_tdhf_problem(state,config,c,kernel)
end

function gpu_optimized_gradient!(p,c;path=:B,threads=128)
    path in (:B,:C) || error("Unknown optimized path")
    # This builds rho, spin, K*psi, derivatives and gradient fields once.
    # Both optimized B and C reuse the same freshly computed data below.
    GPUSpinorGradient.gpu_gradient_action!(p.nuclear,c.gc,c.sc,c.gm,c.sm;path,threads)
    z,b=p.nuclear.base,p.nuclear.buffers
    v=z.buffers
    if path==:B
        CUDA.@cuda threads=threads blocks=cld(z.points,threads) GPUSpinorLocal.local_ad_kernel!(v.fields_b,v.local_terms_b,v.rho,v.spin,z.weight,c.lc)
        CUDA.@cuda threads=threads blocks=cld(z.points*z.count,threads) GPUSpinorLocal.local_pullback_kernel!(v.gx_b,v.gy_b,z.x,z.y,z.occupations,z.species,v.fields_b,z.weight)
        CUDA.@cuda threads=threads blocks=cld(length(z.x),threads) kinetic_ad_reduced_kernel!(v.kinetic_gx_b,v.kinetic_gy_b,v.kinetic_terms_b,z.x,z.y,v.kx,v.ky,z.occupations,z.species,z.weight,c.kinetic)
        b.gx .+= v.gx_b .+ v.kinetic_gx_b
        b.gy .+= v.gy_b .+ v.kinetic_gy_b
    else
        CUDA.@cuda threads=threads blocks=cld(z.points,threads) GPUSpinorLocal.local_manual_kernel!(v.fields_c,v.local_terms_c,v.rho,v.spin,z.weight,c.lm)
        CUDA.@cuda threads=threads blocks=cld(z.points*z.count,threads) GPUSpinorLocal.local_pullback_kernel!(v.gx_c,v.gy_c,z.x,z.y,z.occupations,z.species,v.fields_c,z.weight)
        CUDA.@cuda threads=threads blocks=cld(length(z.x),threads) GPUSpinorLocal.kinetic_manual_kernel!(v.kinetic_gx_c,v.kinetic_gy_c,v.kinetic_terms_c,z.x,z.y,v.kx,v.ky,z.occupations,z.species,z.weight,c.kinetic)
        b.gx .+= v.gx_c .+ v.kinetic_gx_c
        b.gy .+= v.gy_c .+ v.kinetic_gy_c
    end
    d,op=p.coulomb.density,p.coulomb.operator
    copyto!(d.rho,view(v.rho,:,2))
    if c.cc.direct
        GPUCoulombFFT.gpu_coulomb_apply!(d.potential,d.rho,op,c.cc.e2;threads)
    else
        fill!(d.potential,0.)
    end
    if path==:B
        CUDA.@cuda threads=threads blocks=cld(z.points,threads) coulomb_ad_reduced_kernel!(d.terms,d.field,d.rho,d.potential,z.weight,c.cc)
    else
        CUDA.@cuda threads=threads blocks=cld(z.points,threads) GPUCoulombFFT.density_manual_kernel!(d.terms,d.field,d.rho,d.potential,z.weight,c.cc)
    end
    CUDA.@cuda threads=threads blocks=cld(length(z.x),threads) GPUCoulombFFT.pullback_kernel!(p.coulomb.gx,p.coulomb.gy,z.x,z.y,z.occupations,z.species,d.field,z.weight)
    p.gx .= b.gx .+ p.coulomb.gx
    p.gy .= b.gy .+ p.coulomb.gy
    nothing
end

function gpu_optimized_rhs!(dx,dy,x,y,p;path=:B)
    GPURealTime.input!(p,x,y)
    gpu_optimized_gradient!(p.edf,p.c;path,threads=p.threads)
    spinor_rhs_from_gradient!(dx,dy,p.edf.gx,p.edf.gy,p.weight,p.n,p.hbar)
    nothing
end
end
