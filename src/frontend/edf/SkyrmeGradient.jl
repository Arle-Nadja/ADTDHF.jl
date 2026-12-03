module SkyrmeGradient

using ..PeriodicFD3D: negative_laplacian4_3d!
using ..PeriodicGradient3D: derivative4_3d_at
using ..SpinorKinetic: spinor_kinetic_energy
using ..SkyrmeLocal: skyrme_local_energy
export GradientCouplings, gradient_couplings, select_gradient_terms, gradient_densities,
       surface_point_energy, momentum_point_energy, skyrme_gradient_energy, skyrme_central_energy

struct GradientCouplings
    surface_total::Float64
    surface_species::Float64
    momentum_total::Float64
    momentum_species::Float64
end

function gradient_couplings(parameters)
    t1,t2,x1,x2 = (Float64(parameters[k]) for k in ("t1","t2","x1","x2"))
    all(isfinite,(t1,t2,x1,x2)) || error("Finite gradient parameters required")
    return GradientCouplings((3*t1*(2+x1)-t2*(2+x2))/32,
        -(3*t1*(2*x1+1)+t2*(2*x2+1))/32,
        (t1*(2+x1)+t2*(2+x2))/8,(-t1*(2*x1+1)+t2*(2*x2+1))/8)
end

function select_gradient_terms(c,term)
    term in (:surface,:momentum,:combined) || error("Unknown gradient term: $term")
    g,m = term in (:surface,:combined),term in (:momentum,:combined)
    return GradientCouplings(g*c.surface_total,g*c.surface_species,m*c.momentum_total,m*c.momentum_species)
end

@inline function surface_point_energy(rn,rp,krn,krp,c)
    return c.surface_total*(rn+rp)*(krn+krp)+c.surface_species*(rn*krn+rp*krp)
end

@inline function momentum_point_energy(rn,rp,tn,tp,jnx,jny,jnz,jpx,jpy,jpz,c)
    return c.momentum_total*((rn+rp)*(tn+tp)-(jnx+jpx)^2-(jny+jpy)^2-(jnz+jpz)^2) +
        c.momentum_species*(rn*tn+rp*tp-jnx^2-jny^2-jnz^2-jpx^2-jpy^2-jpz^2)
end

function gradient_densities(x,y,shape,spacings,occupations,species)
    points,count = size(x,1),size(x,3)
    rho,tau,current = zeros(eltype(x),points,2),zeros(eltype(x),points,2),zeros(eltype(x),points,3,2)
    kx,ky = similar(x),similar(y)
    xc,yc = reshape(x,points,2*count),reshape(y,points,2*count)
    negative_laplacian4_3d!(reshape(kx,points,2*count),xc,shape,spacings)
    negative_laplacian4_3d!(reshape(ky,points,2*count),yc,shape,spacings)
    dx,dy = zeros(eltype(x),points,2,count,3),zeros(eltype(x),points,2,count,3)
    for k in 1:count,s in 1:2,a in 1:points
        @inbounds begin
            q,n = species[k],occupations[k]
            rho[a,q] += n*(x[a,s,k]^2+y[a,s,k]^2)
            tau[a,q] += n*(x[a,s,k]*kx[a,s,k]+y[a,s,k]*ky[a,s,k])
            for axis in 1:3
                column = s+2*(k-1)
                dx[a,s,k,axis] = derivative4_3d_at(xc,a,column,shape,spacings,axis)
                dy[a,s,k,axis] = derivative4_3d_at(yc,a,column,shape,spacings,axis)
                current[a,axis,q] += n*(x[a,s,k]*dy[a,s,k,axis]-y[a,s,k]*dx[a,s,k,axis])
            end
        end
    end
    krho = similar(rho)
    negative_laplacian4_3d!(krho,rho,shape,spacings)
    # Fourth-order local representative with integral sum(tau)=sum(n*psi'*K*psi).
    # Do not replace this with |D4 psi|^2, which vanishes at Nyquist.
    @. tau = tau-krho/2
    return (;rho,tau,current,krho,kx,ky,dx,dy)
end

function skyrme_gradient_energy(x,y,shape,spacings,occupations,species,c)
    f = gradient_densities(x,y,shape,spacings,occupations,species)
    value = zero(eltype(x))
    for a in axes(x,1)
        @inbounds value += surface_point_energy(f.rho[a,1],f.rho[a,2],f.krho[a,1],f.krho[a,2],c) +
            momentum_point_energy(f.rho[a,1],f.rho[a,2],f.tau[a,1],f.tau[a,2],
                f.current[a,1,1],f.current[a,2,1],f.current[a,3,1],f.current[a,1,2],f.current[a,2,2],f.current[a,3,2],c)
    end
    return prod(spacings)*value
end

function skyrme_central_energy(x,y,shape,spacings,occupations,species,c,local_c,kinetic)
    return skyrme_gradient_energy(x,y,shape,spacings,occupations,species,c) +
        skyrme_local_energy(x,y,prod(spacings),occupations,species,local_c) +
        spinor_kinetic_energy(x,y,shape,spacings,occupations,species,kinetic)
end

end
