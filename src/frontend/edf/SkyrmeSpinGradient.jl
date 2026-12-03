module SkyrmeSpinGradient

using ..PeriodicFD3D: negative_laplacian4_3d!
using ..PeriodicGradient3D: derivative4_3d!, derivative4_3d_at
using ..SpinorDensities: species_spin_densities!
using ..SkyrmeGradient: gradient_densities, skyrme_central_energy
export SpinGradientCouplings, spin_gradient_couplings, select_spin_gradient_terms,
       pauli_bilinear, pauli_component, levi_civita, curl4!, spin_gradient_densities,
       spin_vector_point_energy, spin_tensor_point_energy, spin_orbit_point_energy,
       spin_gradient_point_energy, skyrme_spin_gradient_energy, skyrme_nuclear_energy

struct SpinGradientCouplings
    surface_total::Float64
    surface_species::Float64
    kinetic_total::Float64
    kinetic_species::Float64
    orbit_total::Float64
    orbit_species::Float64
end

function spin_gradient_couplings(p,profile=:force_central)
    profile in (:reference_minimal,:force_central) || error("Unknown nuclear profile: $profile")
    t1,t2,x1,x2,w0 = (Float64(p[k]) for k in ("t1","t2","x1","x2","W0"))
    all(isfinite,(t1,t2,x1,x2,w0)) || error("Finite spin-gradient parameters required")
    full = profile == :force_central
    return SpinGradientCouplings(-full*(3*t1*x1-t2*x2)/32,full*(3*t1+t2)/32,
        full*(t1*x1+t2*x2)/8,-full*(t1-t2)/8,-w0/2,-w0/2)
end

function select_spin_gradient_terms(c,term)
    term in (:surface,:kinetic,:orbit,:combined) || error("Unknown spin-gradient term: $term")
    g,t,o = term in (:surface,:combined),term in (:kinetic,:combined),term in (:orbit,:combined)
    return SpinGradientCouplings(g*c.surface_total,g*c.surface_species,t*c.kinetic_total,
        t*c.kinetic_species,o*c.orbit_total,o*c.orbit_species)
end

@inline levi_civita(i,j,k) = (i == j || j == k || i == k) ? 0 : ((i-j)*(j-k)*(k-i)÷2)

# u' sigma_nu v, split into real and imaginary parts; no complex AD required.
@inline function pauli_bilinear(xu,yu,xd,yd,vxu,vyu,vxd,vyd,nu)
    if nu == 1
        return xu*vxd+yu*vyd+xd*vxu+yd*vyu, xu*vyd-yu*vxd+xd*vyu-yd*vxu
    elseif nu == 2
        return xu*vyd-yu*vxd-xd*vyu+yd*vxu, -xu*vxd-yu*vyd+xd*vxu+yd*vyu
    else
        return xu*vxu+yu*vyu-xd*vxd-yd*vyd, xu*vyu-yu*vxu-xd*vyd+yd*vxd
    end
end

@inline function pauli_component(xu,yu,xd,yd,nu,s)
    if nu == 1
        return s == 1 ? (xd,yd) : (xu,yu)
    elseif nu == 2
        return s == 1 ? (yd,-xd) : (-yu,xu)
    else
        return s == 1 ? (xu,yu) : (-xd,-yd)
    end
end

# Curl is self-adjoint for the uniform periodic metric, unlike each D_mu.
function curl4!(output,input,shape,spacings)
    fill!(output,zero(eltype(output)))
    columns = reshape(input,size(input,1),:)
    for q in axes(input,3),a in axes(input,1),i in 1:3,mu in 1:3,nu in 1:3
        sign = levi_civita(i,mu,nu)
        if sign != 0
            @inbounds output[a,i,q] += sign*derivative4_3d_at(columns,a,nu+3*(q-1),shape,spacings,mu)
        end
    end
    return nothing
end

function spin_gradient_densities(x,y,shape,spacings,occupations,species)
    base = gradient_densities(x,y,shape,spacings,occupations,species)
    points,count = size(x,1),size(x,3)
    rho,spin = zeros(points,2),zeros(points,3,2)
    species_spin_densities!(rho,spin,x,y,occupations,species)
    kinetic,tensor,kspin = zeros(points,3,2),zeros(points,3,3,2),zeros(points,3,2)
    negative_laplacian4_3d!(reshape(kspin,points,6),reshape(spin,points,6),shape,spacings)
    for k in 1:count,a in 1:points,nu in 1:3
        q,n = species[k],occupations[k]
        @inbounds begin
            re,_ = pauli_bilinear(x[a,1,k],y[a,1,k],x[a,2,k],y[a,2,k],
                base.kx[a,1,k],base.ky[a,1,k],base.kx[a,2,k],base.ky[a,2,k],nu)
            kinetic[a,nu,q] += n*re
            for mu in 1:3
                _,value = pauli_bilinear(x[a,1,k],y[a,1,k],x[a,2,k],y[a,2,k],
                    base.dx[a,1,k,mu],base.dy[a,1,k,mu],base.dx[a,2,k,mu],base.dy[a,2,k,mu],nu)
                tensor[a,mu,nu,q] += n*value
            end
        end
    end
    kinetic .-= kspin./2
    grad_rho,curl_current = zeros(points,3,2),zeros(points,3,2)
    for q in 1:2,mu in 1:3,a in 1:points
        @inbounds grad_rho[a,mu,q] = derivative4_3d_at(rho,a,q,shape,spacings,mu)
    end
    curl4!(curl_current,base.current,shape,spacings)
    # Contiguous 48 local variables per point, shared by whole-energy and local AD.
    values = zeros(48,points)
    for q in 1:2,nu in 1:3,a in 1:points
        b = nu+3*(q-1)
        @inbounds begin
            values[b,a],values[6+b,a],values[12+b,a] = spin[a,nu,q],kspin[a,nu,q],kinetic[a,nu,q]
            values[36+b,a],values[42+b,a] = grad_rho[a,nu,q],curl_current[a,nu,q]
            for mu in 1:3
                values[18+mu+3*(nu-1)+9*(q-1),a] = tensor[a,mu,nu,q]
            end
        end
    end
    return (;base,spin,kspin,kinetic,tensor,grad_rho,curl_current,values)
end

@inline function spin_vector_point_energy(sn,sp,kn,kp,tn,tp,cn,cp,c)
    return -c.surface_total*(sn+sp)*(kn+kp)-c.surface_species*(sn*kn+sp*kp) +
        c.kinetic_total*(sn+sp)*(tn+tp)+c.kinetic_species*(sn*tn+sp*tp) +
        c.orbit_total*(sn+sp)*(cn+cp)+c.orbit_species*(sn*cn+sp*cp)
end

@inline spin_tensor_point_energy(jn,jp,c) = -c.kinetic_total*(jn+jp)^2-c.kinetic_species*(jn^2+jp^2)

@inline spin_orbit_point_energy(gn,gp,jn,jp,sign,c) =
    -sign*(c.orbit_total*(gn+gp)*(jn+jp)+c.orbit_species*(gn*jn+gp*jp))

function spin_gradient_point_energy(v,a,c)
    value = zero(eltype(v))
    for nu in 1:3
        @inbounds begin
            sn,sp = v[nu,a],v[nu+3,a]
            kn,kp = v[6+nu,a],v[9+nu,a]
            tn,tp = v[12+nu,a],v[15+nu,a]
            cn,cp = v[42+nu,a],v[45+nu,a]
            value += spin_vector_point_energy(sn,sp,kn,kp,tn,tp,cn,cp,c)
        end
    end
    for mu in 1:3,nu in 1:3
        @inbounds begin
            jn,jp = v[18+mu+3*(nu-1),a],v[27+mu+3*(nu-1),a]
            value += spin_tensor_point_energy(jn,jp,c)
            for axis in 1:3
                sign = levi_civita(axis,mu,nu)
                gn,gp = v[36+axis,a],v[39+axis,a]
                value += spin_orbit_point_energy(gn,gp,jn,jp,sign,c)
            end
        end
    end
    return value
end

function skyrme_spin_gradient_energy(x,y,shape,spacings,occupations,species,c)
    f = spin_gradient_densities(x,y,shape,spacings,occupations,species)
    value = zero(eltype(x))
    for a in axes(x,1)
        value += spin_gradient_point_energy(f.values,a,c)
    end
    return prod(spacings)*value
end

function skyrme_nuclear_energy(x,y,shape,spacings,occupations,species,c,gradient_c,local_c,kinetic)
    return skyrme_spin_gradient_energy(x,y,shape,spacings,occupations,species,c) +
        skyrme_central_energy(x,y,shape,spacings,occupations,species,gradient_c,local_c,kinetic)
end

end
