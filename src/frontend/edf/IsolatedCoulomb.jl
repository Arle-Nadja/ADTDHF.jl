module IsolatedCoulomb

using ..SkyrmeSpinGradient: skyrme_nuclear_energy
export CoulombCouplings, coulomb_couplings, select_coulomb_terms, cell_green_average,
       isolated_coulomb_kernel, isolated_coulomb_apply!, slater_point_energy, coulomb_point_energy,
       coulomb_density_energy, skyrme_coulomb_energy, skyrme_total_energy,
       truncated_coulomb_geometry, truncated_coulomb_spectrum, truncated_coulomb_kernel

struct CoulombCouplings
    e2::Float64
    direct::Bool
    exchange::Bool
end

function coulomb_couplings(p)
    p["exchange"] == "unpolarized_Slater" || error("Only the stated Slater exchange convention is implemented")
    p["boundary"] == "isolated_free_space" && p["kernel"] in
        ("source_cell_average_1_over_r","truncated_spectral_1_over_r") || error("Coulomb boundary/kernel mismatch")
    h,c,e,alpha = (Float64(p[k]) for k in ("planck_constant_joule_second","speed_of_light_metre_second","electron_volt_joule","fine_structure_constant"))
    all(v -> isfinite(v) && v > 0,(h,c,e,alpha)) || error("Positive finite charge constants required")
    return CoulombCouplings(alpha*h*c/(2*pi*e)*1e9,true,true)
end

function select_coulomb_terms(c,term)
    term in (:direct,:exchange,:combined) || error("Unknown Coulomb term: $term")
    return CoulombCouplings(c.e2,term in (:direct,:combined),term in (:exchange,:combined))
end

# Mixed antiderivative of 1/r. Use principal atan, not the atan2 branch.
# Cell-center offsets have half-integer faces, so these arguments never vanish.
function green_primitive(x,y,z)
    r = sqrt(x*x+y*y+z*z)
    return x*y*log(z+r)+y*z*log(x+r)+z*x*log(y+r) -
        (x*x*atan(y*z/(x*r))+y*y*atan(z*x/(y*r))+z*z*atan(x*y/(z*r)))/2
end

function cell_green_average(offset,spacings)
    total = 0.0
    for sx in (-1,1),sy in (-1,1),sz in (-1,1)
        x,y,z = (offset[1]+sx/2)*spacings[1],(offset[2]+sy/2)*spacings[2],(offset[3]+sz/2)*spacings[3]
        total += sx*sy*sz*green_primitive(x,y,z)
    end
    return total/prod(spacings)
end

function isolated_coulomb_kernel(shape,spacings)
    length(shape) == 3 && all(n -> n isa Integer && n > 0,shape) || error("Three positive grid dimensions required")
    length(spacings) == 3 && all(h -> isfinite(h) && h > 0,spacings) || error("Three positive spacings required")
    result = [cell_green_average((ix,iy,iz),spacings) for ix in 0:shape[1]-1,iy in 0:shape[2]-1,iz in 0:shape[3]-1]
    all(v -> isfinite(v) && v > 0,result) || error("Nonpositive or nonfinite free-space kernel")
    return result
end

# Vico, Greengard & Ferrando (2016), equations (10), (13), with the 4*pi
# factor restored for our 1/r convention. Vico, Greengard & Ferrando, JCP (2016), doi:10.1016/j.jcp.2016.07.028.
# The conservative rectangular extension uses R=1.8*maximum(box lengths).
# All physical pair distances are < R. Each precompute period is >= 2R and
# >= 4 times that axis's box length. This is not a periodic Poisson solve.
function truncated_coulomb_geometry(shape,h)
    length(shape)==length(h)==3 || error("Three dimensions and spacings required")
    all(n -> n isa Integer && n>0,shape) || error("Positive integer dimensions required")
    all(d -> isfinite(d) && d>0,h) || error("Positive finite spacings required")
    shape,h=Tuple(Int.(shape)),Tuple(Float64.(h))
    radius=1.8*maximum(shape.*h)
    precompute_shape=ntuple(a -> max(4*shape[a],2*ceil(Int,radius/h[a])),3)
    return (;shape,h,radius,precompute_shape)
end

function truncated_coulomb_spectrum(geometry)
    m,h,r=geometry.precompute_shape,geometry.h,geometry.radius
    wave(a,j)=2*pi*(j<=div(m[a],2) ? j : j-m[a])/(m[a]*h[a])
    # sinc(x)=sin(pi*x)/(pi*x): stable at k=0, where Ghat=2*pi*R^2.
    result=Array{ComplexF64}(undef,m)
    for index in CartesianIndices(result)
        k=sqrt(sum(wave(a,index[a]-1)^2 for a in 1:3))
        result[index]=2*pi*r*r*sinc(r*k/(2*pi))^2
    end
    return result
end

function truncated_coulomb_kernel(shape,h,inverse_transform)
    geometry=truncated_coulomb_geometry(shape,h)
    # Callback must implement normalized inverse DFT, independent of backend.
    spatial=inverse_transform(truncated_coulomb_spectrum(geometry))
    size(spatial)==geometry.precompute_shape || error("Inverse transform shape mismatch")
    all(isfinite,spatial) || error("Nonfinite truncated kernel")
    maximum(abs,imag.(spatial))<=1e-12*max(maximum(abs,real.(spatial)),1.0) || error("Truncated kernel is not real")
    # Keep kernel units 1/fm: the existing convolution supplies e2*prod(h).
    result=real.(spatial[1:shape[1],1:shape[2],1:shape[3]]) ./ prod(h)
    return result
end

# CPU baseline: source-cell collocation with no periodic images or background.
# O(N^2) time, O(N) kernel storage; a fast convolution will use this as its oracle.
function isolated_coulomb_apply!(output,rho,shape,spacings,kernel,e2)
    nx,ny,nz = shape
    scale = e2*prod(spacings)
    for iz in 1:nz,iy in 1:ny,ix in 1:nx
        value = zero(eltype(rho))
        for jz in 1:nz,jy in 1:ny,jx in 1:nx
            @inbounds value += kernel[abs(ix-jx)+1,abs(iy-jy)+1,abs(iz-jz)+1]*rho[jx+nx*(jy-1)+nx*ny*(jz-1)]
        end
        @inbounds output[ix+nx*(iy-1)+nx*ny*(iz-1)] = scale*value
    end
    return nothing
end

@inline function slater_point_energy(rho,c)
    # Physical vacuum, with the exact zero first derivative; no density floor.
    rho == 0 && return zero(rho)
    return c.exchange ? -(3*c.e2/4)*cbrt(3/pi)*rho^(4/3) : zero(rho)
end

@inline coulomb_point_energy(rho,potential,c) = (c.direct ? rho*potential/2 : zero(rho))+slater_point_energy(rho,c)

function coulomb_density_energy(rho,shape,spacings,kernel,c)
    potential = zeros(eltype(rho),length(rho))
    if c.direct
        isolated_coulomb_apply!(potential,rho,shape,spacings,kernel,c.e2)
    end
    value = zero(eltype(rho))
    for a in eachindex(rho)
        @inbounds value += coulomb_point_energy(rho[a],potential[a],c)
    end
    return prod(spacings)*value
end

function skyrme_coulomb_energy(x,y,shape,spacings,occupations,species,kernel,c)
    rho = zeros(eltype(x),size(x,1))
    for k in axes(x,3),s in 1:2,a in axes(x,1)
        if species[k] == 2
            @inbounds rho[a] += occupations[k]*(x[a,s,k]^2+y[a,s,k]^2)
        end
    end
    return coulomb_density_energy(rho,shape,spacings,kernel,c)
end

function skyrme_total_energy(x,y,shape,spacings,occupations,species,kernel,c,spin_c,gradient_c,local_c,kinetic)
    return skyrme_coulomb_energy(x,y,shape,spacings,occupations,species,kernel,c) +
        skyrme_nuclear_energy(x,y,shape,spacings,occupations,species,spin_c,gradient_c,local_c,kinetic)
end

end
