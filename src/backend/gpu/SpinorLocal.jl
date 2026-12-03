module GPUSpinorLocal

using CUDA
using Enzyme
using ..PeriodicFD3D: negative_laplacian_3d_at, checked_fd_order
using ..SpinorDensities: spinor_point_densities
using ..SpinorKinetic: spinor_kinetic_point_energy
using ..LocalDensityTerms: ExtendedLocal
using ..SkyrmeLocal: local_point_energy
export local_isospin_point, gpu_spinor_workspace, gpu_spinor_densities!,
       gpu_local_gradient!, gpu_kinetic_gradient!, gpu_combined_gradient!,
       gpu_workspace_bytes

# Manual C energy and fields in isospin variables; no AD or production converter.
@inline function local_isospin_point(rn,rp,snx,sny,snz,spx,spy,spz,p)
    r0,r1 = rn+rp,rn-rp
    s0x,s0y,s0z = snx+spx,sny+spy,snz+spz
    s1x,s1y,s1z = snx-spx,sny-spy,snz-spz
    s0sq,s1sq = s0x*s0x+s0y*s0y+s0z*s0z,s1x*s1x+s1y*s1y+s1z*s1z
    f0 = p.c0r*r0*r0+p.c1r*r1*r1+p.c0s*s0sq+p.c1s*s1sq
    power,correction = 0.0,0.0
    if r0 != 0
        power = r0^p.a
        # The spin components are bounded by r0. Divide before squaring:
        # r0*r0 can round to zero in the tails while r0 is still positive.
        normalized = p.d0r + p.d1r*(r1/r0)^2
        if !iszero(p.d0s) || !iszero(p.d1s)
            spin0 = (s0x/r0)^2 + (s0y/r0)^2 + (s0z/r0)^2
            spin1 = (s1x/r0)^2 + (s1y/r0)^2 + (s1z/r0)^2
            normalized += p.d0s*spin0 + p.d1s*spin1
        end
        correction = (p.a*normalized*power)*r0
    end
    f3 = p.d0r*r0*r0+p.d1r*r1*r1+p.d0s*s0sq+p.d1s*s1sq
    u0,u1 = 2*(p.c0r+power*p.d0r)*r0+correction,2*(p.c1r+power*p.d1r)*r1
    b0,b1 = 2*(p.c0s+power*p.d0s),2*(p.c1s+power*p.d1s)
    return f0+power*f3,(u0+u1,u0-u1,b0*s0x+b1*s1x,b0*s0y+b1*s1y,b0*s0z+b1*s1z,
        b0*s0x-b1*s1x,b0*s0y-b1*s1y,b0*s0z-b1*s1z)
end

@inline function local_isospin_point(rn,rp,snx,sny,snz,spx,spy,spz,p::ExtendedLocal)
    energy,fields = local_isospin_point(rn,rp,snx,sny,snz,spx,spy,spz,p.base)
    dn,dp = p.term.partials(rn,rp,p.term.parameters)
    return energy+p.term.energy(rn,rp,p.term.parameters),
        (fields[1]+dn,fields[2]+dp,fields[3],fields[4],fields[5],fields[6],fields[7],fields[8])
end

function density_kernel!(rho,spin,x,y,n,species)
    a = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if a <= size(x,1)
        rn,rp,snx,sny,snz,spx,spy,spz = 0.,0.,0.,0.,0.,0.,0.,0.
        for k in axes(x,3)
            @inbounds begin
                r,sx,sy,sz = spinor_point_densities(x[a,1,k],y[a,1,k],x[a,2,k],y[a,2,k])
                occupation = n[k]
                if species[k] == 1
                    rn += occupation*r;snx += occupation*sx;sny += occupation*sy;snz += occupation*sz
                else
                    rp += occupation*r;spx += occupation*sx;spy += occupation*sy;spz += occupation*sz
                end
            end
        end
        @inbounds begin
            rho[a,1],rho[a,2] = rn,rp
            spin[a,1,1],spin[a,2,1],spin[a,3,1] = snx,sny,snz
            spin[a,1,2],spin[a,2,2],spin[a,3,2] = spx,spy,spz
        end
    end
    return nothing
end

function local_ad_kernel!(fields,terms,rho,spin,weight,c)
    a = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if a <= size(rho,1)
        @inbounds begin
            values = (rho[a,1],rho[a,2],spin[a,1,1],spin[a,2,1],spin[a,3,1],spin[a,1,2],spin[a,2,2],spin[a,3,2])
            ds = Enzyme.autodiff_deferred(Enzyme.Reverse,Enzyme.Const(local_point_energy),Enzyme.Active,
                Enzyme.Active(values[1]),Enzyme.Active(values[2]),Enzyme.Active(values[3]),Enzyme.Active(values[4]),
                Enzyme.Active(values[5]),Enzyme.Active(values[6]),Enzyme.Active(values[7]),Enzyme.Active(values[8]),Enzyme.Const(c))[1]
            terms[a] = weight*local_point_energy(values...,c)
            fields[a,1,1],fields[a,1,2] = ds[1],ds[2]
            fields[a,2,1],fields[a,3,1],fields[a,4,1] = ds[3],ds[4],ds[5]
            fields[a,2,2],fields[a,3,2],fields[a,4,2] = ds[6],ds[7],ds[8]
        end
    end
    return nothing
end

function local_manual_kernel!(fields,terms,rho,spin,weight,p)
    a = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if a <= size(rho,1)
        @inbounds begin
            energy,ds = local_isospin_point(rho[a,1],rho[a,2],spin[a,1,1],spin[a,2,1],spin[a,3,1],spin[a,1,2],spin[a,2,2],spin[a,3,2],p)
            terms[a] = weight*energy
            fields[a,1,1],fields[a,1,2] = ds[1],ds[2]
            fields[a,2,1],fields[a,3,1],fields[a,4,1] = ds[3],ds[4],ds[5]
            fields[a,2,2],fields[a,3,2],fields[a,4,2] = ds[6],ds[7],ds[8]
        end
    end
    return nothing
end

# Bilinear density pullback shared by B and C. One thread writes a complete spinor.
function local_pullback_kernel!(gx,gy,x,y,n,species,fields,weight)
    index = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if index <= size(x,1)*size(x,3)
        a,k = mod(index-1,size(x,1))+1,div(index-1,size(x,1))+1
        @inbounds begin
            q = species[k]
            u,bx,by,bz = fields[a,1,q],fields[a,2,q],fields[a,3,q],fields[a,4,q]
            xu,yu,xd,yd = x[a,1,k],y[a,1,k],x[a,2,k],y[a,2,k]
            factor = 2*weight*n[k]
            gx[a,1,k],gy[a,1,k] = factor*((u+bz)*xu+bx*xd+by*yd),factor*((u+bz)*yu+bx*yd-by*xd)
            gx[a,2,k],gy[a,2,k] = factor*((u-bz)*xd+bx*xu-by*yu),factor*((u-bz)*yd+bx*yu+by*xu)
        end
    end
    return nothing
end

function kinetic_laplacian_kernel!(kx,ky,x,y,shape,inverse_h2,order=Val(4))
    index = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if index <= length(x)
        a,column = mod(index-1,size(x,1))+1,div(index-1,size(x,1))+1
        @inbounds begin
            kx[index] = negative_laplacian_3d_at(x,a,column,shape,inverse_h2,order)
            ky[index] = negative_laplacian_3d_at(y,a,column,shape,inverse_h2,order)
        end
    end
    return nothing
end

function kinetic_ad_kernel!(direct_x,direct_y,barkx,barky,terms,x,y,kx,ky,n,species,weight,kinetic)
    index = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if index <= length(x)
        k = div(index-1,2*size(x,1))+1
        @inbounds begin
            occupation,coefficient = n[k],kinetic[species[k]]
            ds = Enzyme.autodiff_deferred(Enzyme.Reverse,Enzyme.Const(spinor_kinetic_point_energy),Enzyme.Active,
                Enzyme.Active(x[index]),Enzyme.Active(y[index]),Enzyme.Active(kx[index]),Enzyme.Active(ky[index]),
                Enzyme.Const(weight),Enzyme.Const(occupation),Enzyme.Const(coefficient))[1]
            terms[index] = spinor_kinetic_point_energy(x[index],y[index],kx[index],ky[index],weight,occupation,coefficient)
            direct_x[index],direct_y[index],barkx[index],barky[index] = ds[1],ds[2],ds[3],ds[4]
        end
    end
    return nothing
end

function kinetic_pullback_kernel!(gx,gy,direct_x,direct_y,barkx,barky,shape,inverse_h2,order=Val(4))
    index = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if index <= length(gx)
        a,column = mod(index-1,size(gx,1))+1,div(index-1,size(gx,1))+1
        @inbounds begin
            gx[index] = direct_x[index]+negative_laplacian_3d_at(barkx,a,column,shape,inverse_h2,order)
            gy[index] = direct_y[index]+negative_laplacian_3d_at(barky,a,column,shape,inverse_h2,order)
        end
    end
    return nothing
end

function kinetic_manual_kernel!(gx,gy,terms,x,y,kx,ky,n,species,weight,kinetic)
    index = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if index <= length(x)
        k = div(index-1,2*size(x,1))+1
        @inbounds begin
            factor = weight*n[k]*kinetic[species[k]]
            terms[index] = factor*(x[index]*kx[index]+y[index]*ky[index])
            gx[index],gy[index] = 2*factor*kx[index],2*factor*ky[index]
        end
    end
    return nothing
end

function gpu_spinor_workspace(state,config)
    shape,h = Tuple(Int.(config["grid_shape"])),Tuple(Float64.(config["spacings_fm"]))
    fd_order = checked_fd_order(get(config,"finite_difference_order",4))
    occupations,species = Float64.(config["occupations"]),Int32.(config["species"])
    return gpu_spinor_workspace(state,shape,h,fd_order,occupations,species)
end

# This entry has concrete geometry/metadata and no configuration dictionary.
# Whole-energy AD can prepare constants before entering the differentiated call.
function gpu_spinor_workspace(state,shape::NTuple{3,Int},h::NTuple{3,Float64},fd_order::Val,occupations,species)
    points,count = size(state,1),size(state,3)
    buffer() = CUDA.CuArray{Float64}(undef,size(state)...)
    buffers = (;rho=CUDA.CuArray{Float64}(undef,points,2),spin=CUDA.CuArray{Float64}(undef,points,3,2),
        fields_b=CUDA.CuArray{Float64}(undef,points,4,2),fields_c=CUDA.CuArray{Float64}(undef,points,4,2),
        local_terms_b=CUDA.CuArray{Float64}(undef,points),local_terms_c=CUDA.CuArray{Float64}(undef,points),
        kx=buffer(),ky=buffer(),direct_x=buffer(),direct_y=buffer(),barkx=buffer(),barky=buffer(),
        kinetic_gx_b=buffer(),kinetic_gy_b=buffer(),kinetic_gx_c=buffer(),kinetic_gy_c=buffer(),
        kinetic_terms_b=buffer(),kinetic_terms_c=buffer(),gx_b=buffer(),gy_b=buffer(),gx_c=buffer(),gy_c=buffer())
    return (;shape,h,points,count,fd_order,weight=prod(h),inverse_h2=ntuple(i -> inv(h[i]^2),3),
        x=CUDA.CuArray(real.(state)),y=CUDA.CuArray(imag.(state)),
        occupations=CUDA.CuArray(occupations),species=CUDA.CuArray(species),buffers)
end

gpu_workspace_bytes(p) = sum(sizeof(eltype(a))*length(a) for a in (p.x,p.y,p.occupations,p.species,values(p.buffers)...))


function gpu_spinor_densities!(p;threads=128)
    CUDA.@cuda threads=threads blocks=cld(p.points,threads) density_kernel!(p.buffers.rho,p.buffers.spin,p.x,p.y,p.occupations,p.species)
    return nothing
end

function gpu_local_gradient!(p,c,manual;threads=128,path=:B)
    gpu_spinor_densities!(p;threads)
    b = p.buffers
    if path == :B
        CUDA.@cuda threads=threads blocks=cld(p.points,threads) local_ad_kernel!(b.fields_b,b.local_terms_b,b.rho,b.spin,p.weight,c)
        CUDA.@cuda threads=threads blocks=cld(p.points*p.count,threads) local_pullback_kernel!(b.gx_b,b.gy_b,p.x,p.y,p.occupations,p.species,b.fields_b,p.weight)
    elseif path == :C
        CUDA.@cuda threads=threads blocks=cld(p.points,threads) local_manual_kernel!(b.fields_c,b.local_terms_c,b.rho,b.spin,p.weight,manual)
        CUDA.@cuda threads=threads blocks=cld(p.points*p.count,threads) local_pullback_kernel!(b.gx_c,b.gy_c,p.x,p.y,p.occupations,p.species,b.fields_c,p.weight)
    else
        error("Unknown GPU local path: $path")
    end
    return nothing
end

function gpu_kinetic_gradient!(p,kinetic;threads=128,path=:B)
    b = p.buffers
    columns = p.points,2*p.count
    x,y,kx,ky = reshape(p.x,columns),reshape(p.y,columns),reshape(b.kx,columns),reshape(b.ky,columns)
    CUDA.@cuda threads=threads blocks=cld(length(p.x),threads) kinetic_laplacian_kernel!(kx,ky,x,y,p.shape,p.inverse_h2,p.fd_order)
    if path == :B
        CUDA.@cuda threads=threads blocks=cld(length(p.x),threads) kinetic_ad_kernel!(b.direct_x,b.direct_y,b.barkx,b.barky,b.kinetic_terms_b,
            p.x,p.y,b.kx,b.ky,p.occupations,p.species,p.weight,kinetic)
        CUDA.@cuda threads=threads blocks=cld(length(p.x),threads) kinetic_pullback_kernel!(reshape(b.kinetic_gx_b,columns),reshape(b.kinetic_gy_b,columns),
            reshape(b.direct_x,columns),reshape(b.direct_y,columns),reshape(b.barkx,columns),reshape(b.barky,columns),p.shape,p.inverse_h2,p.fd_order)
    elseif path == :C
        CUDA.@cuda threads=threads blocks=cld(length(p.x),threads) kinetic_manual_kernel!(b.kinetic_gx_c,b.kinetic_gy_c,b.kinetic_terms_c,
            p.x,p.y,b.kx,b.ky,p.occupations,p.species,p.weight,kinetic)
    else
        error("Unknown GPU kinetic path: $path")
    end
    return nothing
end

function gpu_combined_gradient!(p,c,manual,kinetic;threads=128,path=:B)
    gpu_local_gradient!(p,c,manual;threads,path)
    gpu_kinetic_gradient!(p,kinetic;threads,path)
    b = p.buffers
    if path == :B
        b.gx_b .+= b.kinetic_gx_b
        b.gy_b .+= b.kinetic_gy_b
    else
        b.gx_c .+= b.kinetic_gx_c
        b.gy_c .+= b.kinetic_gy_c
    end
    return nothing
end

end
