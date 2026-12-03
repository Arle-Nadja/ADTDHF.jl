module GPUFourierEDF

using CUDA
using ..GPUPeriodicFourier
using ..GPUSpinorLocal
using ..GPUSpinorGradient
using ..GPUFullEDF
using ..SkyrmeSpinGradient: pauli_component, levi_civita
import ..GPUSpinorGradient: gpu_gradient_densities!, gpu_gradient_action!, gpu_nuclear_action!,
    gpu_gradient_workspace_bytes
import ..GPUFullEDF: gpu_full_workspace

# Dispatch on the spatial operator to allocate the Fourier plans only when used.
struct FourierNuclearWorkspace{B,G,F,S,E}
    base::B
    buffers::G
    fft::F
    symbols::S
    extra::E
end

function gpu_full_workspace(state,config,kernel,::Val{:fourier},local_component=false)
    old=gpu_gradient_workspace(state,config)
    z=old.base;n=z.points
    symbols=gpu_fourier_symbols(z.shape,z.h)
    fft=(orbitals=gpu_fourier_workspace(z.shape,2*z.count,symbols),
         scalar=gpu_fourier_workspace(z.shape,2,symbols),
         vector=gpu_fourier_workspace(z.shape,6,symbols))
    array(dims...)=CUDA.CuArray{Float64}(undef,dims...)
    extra=(grad_rho=array(n,3,2),curl_current=array(n,3,2),scalar=array(n,2),vector=array(n,3,2))
    nuclear=FourierNuclearWorkspace(z,old.buffers,fft,symbols,extra)
    return GPUFullEDF.full_workspace_from_nuclear(nuclear,kernel,local_component)
end


gpu_gradient_workspace_bytes(p::FourierNuclearWorkspace)=
    gpu_gradient_workspace_bytes((;base=p.base,buffers=p.buffers))+
    gpu_fourier_symbol_bytes(p.symbols)+sum(sizeof(eltype(op.work))*length(op.work) for op in values(p.fft))+
    sum(sizeof(eltype(a))*length(a) for a in values(p.extra))

# Values are already differentiated outside the point kernel. No FD stencil
# remains in this path, including gradients of fields and weighted orbitals.
function pack_fourier_kernel!(v,tau,kinetic,spin,kspin,krho,tensor,grad,curl)
    a=(CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if a<=size(tau,1)
        @inbounds for q in 1:2
            tau[a,q]-=krho[a,q]/2
            for nu in 1:3
                b=nu+3*(q-1)
                kinetic[a,nu,q]-=kspin[a,nu,q]/2
                v[b,a],v[6+b,a],v[12+b,a]=spin[a,nu,q],kspin[a,nu,q],kinetic[a,nu,q]
                v[36+b,a],v[42+b,a]=grad[a,nu,q],curl[a,nu,q]
                for mu in 1:3
                    v[18+mu+3*(nu-1)+9*(q-1),a]=tensor[a,mu,nu,q]
                end
            end
        end
    end
    return nothing
end

function curl_add!(out,input,mu)
    for nu in 1:3,axis in 1:3
        sign=levi_civita(nu,mu,axis)
        if sign != 0
            view(out,:,nu,:) .+= sign.*view(input,:,axis,:)
        end
    end
end

function gpu_gradient_densities!(p::FourierNuclearWorkspace;threads=128)
    z,b,e,f=p.base,p.buffers,p.extra,p.fft
    gpu_spinor_densities!(z;threads)
    gpu_fourier_pair!(z.buffers.kx,z.buffers.ky,z.x,z.y,f.orbitals,0)
    for mu in 1:3
        gpu_fourier_pair!(view(b.dx,:,:,:,mu),view(b.dy,:,:,:,mu),z.x,z.y,f.orbitals,mu)
    end
    CUDA.@cuda threads=threads blocks=cld(z.points,threads) GPUSpinorGradient.density_kernel!(
        b.tau,b.current,b.kinetic,b.tensor,z.x,z.y,z.buffers.kx,z.buffers.ky,b.dx,b.dy,z.occupations,z.species)
    gpu_fourier_apply!(b.krho,z.buffers.rho,f.scalar,0)
    gpu_fourier_apply!(b.kspin,z.buffers.spin,f.vector,0)
    fill!(e.curl_current,0.0)
    for mu in 1:3
        gpu_fourier_apply!(e.scalar,z.buffers.rho,f.scalar,mu)
        view(e.grad_rho,:,mu,:) .= e.scalar
        gpu_fourier_apply!(e.vector,b.current,f.vector,mu)
        curl_add!(e.curl_current,e.vector,mu)
    end
    CUDA.@cuda threads=threads blocks=cld(z.points,threads) pack_fourier_kernel!(b.v,b.tau,b.kinetic,
        z.buffers.spin,b.kspin,b.krho,b.tensor,e.grad_rho,e.curl_current)
    return nothing
end

function field_adjoints!(p)
    b,e,f=p.buffers,p.extra,p.fft
    gpu_fourier_apply!(e.scalar,b.barkr,f.scalar,0);b.ur .+= e.scalar
    gpu_fourier_apply!(e.scalar,b.ut,f.scalar,0);b.ur .-= e.scalar./2
    gpu_fourier_apply!(e.vector,b.kr,f.vector,0);b.sr .+= e.vector
    gpu_fourier_apply!(e.vector,b.tr,f.vector,0);b.sr .-= e.vector./2
    for mu in 1:3
        gpu_fourier_apply!(e.vector,b.gr,f.vector,mu)
        b.ur .-= view(e.vector,:,mu,:) # D† = -D
        gpu_fourier_apply!(e.vector,b.cr,f.vector,mu)
        curl_add!(b.uj,e.vector,mu)    # curl† = curl
    end
    return nothing
end

function action_fourier_kernel!(gx,gy,x,y,kx,ky,ktx,kty,ur,ut,sr,tr,n,species,w)
    index=(CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if index<=length(x)
        a,s,k=mod(index-1,size(x,1))+1,mod(div(index-1,size(x,1)),2)+1,div(index-1,2*size(x,1))+1
        @inbounds begin
            q=species[k]
            rx=2*ur[a,q]*x[index]+ut[a,q]*kx[index]+ktx[index]
            ry=2*ur[a,q]*y[index]+ut[a,q]*ky[index]+kty[index]
            for nu in 1:3
                sx,sy=pauli_component(x[a,1,k],y[a,1,k],x[a,2,k],y[a,2,k],nu,s)
                kpx,kpy=pauli_component(kx[a,1,k],ky[a,1,k],kx[a,2,k],ky[a,2,k],nu,s)
                rx+=2*sr[a,nu,q]*sx+tr[a,nu,q]*kpx
                ry+=2*sr[a,nu,q]*sy+tr[a,nu,q]*kpy
            end
            gx[index],gy[index]=w*n[k]*rx,w*n[k]*ry
        end
    end
    return nothing
end

function current_fourier_kernel!(gx,gy,dx,dy,dtx,dty,uj,wr,n,species,w,mu)
    index=(CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if index<=length(gx)
        a,s,k=mod(index-1,size(gx,1))+1,mod(div(index-1,size(gx,1)),2)+1,div(index-1,2*size(gx,1))+1
        @inbounds begin
            q=species[k]
            rx,ry=uj[a,mu,q]*dx[a,s,k,mu],uj[a,mu,q]*dy[a,s,k,mu]
            for nu in 1:3
                sx,sy=pauli_component(dx[a,1,k,mu],dy[a,1,k,mu],dx[a,2,k,mu],dy[a,2,k,mu],nu,s)
                rx+=wr[a,mu,nu,q]*sx;ry+=wr[a,mu,nu,q]*sy
            end
            gx[index]+=w*n[k]*(ry+dty[index])
            gy[index]+=w*n[k]*(-rx-dtx[index])
        end
    end
    return nothing
end

function gpu_gradient_action!(p::FourierNuclearWorkspace,gc,sc,manual_g,manual_s;threads=128,path=:B)
    path in (:B,:C) || error("Unknown Fourier gradient path")
    gpu_gradient_densities!(p;threads)
    z,b=p.base,p.buffers
    blocks=cld(z.points,threads)
    if path==:B
        CUDA.@cuda threads=threads blocks=blocks GPUSpinorGradient.local_ad_kernel!(b.terms,b.ur,b.barkr,b.ut,b.uj,b.bars,z.buffers.rho,b.krho,b.tau,b.current,b.v,z.weight,gc,sc)
    else
        CUDA.@cuda threads=threads blocks=blocks GPUSpinorGradient.local_manual_kernel!(b.terms,b.ur,b.barkr,b.ut,b.uj,b.bars,z.buffers.rho,b.krho,b.tau,b.current,b.v,z.weight,manual_g,manual_s)
    end
    CUDA.@cuda threads=threads blocks=blocks GPUSpinorGradient.unpack_kernel!(b.sr,b.kr,b.tr,b.wr,b.gr,b.cr,b.bars)
    field_adjoints!(p)
    total=cld(length(z.x),threads)
    CUDA.@cuda threads=threads blocks=total GPUSpinorGradient.weighted_kernel!(b.tx,b.ty,z.x,z.y,b.ut,b.tr,b.uj,b.wr,z.species,0)
    gpu_fourier_pair!(b.tx,b.ty,b.tx,b.ty,p.fft.orbitals,0)
    CUDA.@cuda threads=threads blocks=total action_fourier_kernel!(b.gx,b.gy,z.x,z.y,z.buffers.kx,z.buffers.ky,b.tx,b.ty,b.ur,b.ut,b.sr,b.tr,z.occupations,z.species,z.weight)
    for mu in 1:3
        CUDA.@cuda threads=threads blocks=total GPUSpinorGradient.weighted_kernel!(b.tx,b.ty,z.x,z.y,b.ut,b.tr,b.uj,b.wr,z.species,mu)
        gpu_fourier_pair!(b.tx,b.ty,b.tx,b.ty,p.fft.orbitals,mu)
        CUDA.@cuda threads=threads blocks=total current_fourier_kernel!(b.gx,b.gy,b.dx,b.dy,b.tx,b.ty,b.uj,b.wr,z.occupations,z.species,z.weight,mu)
    end
    return nothing
end

function gpu_nuclear_action!(p::FourierNuclearWorkspace,gc,sc,lc,manual_g,manual_s,manual_l,kinetic;threads=128,path=:B)
    gpu_gradient_action!(p,gc,sc,manual_g,manual_s;threads,path)
    z,b=p.base,p.base.buffers
    gpu_local_gradient!(z,lc,manual_l;threads,path)
    # Kx/Ky from the density pass remain valid; the local pass only writes rho/s.
    if path==:B
        CUDA.@cuda threads=threads blocks=cld(length(z.x),threads) GPUSpinorLocal.kinetic_ad_kernel!(
            b.direct_x,b.direct_y,b.barkx,b.barky,b.kinetic_terms_b,z.x,z.y,b.kx,b.ky,z.occupations,z.species,z.weight,kinetic)
        gpu_fourier_pair!(b.kinetic_gx_b,b.kinetic_gy_b,b.barkx,b.barky,p.fft.orbitals,0)
        b.gx_b .+= b.direct_x .+ b.kinetic_gx_b
        b.gy_b .+= b.direct_y .+ b.kinetic_gy_b
        p.buffers.gx .+= b.gx_b;p.buffers.gy .+= b.gy_b
    else
        CUDA.@cuda threads=threads blocks=cld(length(z.x),threads) GPUSpinorLocal.kinetic_manual_kernel!(
            b.kinetic_gx_c,b.kinetic_gy_c,b.kinetic_terms_c,z.x,z.y,b.kx,b.ky,z.occupations,z.species,z.weight,kinetic)
        p.buffers.gx .+= b.gx_c .+ b.kinetic_gx_c
        p.buffers.gy .+= b.gy_c .+ b.kinetic_gy_c
    end
    return nothing
end

end
