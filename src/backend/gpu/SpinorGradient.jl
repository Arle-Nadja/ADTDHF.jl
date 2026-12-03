module GPUSpinorGradient

using CUDA
using Enzyme
using ..PeriodicFD3D: negative_laplacian_3d_at, checked_fd_order
using ..PeriodicGradient3D: derivative_3d_at
using ..SkyrmeGradient: surface_point_energy, momentum_point_energy
using ..SkyrmeSpinGradient: pauli_bilinear, pauli_component, levi_civita,
    spin_vector_point_energy, spin_tensor_point_energy, spin_orbit_point_energy
using ..GPUSpinorLocal
export gpu_gradient_workspace, gpu_gradient_densities!, gpu_gradient_action!,
    gpu_nuclear_action!, gpu_gradient_workspace_bytes

function laplacian_kernel!(output,input,shape,inverse_h2,order=Val(4))
    index = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if index <= length(input)
        a,column = mod(index-1,size(input,1))+1,div(index-1,size(input,1))+1
        @inbounds output[index] = negative_laplacian_3d_at(input,a,column,shape,inverse_h2,order)
    end
    return nothing
end

function derivative_kernel!(output,input,shape,h,mu,order=Val(4))
    index = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if index <= length(input)
        a,column = mod(index-1,size(input,1))+1,div(index-1,size(input,1))+1
        @inbounds output[index] = derivative_3d_at(input,a,column,shape,h,mu,order)
    end
    return nothing
end

function density_kernel!(tau,current,kinetic,tensor,x,y,kx,ky,dx,dy,n,species)
    a = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if a <= size(x,1)
        @inbounds begin
            for q in 1:2
                tau[a,q] = 0.0
                for nu in 1:3
                    current[a,nu,q],kinetic[a,nu,q] = 0.0,0.0
                    for mu in 1:3
                        tensor[a,mu,nu,q] = 0.0
                    end
                end
            end
            for k in axes(x,3)
                q,occupation = species[k],n[k]
                for s in 1:2
                    tau[a,q] += occupation*(x[a,s,k]*kx[a,s,k]+y[a,s,k]*ky[a,s,k])
                    for mu in 1:3
                        current[a,mu,q] += occupation*(x[a,s,k]*dy[a,s,k,mu]-y[a,s,k]*dx[a,s,k,mu])
                    end
                end
                for nu in 1:3
                    re,_ = pauli_bilinear(x[a,1,k],y[a,1,k],x[a,2,k],y[a,2,k],
                        kx[a,1,k],ky[a,1,k],kx[a,2,k],ky[a,2,k],nu)
                    kinetic[a,nu,q] += occupation*re
                    for mu in 1:3
                        _,imv = pauli_bilinear(x[a,1,k],y[a,1,k],x[a,2,k],y[a,2,k],
                            dx[a,1,k,mu],dy[a,1,k,mu],dx[a,2,k,mu],dy[a,2,k,mu],nu)
                        tensor[a,mu,nu,q] += occupation*imv
                    end
                end
            end
        end
    end
    return nothing
end

function pack_kernel!(v,tau,kinetic,spin,kspin,krho,current,tensor,rho,shape,h,order=Val(4))
    a = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if a <= size(rho,1)
        @inbounds for q in 1:2
            tau[a,q] -= krho[a,q]/2
            for nu in 1:3
                b = nu+3*(q-1)
                kinetic[a,nu,q] -= kspin[a,nu,q]/2
                v[b,a],v[6+b,a],v[12+b,a] = spin[a,nu,q],kspin[a,nu,q],kinetic[a,nu,q]
                v[36+b,a] = derivative_3d_at(rho,a,q,shape,h,nu,order)
                curl_value = 0.0
                for mu in 1:3,axis in 1:3
                    sign = levi_civita(nu,mu,axis)
                    if sign != 0
                        curl_value += sign*derivative_3d_at(current,a,axis+3*(q-1),shape,h,mu,order)
                    end
                end
                v[42+b,a] = curl_value
                for mu in 1:3
                    v[18+mu+3*(nu-1)+9*(q-1),a] = tensor[a,mu,nu,q]
                end
            end
        end
    end
    return nothing
end

# All 48 shadows at one point have one owner. No cross-point accumulation.
function local_ad_kernel!(terms,ur,barkr,ut,uj,bars,rho,krho,tau,current,v,w,gc,sc)
    a = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if a <= size(rho,1)
        @inbounds begin
            rn,rp,kn,kp,tn,tp = rho[a,1],rho[a,2],krho[a,1],krho[a,2],tau[a,1],tau[a,2]
            ds = Enzyme.autodiff_deferred(Enzyme.Reverse,Enzyme.Const(surface_point_energy),Enzyme.Active,
                Enzyme.Active(rn),Enzyme.Active(rp),Enzyme.Active(kn),Enzyme.Active(kp),Enzyme.Const(gc))[1]
            dm = Enzyme.autodiff_deferred(Enzyme.Reverse,Enzyme.Const(momentum_point_energy),Enzyme.Active,
                Enzyme.Active(rn),Enzyme.Active(rp),Enzyme.Active(tn),Enzyme.Active(tp),
                Enzyme.Active(current[a,1,1]),Enzyme.Active(current[a,2,1]),Enzyme.Active(current[a,3,1]),
                Enzyme.Active(current[a,1,2]),Enzyme.Active(current[a,2,2]),Enzyme.Active(current[a,3,2]),Enzyme.Const(gc))[1]
            ur[a,1],ur[a,2],barkr[a,1],barkr[a,2] = ds[1]+dm[1],ds[2]+dm[2],ds[3],ds[4]
            ut[a,1],ut[a,2] = dm[3],dm[4]
            uj[a,1,1],uj[a,2,1],uj[a,3,1] = dm[5],dm[6],dm[7]
            uj[a,1,2],uj[a,2,2],uj[a,3,2] = dm[8],dm[9],dm[10]
            energy = surface_point_energy(rn,rp,kn,kp,gc)+momentum_point_energy(rn,rp,tn,tp,
                current[a,1,1],current[a,2,1],current[a,3,1],current[a,1,2],current[a,2,2],current[a,3,2],gc)
            for i in 1:48
                bars[i,a] = 0.0
            end
            for nu in 1:3
                sn,sp,ksn,ksp,stn,stp,cn,cp = v[nu,a],v[3+nu,a],v[6+nu,a],v[9+nu,a],v[12+nu,a],v[15+nu,a],v[42+nu,a],v[45+nu,a]
                dv = Enzyme.autodiff_deferred(Enzyme.Reverse,Enzyme.Const(spin_vector_point_energy),Enzyme.Active,
                    Enzyme.Active(sn),Enzyme.Active(sp),Enzyme.Active(ksn),Enzyme.Active(ksp),
                    Enzyme.Active(stn),Enzyme.Active(stp),Enzyme.Active(cn),Enzyme.Active(cp),Enzyme.Const(sc))[1]
                bars[nu,a],bars[3+nu,a],bars[6+nu,a],bars[9+nu,a] = dv[1],dv[2],dv[3],dv[4]
                bars[12+nu,a],bars[15+nu,a],bars[42+nu,a],bars[45+nu,a] = dv[5],dv[6],dv[7],dv[8]
                energy += spin_vector_point_energy(sn,sp,ksn,ksp,stn,stp,cn,cp,sc)
            end
            for mu in 1:3,nu in 1:3
                jn,jp = v[18+mu+3*(nu-1),a],v[27+mu+3*(nu-1),a]
                dj = Enzyme.autodiff_deferred(Enzyme.Reverse,Enzyme.Const(spin_tensor_point_energy),Enzyme.Active,
                    Enzyme.Active(jn),Enzyme.Active(jp),Enzyme.Const(sc))[1]
                bars[18+mu+3*(nu-1),a],bars[27+mu+3*(nu-1),a] = dj[1],dj[2]
                energy += spin_tensor_point_energy(jn,jp,sc)
                for axis in 1:3
                    sign = levi_civita(axis,mu,nu)
                    if sign != 0
                        gn,gp = v[36+axis,a],v[39+axis,a]
                        dobs = Enzyme.autodiff_deferred(Enzyme.Reverse,Enzyme.Const(spin_orbit_point_energy),Enzyme.Active,
                            Enzyme.Active(gn),Enzyme.Active(gp),Enzyme.Active(jn),Enzyme.Active(jp),Enzyme.Const(sign),Enzyme.Const(sc))[1]
                        bars[36+axis,a] += dobs[1];bars[39+axis,a] += dobs[2]
                        bars[18+mu+3*(nu-1),a] += dobs[3];bars[27+mu+3*(nu-1),a] += dobs[4]
                        energy += spin_orbit_point_energy(gn,gp,jn,jp,sign,sc)
                    end
                end
            end
            terms[a] = w*energy
        end
    end
    return nothing
end

# C uses independently constructed isoscalar/isovector constants.
function local_manual_kernel!(terms,ur,barkr,ut,uj,bars,rho,krho,tau,current,v,w,g,sc)
    a = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if a <= size(rho,1)
        @inbounds begin
            r0,r1 = rho[a,1]+rho[a,2],rho[a,1]-rho[a,2]
            k0,k1 = krho[a,1]+krho[a,2],krho[a,1]-krho[a,2]
            t0,t1 = tau[a,1]+tau[a,2],tau[a,1]-tau[a,2]
            energy = g.g0*r0*k0+g.g1*r1*k1+g.m0*r0*t0+g.m1*r1*t1
            for q in 1:2
                sign = q == 1 ? 1 : -1
                ur[a,q] = g.g0*k0+sign*g.g1*k1+g.m0*t0+sign*g.m1*t1
                barkr[a,q],ut[a,q] = g.g0*r0+sign*g.g1*r1,g.m0*r0+sign*g.m1*r1
                for mu in 1:3
                    j0,j1 = current[a,mu,1]+current[a,mu,2],current[a,mu,1]-current[a,mu,2]
                    uj[a,mu,q] = -2*(g.m0*j0+sign*g.m1*j1)
                end
            end
            for mu in 1:3
                energy -= g.m0*(current[a,mu,1]+current[a,mu,2])^2+g.m1*(current[a,mu,1]-current[a,mu,2])^2
            end
            for i in 1:48
                bars[i,a] = 0.0
            end
            for iso in 1:2
                sign_iso = iso == 1 ? 1 : -1
                gs,ts,os = sc.surface[iso],sc.kinetic[iso],sc.orbit[iso]
                for nu in 1:3
                    s = v[nu,a]+sign_iso*v[3+nu,a]
                    ks = v[6+nu,a]+sign_iso*v[9+nu,a]
                    t = v[12+nu,a]+sign_iso*v[15+nu,a]
                    curlj = v[42+nu,a]+sign_iso*v[45+nu,a]
                    energy += -gs*s*ks+ts*s*t+os*s*curlj
                    for q in 1:2
                        sign = q == 1 ? 1 : sign_iso
                        b = nu+3*(q-1)
                        bars[b,a] += sign*(-gs*ks+ts*t+os*curlj)
                        bars[6+b,a] -= sign*gs*s
                        bars[12+b,a] += sign*ts*s
                        bars[42+b,a] += sign*os*s
                    end
                end
                for mu in 1:3,nu in 1:3
                    j = v[18+mu+3*(nu-1),a]+sign_iso*v[27+mu+3*(nu-1),a]
                    energy -= ts*j*j
                    for q in 1:2
                        sign = q == 1 ? 1 : sign_iso
                        bars[18+mu+3*(nu-1)+9*(q-1),a] -= 2*sign*ts*j
                    end
                    for axis in 1:3
                        epsilon = levi_civita(axis,mu,nu)
                        if epsilon != 0
                            grad = v[36+axis,a]+sign_iso*v[39+axis,a]
                            energy -= epsilon*os*grad*j
                            for q in 1:2
                                sign = q == 1 ? 1 : sign_iso
                                bars[36+axis+3*(q-1),a] -= epsilon*sign*os*j
                                bars[18+mu+3*(nu-1)+9*(q-1),a] -= epsilon*sign*os*grad
                            end
                        end
                    end
                end
            end
            terms[a] = w*energy
        end
    end
    return nothing
end

function unpack_kernel!(sr,kr,tr,wr,gr,cr,bars)
    a = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if a <= size(sr,1)
        @inbounds for q in 1:2,nu in 1:3
            b = nu+3*(q-1)
            sr[a,nu,q],kr[a,nu,q],tr[a,nu,q] = bars[b,a],bars[6+b,a],bars[12+b,a]
            gr[a,nu,q],cr[a,nu,q] = bars[36+b,a],bars[42+b,a]
            for mu in 1:3
                wr[a,mu,nu,q] = bars[18+mu+3*(nu-1)+9*(q-1),a]
            end
        end
    end
    return nothing
end

function field_adjoint_kernel!(ur,sr,uj,barkr,ut,kr,tr,gr,cr,shape,h,inverse_h2,order=Val(4))
    a = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if a <= size(ur,1)
        @inbounds for q in 1:2
            correction = negative_laplacian_3d_at(barkr,a,q,shape,inverse_h2,order)-negative_laplacian_3d_at(ut,a,q,shape,inverse_h2,order)/2
            for mu in 1:3
                correction -= derivative_3d_at(gr,a,mu+3*(q-1),shape,h,mu,order)
            end
            ur[a,q] += correction
            for nu in 1:3
                b = nu+3*(q-1)
                sr[a,nu,q] += negative_laplacian_3d_at(kr,a,b,shape,inverse_h2,order)-negative_laplacian_3d_at(tr,a,b,shape,inverse_h2,order)/2
                curl = 0.0
                for mu in 1:3,axis in 1:3
                    sign = levi_civita(nu,mu,axis)
                    if sign != 0
                        curl += sign*derivative_3d_at(cr,a,axis+3*(q-1),shape,h,mu,order)
                    end
                end
                uj[a,nu,q] += curl
            end
        end
    end
    return nothing
end

function weighted_kernel!(tx,ty,x,y,ut,tr,uj,wr,species,mu)
    index = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if index <= length(x)
        a,s,k = mod(index-1,size(x,1))+1,mod(div(index-1,size(x,1)),2)+1,div(index-1,2*size(x,1))+1
        @inbounds begin
            q = species[k]
            scalar = mu == 0 ? ut[a,q] : uj[a,mu,q]
            rx,ry = scalar*x[index],scalar*y[index]
            for nu in 1:3
                coefficient = mu == 0 ? tr[a,nu,q] : wr[a,mu,nu,q]
                sx,sy = pauli_component(x[a,1,k],y[a,1,k],x[a,2,k],y[a,2,k],nu,s)
                rx += coefficient*sx;ry += coefficient*sy
            end
            tx[index],ty[index] = rx,ry
        end
    end
    return nothing
end

function action_kernel!(gx,gy,x,y,kx,ky,tx,ty,ur,ut,sr,tr,n,species,w,shape,inverse_h2,order=Val(4))
    index = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if index <= length(x)
        a,s,k = mod(index-1,size(x,1))+1,mod(div(index-1,size(x,1)),2)+1,div(index-1,2*size(x,1))+1
        @inbounds begin
            q,column = species[k],s+2*(k-1)
            rx = 2*ur[a,q]*x[index]+ut[a,q]*kx[index]+negative_laplacian_3d_at(tx,a,column,shape,inverse_h2,order)
            ry = 2*ur[a,q]*y[index]+ut[a,q]*ky[index]+negative_laplacian_3d_at(ty,a,column,shape,inverse_h2,order)
            for nu in 1:3
                sx,sy = pauli_component(x[a,1,k],y[a,1,k],x[a,2,k],y[a,2,k],nu,s)
                kpx,kpy = pauli_component(kx[a,1,k],ky[a,1,k],kx[a,2,k],ky[a,2,k],nu,s)
                rx += 2*sr[a,nu,q]*sx+tr[a,nu,q]*kpx
                ry += 2*sr[a,nu,q]*sy+tr[a,nu,q]*kpy
            end
            gx[index],gy[index] = w*n[k]*rx,w*n[k]*ry
        end
    end
    return nothing
end

function current_action_kernel!(gx,gy,dx,dy,tx,ty,uj,wr,n,species,w,shape,h,mu,order=Val(4))
    index = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if index <= length(gx)
        a,s,k = mod(index-1,size(gx,1))+1,mod(div(index-1,size(gx,1)),2)+1,div(index-1,2*size(gx,1))+1
        @inbounds begin
            q,column = species[k],s+2*(k-1)
            rx,ry = uj[a,mu,q]*dx[a,s,k,mu],uj[a,mu,q]*dy[a,s,k,mu]
            for nu in 1:3
                sx,sy = pauli_component(dx[a,1,k,mu],dy[a,1,k,mu],dx[a,2,k,mu],dy[a,2,k,mu],nu,s)
                rx += wr[a,mu,nu,q]*sx;ry += wr[a,mu,nu,q]*sy
            end
            # D†=-D; apply it to coefficient*psi, including varying coefficients.
            gx[index] += w*n[k]*(ry+derivative_3d_at(ty,a,column,shape,h,mu,order))
            gy[index] += w*n[k]*(-rx-derivative_3d_at(tx,a,column,shape,h,mu,order))
        end
    end
    return nothing
end

function gpu_gradient_workspace(state,config)
    base = gpu_spinor_workspace(state,config)
    return gpu_gradient_workspace_from_base(base)
end

function gpu_gradient_workspace_from_base(base)
    points,count = base.points,base.count
    array(dims...) = CUDA.CuArray{Float64}(undef,dims...)
    b = (;tau=array(points,2),current=array(points,3,2),kinetic=array(points,3,2),tensor=array(points,3,3,2),
        krho=array(points,2),kspin=array(points,3,2),dx=array(points,2,count,3),dy=array(points,2,count,3),
        v=array(48,points),bars=array(48,points),terms=array(points),ur=array(points,2),barkr=array(points,2),ut=array(points,2),
        uj=array(points,3,2),sr=array(points,3,2),kr=array(points,3,2),tr=array(points,3,2),wr=array(points,3,3,2),
        gr=array(points,3,2),cr=array(points,3,2),tx=array(points,2*count),ty=array(points,2*count),
        gx=array(size(base.x)...),gy=array(size(base.y)...))
    return (;base,buffers=b)
end


gpu_gradient_workspace_bytes(p) = gpu_workspace_bytes(p.base)+sum(sizeof(eltype(a))*length(a) for a in values(p.buffers))

function gpu_gradient_densities!(p;threads=128)
    z,b = p.base,p.buffers
    n,columns = z.points,2*z.count
    gpu_spinor_densities!(z;threads)
    CUDA.@cuda threads=threads blocks=cld(length(z.x),threads) GPUSpinorLocal.kinetic_laplacian_kernel!(
        reshape(z.buffers.kx,n,columns),reshape(z.buffers.ky,n,columns),reshape(z.x,n,columns),reshape(z.y,n,columns),z.shape,z.inverse_h2,z.fd_order)
    for mu in 1:3
        CUDA.@cuda threads=threads blocks=cld(length(z.x),threads) derivative_kernel!(reshape(view(b.dx,:,:,:,mu),n,columns),reshape(z.x,n,columns),z.shape,z.h,mu,z.fd_order)
        CUDA.@cuda threads=threads blocks=cld(length(z.y),threads) derivative_kernel!(reshape(view(b.dy,:,:,:,mu),n,columns),reshape(z.y,n,columns),z.shape,z.h,mu,z.fd_order)
    end
    CUDA.@cuda threads=threads blocks=cld(n,threads) density_kernel!(b.tau,b.current,b.kinetic,b.tensor,z.x,z.y,z.buffers.kx,z.buffers.ky,b.dx,b.dy,z.occupations,z.species)
    CUDA.@cuda threads=threads blocks=cld(2*n,threads) laplacian_kernel!(b.krho,z.buffers.rho,z.shape,z.inverse_h2,z.fd_order)
    CUDA.@cuda threads=threads blocks=cld(6*n,threads) laplacian_kernel!(reshape(b.kspin,n,6),reshape(z.buffers.spin,n,6),z.shape,z.inverse_h2,z.fd_order)
    CUDA.@cuda threads=threads blocks=cld(n,threads) pack_kernel!(b.v,b.tau,b.kinetic,z.buffers.spin,b.kspin,b.krho,
        reshape(b.current,n,6),b.tensor,z.buffers.rho,z.shape,z.h,z.fd_order)
    return nothing
end

function gpu_gradient_action!(p,gc,sc,manual_g,manual_s;threads=128,path=:B,observer=nothing)
    observer===nothing || observer(:before,:gradient_densities)
    gpu_gradient_densities!(p;threads)
    observer===nothing || observer(:after,:gradient_densities)
    z,b = p.base,p.buffers
    n,blocks = z.points,cld(z.points,threads)
    observer===nothing || observer(:before,:gradient_local_fields)
    if path == :B
        CUDA.@cuda threads=threads blocks=blocks local_ad_kernel!(b.terms,b.ur,b.barkr,b.ut,b.uj,b.bars,z.buffers.rho,b.krho,b.tau,b.current,b.v,z.weight,gc,sc)
    elseif path == :C
        CUDA.@cuda threads=threads blocks=blocks local_manual_kernel!(b.terms,b.ur,b.barkr,b.ut,b.uj,b.bars,z.buffers.rho,b.krho,b.tau,b.current,b.v,z.weight,manual_g,manual_s)
    else
        error("Unknown GPU gradient path: $path")
    end
    observer===nothing || observer(:after,:gradient_local_fields)
    observer===nothing || observer(:before,:field_adjoint)
    CUDA.@cuda threads=threads blocks=blocks unpack_kernel!(b.sr,b.kr,b.tr,b.wr,b.gr,b.cr,b.bars)
    CUDA.@cuda threads=threads blocks=blocks field_adjoint_kernel!(b.ur,b.sr,b.uj,b.barkr,b.ut,reshape(b.kr,n,6),reshape(b.tr,n,6),reshape(b.gr,n,6),reshape(b.cr,n,6),z.shape,z.h,z.inverse_h2,z.fd_order)
    observer===nothing || observer(:after,:field_adjoint)
    observer===nothing || observer(:before,:orbital_action)
    total_blocks = cld(length(z.x),threads)
    CUDA.@cuda threads=threads blocks=total_blocks weighted_kernel!(b.tx,b.ty,z.x,z.y,b.ut,b.tr,b.uj,b.wr,z.species,0)
    CUDA.@cuda threads=threads blocks=total_blocks action_kernel!(b.gx,b.gy,z.x,z.y,z.buffers.kx,z.buffers.ky,b.tx,b.ty,b.ur,b.ut,b.sr,b.tr,z.occupations,z.species,z.weight,z.shape,z.inverse_h2,z.fd_order)
    for mu in 1:3
        CUDA.@cuda threads=threads blocks=total_blocks weighted_kernel!(b.tx,b.ty,z.x,z.y,b.ut,b.tr,b.uj,b.wr,z.species,mu)
        CUDA.@cuda threads=threads blocks=total_blocks current_action_kernel!(b.gx,b.gy,b.dx,b.dy,b.tx,b.ty,b.uj,b.wr,z.occupations,z.species,z.weight,z.shape,z.h,mu,z.fd_order)
    end
    observer===nothing || observer(:after,:orbital_action)
    return nothing
end

function gpu_nuclear_action!(p,gc,sc,lc,manual_g,manual_s,manual_l,kinetic;threads=128,path=:B,observer=nothing)
    gpu_gradient_action!(p,gc,sc,manual_g,manual_s;threads,path,observer)
    observer===nothing || observer(:before,:local_and_kinetic_action)
    gpu_combined_gradient!(p.base,lc,manual_l,kinetic;threads,path)
    observer===nothing || observer(:after,:local_and_kinetic_action)
    observer===nothing || observer(:before,:nuclear_merge)
    if path == :B
        p.buffers.gx .+= p.base.buffers.gx_b
        p.buffers.gy .+= p.base.buffers.gy_b
    else
        p.buffers.gx .+= p.base.buffers.gx_c
        p.buffers.gy .+= p.base.buffers.gy_c
    end
    observer===nothing || observer(:after,:nuclear_merge)
    return nothing
end

end
