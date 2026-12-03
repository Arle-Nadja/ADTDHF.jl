module GPUCoulombFFT

using CUDA
using Enzyme
using LinearAlgebra
using ..IsolatedCoulomb: coulomb_point_energy, isolated_coulomb_kernel, truncated_coulomb_kernel
using ..GPUSpinorLocal
export padded_coulomb_kernel, gpu_coulomb_operator, gpu_coulomb_apply!,
    gpu_coulomb_density_workspace, gpu_coulomb_density!, gpu_coulomb_workspace,
    gpu_coulomb_gradient!, gpu_coulomb_workspace_bytes, gpu_selected_coulomb_kernel

# Precomputation only. The repeated energy/adjoint applications keep the same
# 2N zero-padded convolution and require no new package or FFT implementation.
function gpu_selected_coulomb_kernel(shape,h,method)
    method=="source_cell_average_1_over_r" && return isolated_coulomb_kernel(shape,h)
    method=="truncated_spectral_1_over_r" || error("Unknown Coulomb kernel: $method")
    function inverse(spectrum)
        work=CUDA.CuArray(spectrum)
        backward=CUDA.cuFFT.plan_bfft!(work,(1,2,3))
        mul!(work,backward,work)
        return Array(work)./length(work)
    end
    return truncated_coulomb_kernel(shape,h,inverse)
end

# Circular-convolution representation of the same finite free-space matrix.
# Kernel origin is index (1,1,1); do not fftshift or remove its DC component.
function padded_coulomb_kernel(kernel,shape,padded_shape)
    size(kernel) == shape || error("Coulomb kernel shape mismatch")
    length(padded_shape)==3 && all(i -> padded_shape[i] isa Integer && padded_shape[i] >= 2*shape[i]-1,1:3) ||
        error("Each padded dimension must be >= 2*n-1")
    result = zeros(ComplexF64,padded_shape)
    for index in CartesianIndices(result)
        offset = ntuple(i -> min(index[i]-1,padded_shape[i]-(index[i]-1)),3)
        if all(i -> offset[i] < shape[i],1:3)
            result[index] = kernel[offset[1]+1,offset[2]+1,offset[3]+1]
        end
    end
    return result
end

function gpu_coulomb_operator(shape,h,kernel;padded_shape=ntuple(i -> 2*shape[i],3))
    shape,padded_shape = Tuple(Int.(shape)),Tuple(Int.(padded_shape))
    spectrum = CUDA.CuArray(padded_coulomb_kernel(kernel,shape,padded_shape))
    work = CUDA.zeros(ComplexF64,padded_shape)
    # cuFFT/AbstractFFTs are reached through the already installed CUDA package.
    forward = CUDA.cuFFT.plan_fft!(work,(1,2,3))
    backward = CUDA.cuFFT.plan_bfft!(work,(1,2,3))
    mul!(spectrum,forward,spectrum)
    return (;shape,padded_shape,weight=prod(h),inverse_fft_size=inv(Float64(prod(padded_shape))),spectrum,work,forward,backward)
end

function embed_kernel!(work,rho,shape,padded_shape)
    index = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if index <= length(work)
        ix = mod(index-1,padded_shape[1])
        iy = mod(div(index-1,padded_shape[1]),padded_shape[2])
        iz = div(index-1,padded_shape[1]*padded_shape[2])
        if ix < shape[1] && iy < shape[2] && iz < shape[3]
            a = ix+shape[1]*iy+shape[1]*shape[2]*iz+1
            @inbounds work[index] = ComplexF64(rho[a],0.0)
        else
            @inbounds work[index] = zero(ComplexF64)
        end
    end
    return nothing
end

function spectrum_kernel!(work,spectrum,adjoint)
    index = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if index <= length(work)
        @inbounds work[index] *= adjoint ? conj(spectrum[index]) : spectrum[index]
    end
    return nothing
end

function crop_kernel!(output,work,shape,padded_shape,scale)
    a = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if a <= length(output)
        ix = mod(a-1,shape[1])
        iy = mod(div(a-1,shape[1]),shape[2])
        iz = div(a-1,shape[1]*shape[2])
        index = ix+padded_shape[1]*iy+padded_shape[1]*padded_shape[2]*iz+1
        @inbounds output[a] = scale*real(work[index])
    end
    return nothing
end

function gpu_coulomb_apply!(output,rho,p,e2;threads=128,adjoint=false)
    length(output)==length(rho)==prod(p.shape) || error("Coulomb density/output shape mismatch")
    CUDA.@cuda threads=threads blocks=cld(length(p.work),threads) embed_kernel!(p.work,rho,p.shape,p.padded_shape)
    mul!(p.work,p.forward,p.work)
    CUDA.@cuda threads=threads blocks=cld(length(p.work),threads) spectrum_kernel!(p.work,p.spectrum,adjoint)
    mul!(p.work,p.backward,p.work)
    scale = e2*p.weight*p.inverse_fft_size
    CUDA.@cuda threads=threads blocks=cld(length(output),threads) crop_kernel!(output,p.work,p.shape,p.padded_shape,scale)
    return nothing
end

function density_ad_kernel!(terms,barrho,barpotential,rho,potential,weight,c)
    a = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if a <= length(rho)
        @inbounds begin
            ds = Enzyme.autodiff_deferred(Enzyme.Reverse,Enzyme.Const(coulomb_point_energy),Enzyme.Active,
                Enzyme.Active(rho[a]),Enzyme.Active(potential[a]),Enzyme.Const(c))[1]
            barrho[a],barpotential[a] = ds[1],ds[2]
            terms[a] = weight*coulomb_point_energy(rho[a],potential[a],c)
        end
    end
    return nothing
end

function density_manual_kernel!(terms,field,rho,potential,weight,c)
    a = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if a <= length(rho)
        @inbounds begin
            exchange = c.exchange && rho[a] != 0 ? -c.e2*cbrt(3*rho[a]/pi) : 0.0
            direct = c.direct ? potential[a] : 0.0
            field[a] = direct+exchange
            terms[a] = weight*rho[a]*(direct/2+3*exchange/4)
        end
    end
    return nothing
end

function field_kernel!(field,barrho,back)
    a = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if a <= length(field)
        @inbounds field[a] = barrho[a]+back[a]
    end
    return nothing
end

function pullback_kernel!(gx,gy,x,y,n,species,field,weight)
    index = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if index <= length(x)
        a,k = mod(index-1,size(x,1))+1,div(index-1,2*size(x,1))+1
        @inbounds begin
            if species[k] == 2
                factor = 2*weight*n[k]*field[a]
                gx[index],gy[index] = factor*x[index],factor*y[index]
            else
                gx[index],gy[index] = 0.0,0.0
            end
        end
    end
    return nothing
end

function gpu_coulomb_density_workspace(shape)
    array() = CUDA.CuArray{Float64}(undef,prod(shape))
    return (;rho=array(),potential=array(),barrho=array(),barpotential=array(),back=array(),field=array(),terms=array())
end

function gpu_coulomb_density!(d,operator,c;path=:B,threads=128)
    if c.direct
        gpu_coulomb_apply!(d.potential,d.rho,operator,c.e2;threads)
    else
        fill!(d.potential,0.0)
    end
    blocks = cld(length(d.rho),threads)
    if path == :B
        CUDA.@cuda threads=threads blocks=blocks density_ad_kernel!(d.terms,d.barrho,d.barpotential,d.rho,d.potential,operator.weight,c)
        if c.direct
            gpu_coulomb_apply!(d.back,d.barpotential,operator,c.e2;threads,adjoint=true)
        else
            fill!(d.back,0.0)
        end
        CUDA.@cuda threads=threads blocks=blocks field_kernel!(d.field,d.barrho,d.back)
    elseif path == :C
        CUDA.@cuda threads=threads blocks=blocks density_manual_kernel!(d.terms,d.field,d.rho,d.potential,operator.weight,c)
    else
        error("Unknown Coulomb path: $path")
    end
    return nothing
end

function gpu_coulomb_workspace(state,config,kernel)
    base = gpu_spinor_workspace(state,config)
    operator = gpu_coulomb_operator(base.shape,base.h,kernel)
    density = gpu_coulomb_density_workspace(base.shape)
    return (;base,operator,density,gx=similar(base.x),gy=similar(base.y))
end

function gpu_coulomb_gradient!(p,c;path=:B,threads=128)
    gpu_spinor_densities!(p.base;threads)
    copyto!(p.density.rho,view(p.base.buffers.rho,:,2))
    gpu_coulomb_density!(p.density,p.operator,c;path,threads)
    CUDA.@cuda threads=threads blocks=cld(length(p.base.x),threads) pullback_kernel!(p.gx,p.gy,p.base.x,p.base.y,
        p.base.occupations,p.base.species,p.density.field,p.base.weight)
    return nothing
end


gpu_coulomb_workspace_bytes(p) = gpu_workspace_bytes(p.base)+sum(sizeof(eltype(a))*length(a) for a in
    (p.operator.work,p.operator.spectrum,p.gx,p.gy,values(p.density)...))

end
