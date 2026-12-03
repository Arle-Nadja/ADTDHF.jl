module GPUStaticHF

using CUDA, LinearAlgebra
using ..StaticHF
using ..PeriodicFourier3D: fourier_preconditioner
using ..GPUFullEDF
using ..GPUCoulombFFT: gpu_selected_coulomb_kernel
export gpu_hf_problem, gpu_hf_energy!, gpu_hf_action!, gpu_hf_precondition!

function gpu_hf_problem(state,config,c,shift;allocate_structured_edf=true)
    all(==(1.0),config["occupations"]) || error("Static solver currently requires unit occupations")
    shape,h=Tuple(config["grid_shape"]),Tuple(config["spacings_fm"])
    kernel=gpu_selected_coulomb_kernel(shape,h,get(config,"coulomb_kernel","source_cell_average_1_over_r"))
    edf=allocate_structured_edf ? gpu_full_workspace(state,config,kernel;local_component=get(c,:local_term,nothing)!==nothing) : nothing
    x=reshape(CUDA.CuArray(state),2*prod(shape),size(state,3))
    work=CUDA.zeros(ComplexF64,shape...,2,size(state,3))
    forward=CUDA.cuFFT.plan_fft!(work,(1,2,3))
    backward=CUDA.cuFFT.plan_bfft!(work,(1,2,3))
    kappa=[c.kinetic[q] for q in config["species"]]
    host_symbol=get(config,"spatial_derivative","finite_difference")=="fourier" ?
        fourier_preconditioner(shape,h,kappa,shift) :
        fd_kinetic_symbol(shape,h,kappa,shift;order=get(config,"finite_difference_order",4))
    symbol=CUDA.CuArray(reshape(host_symbol,shape...,1,size(state,3)))
    return (;edf,x,c,shape,h,weight=prod(h),threads=config["cuda_threads"],work,forward,backward,symbol,coulomb_kernel=kernel)
end

function input!(p,x)
    z=reshape(x,size(p.edf.nuclear.base.x))
    p.edf.nuclear.base.x .= real.(z)
    p.edf.nuclear.base.y .= imag.(z)
end

function gpu_hf_energy!(p,x)
    input!(p,x)
    return gpu_full_energy!(p.edf,p.c;threads=p.threads)
end

function gpu_hf_action!(out,p,x;path=:B)
    input!(p,x)
    gpu_full_gradient!(p.edf,p.c;path,threads=p.threads)
    reshape(out,size(p.edf.gx)) .= complex.(p.edf.gx,p.edf.gy)./(2*p.weight)
    return nothing
end

function gpu_hf_precondition!(out,p,r)
    copyto!(p.work,reshape(r,size(p.work)))
    mul!(p.work,p.forward,p.work)
    p.work .*= p.symbol
    mul!(p.work,p.backward,p.work)
    out .= reshape(p.work,size(out))./prod(p.shape)
    return nothing
end

end
