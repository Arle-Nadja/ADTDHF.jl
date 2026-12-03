module GPURealTime

using CUDA
using ..RealTime: rk4_workspace
using ..SpinorRealTime: validate_spinor_metric, spinor_rhs_from_gradient!
using ..GPUFullEDF
export gpu_tdhf_problem, gpu_tdhf_rhs!, gpu_tdhf_energy!, gpu_tdhf_action!

function gpu_tdhf_problem(state,config,c,kernel)
    w,hbar=prod(config["spacings_fm"]),config["hbar_c_mev_fm"]
    n=Float64.(config["occupations"])
    validate_spinor_metric(size(state),w,n,hbar)
    edf=gpu_full_workspace(state,config,kernel;local_component=get(c,:local_term,nothing)!==nothing)
    # Keep the evolved state separate from the EDF input buffers: otherwise
    # copying an intermediate RK stage would overwrite the beginning of step.
    x,y=copy(edf.nuclear.base.x),copy(edf.nuclear.base.y)
    return (;x,y,edf,c,weight=w,hbar,n=CUDA.CuArray(n),threads=config["cuda_threads"],work=rk4_workspace(x,y))
end

function input!(p,x,y)
    copyto!(p.edf.nuclear.base.x,x);copyto!(p.edf.nuclear.base.y,y)
    return nothing
end

function gpu_tdhf_rhs!(dx,dy,x,y,p;path=:B,observer=nothing)
    observer===nothing || observer(:before,:input_copy)
    input!(p,x,y)
    observer===nothing || observer(:after,:input_copy)
    gpu_full_gradient!(p.edf,p.c;path,threads=p.threads,observer)
    observer===nothing || observer(:before,:metric_conversion)
    spinor_rhs_from_gradient!(dx,dy,p.edf.gx,p.edf.gy,p.weight,p.n,p.hbar)
    observer===nothing || observer(:after,:metric_conversion)
    return nothing
end

function gpu_tdhf_energy!(p,x=p.x,y=p.y)
    input!(p,x,y)
    return gpu_full_energy!(p.edf,p.c;threads=p.threads)
end

function gpu_tdhf_action!(out,p;path=:B)
    input!(p,p.x,p.y)
    gpu_full_gradient!(p.edf,p.c;path,threads=p.threads)
    out .= complex.(p.edf.gx,p.edf.gy)./(2*p.weight.*reshape(p.n,1,1,:))
    return nothing
end

end
