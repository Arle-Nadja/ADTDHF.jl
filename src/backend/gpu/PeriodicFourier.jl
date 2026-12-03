module GPUPeriodicFourier

using CUDA, LinearAlgebra
using ..PeriodicFourier3D
export gpu_fourier_symbols, gpu_fourier_workspace, gpu_fourier_apply!, gpu_fourier_pair!,
    gpu_fourier_symbol_bytes

function gpu_fourier_symbols(shape,h)
    s=fourier_symbols(shape,h)
    return (;k2=CUDA.CuArray(s.k2),first=map(CUDA.CuArray,s.first))
end

function gpu_fourier_workspace(shape,columns,symbols)
    columns isa Integer && columns>0 || error("Positive Fourier batch size required")
    work=CUDA.zeros(ComplexF64,shape...,columns)
    forward=CUDA.cuFFT.plan_fft!(work,(1,2,3))
    backward=CUDA.cuFFT.plan_bfft!(work,(1,2,3))
    return (;shape,columns,symbols,work,forward,backward,normalization=prod(shape))
end

function transform!(p,mu,adjoint)
    0<=mu<=3 || error("Fourier operator must be K (0) or D (1:3)")
    mul!(p.work,p.forward,p.work)
    if mu==0
        p.work .*= p.symbols.k2
    else
        p.work .*= (adjoint ? -im : im).*p.symbols.first[mu]
    end
    mul!(p.work,p.backward,p.work)
    return nothing
end

"""Overwrite output, allowing input/output aliasing. All FFT batches are filled."""
function gpu_fourier_apply!(out,input,p,mu;adjoint=false)
    length(out)==length(input)==length(p.work) || error("Fourier batch shape mismatch")
    p.work .= reshape(input,size(p.work))
    transform!(p,mu,adjoint)
    if eltype(out)<:Real
        out .= real.(reshape(p.work,size(out)))./p.normalization
    else
        out .= reshape(p.work,size(out))./p.normalization
    end
    return nothing
end

"""Apply the real K/D operator to x and y together with one complex FFT."""
function gpu_fourier_pair!(outx,outy,x,y,p,mu;adjoint=false)
    length(outx)==length(outy)==length(x)==length(y)==length(p.work) || error("Fourier batch shape mismatch")
    p.work .= complex.(reshape(x,size(p.work)),reshape(y,size(p.work)))
    transform!(p,mu,adjoint)
    outx .= real.(reshape(p.work,size(outx)))./p.normalization
    outy .= imag.(reshape(p.work,size(outy)))./p.normalization
    return nothing
end

gpu_fourier_symbol_bytes(s)=sum(sizeof(eltype(a))*length(a) for a in (s.k2,s.first...))

end
