module CPUFFT
using Libdl,LinearAlgebra
export plan_fft!,plan_bfft!,library_info
const LIBRARY=Ref{Any}(nothing)

function library()
    if LIBRARY[]===nothing
        requested=get(ENV,"ADTDHF_FFTW_LIBRARY","")
        path=isempty(requested) ? Libdl.find_library(["libfftw3.so.3","libfftw3","libfftw3-3.dll","fftw3"]) : requested
        isempty(path) && error("Existing FFTW library not found; set ADTDHF_FFTW_LIBRARY to its path. No package will be installed.")
        handle=Libdl.dlopen(path)
        LIBRARY[]=(;path=Libdl.dlpath(handle),handle)
    end
    LIBRARY[]
end

function library_info()
    lib=library()
    (;path=lib.path,version=unsafe_string(Ptr{UInt8}(Libdl.dlsym(lib.handle,:fftw_version))),
      fft_threads=1,planner="FFTW_ESTIMATE | FFTW_UNALIGNED",normalization="unnormalized forward/backward")
end

mutable struct Plan
    pointer::Ptr{Cvoid}
    shape::NTuple{3,Int}
    owner::Array{ComplexF64,3}
end

function plan(a::Array{ComplexF64,3},axes,sign)
    Tuple(axes)==(1,2,3) || error("CPU FFT supports all three spatial axes")
    lib=library();nx,ny,nz=size(a)
    # FFTW C order is reversed relative to Julia's x-fastest column-major arrays.
    ptr=ccall(Libdl.dlsym(lib.handle,:fftw_plan_dft_3d),Ptr{Cvoid},
        (Cint,Cint,Cint,Ptr{ComplexF64},Ptr{ComplexF64},Cint,Cuint),nz,ny,nx,a,a,sign,66)
    ptr==C_NULL && error("FFTW plan failed")
    result=Plan(ptr,size(a),a)
    finalizer(result) do p
        if p.pointer != C_NULL
            ccall(Libdl.dlsym(lib.handle,:fftw_destroy_plan),Cvoid,(Ptr{Cvoid},),p.pointer)
            p.pointer=C_NULL
        end
    end
    result
end
plan_fft!(a,axes)=plan(a,axes,-1)
plan_bfft!(a,axes)=plan(a,axes,1)

function LinearAlgebra.mul!(out::Array{ComplexF64,3},p::Plan,input::Array{ComplexF64,3})
    size(out)==size(input)==p.shape || error("FFTW shape changed")
    out===input || error("CPU FFT interface is in-place")
    p.pointer!=C_NULL || error("Closed FFTW plan")
    lib=library()
    GC.@preserve out input p ccall(Libdl.dlsym(lib.handle,:fftw_execute_dft),Cvoid,
        (Ptr{Cvoid},Ptr{ComplexF64},Ptr{ComplexF64}),p.pointer,input,out)
    out
end
end
