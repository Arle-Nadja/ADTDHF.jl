module WholeADLaunch

using CUDA
using Enzyme
using LinearAlgebra: mul!
import Enzyme.EnzymeRules

export ad_launch!, fft_pair!, launch_rule_scope, replay_kernel,
       primal_kernel, set_owned_tape_release!, tape_release_stats

const launch_rule_scope = "generic CUDA launch: replay primal, Enzyme-generated device VJP; no EDF/density/stencil derivative formulas"

# Memory-lifetime declarations, NOT activity or derivative declarations.
# :borrow promises read-only contents until this call's reverse has completed.
# :scratch promises a fully overwritten output, with no read of its old value.
# :copy preserves pre-call values (including in-place operations). Unknown
# kernels/arguments retain the conservative :copy policy. Aliasing is forbidden.
struct ReplayKernel{F,Policy}
    kernel::F
end
# Host-only descriptor, deliberately NOT callable. Differentiating a variadic
# wrapper around mixed-activity device array arguments produced an Enzyme
# activity mismatch in the fused orbital regression. Strip this descriptor
# before either device launch; the device sees the original primal function.
@inline replay_kernel(f,::Val{P}) where {P} = ReplayKernel{typeof(f),P}(f)
primal_kernel(f) = f
primal_kernel(f::ReplayKernel) = f.kernel
snapshot_role(f,::Val) = Val(:copy)
snapshot_role(::ReplayKernel{F,P},::Val{I}) where {F,P,I} = Val(I<=length(P) ? P[I] : :copy)

# This boundary stops host AD from descending into CUDA compilation, allocation,
# and driver code. It does NOT provide the derivative of the launched function.
# Every numerical operation inside kernel is differentiated by Enzyme on device.
function ad_launch!(kernel::F, count::Int, threads::Int, args::Vararg{Any,N}) where {F,N}
    device_kernel = primal_kernel(kernel)
    CUDA.@cuda threads=threads blocks=cld(count,threads) device_kernel(args...)
    return nothing
end

function reverse_kernel!(kernel::F, args::Vararg{Any,N}) where {F,N}
    Enzyme.autodiff_deferred(Enzyme.Reverse, Enzyme.Const(kernel), Enzyme.Const, args...)
    return nothing
end

# Combined device reverse recomputes the primal. Preserve PRE-call arrays so that
# even an in-place primal (e.g. spectrum multiplication) can be replayed correctly.
# Explicit lifetime policies may borrow stable inputs or allocate scratch for
# complete overwrites. All shadows remain active Enzyme.Duplicated arguments.
# Contract: distinct array arguments may not alias; kernels have no barriers or
# shared-memory communication. Every primal output slot has a single thread
# owner. Read-only inputs may be shared across threads: Enzyme must generate the
# corresponding atomic reverse accumulations (checked across blocks remotely).
# Const arrays are read-only throughout the energy graph. This is deliberately
# narrower than a derivative rule for arbitrary CUDA programs.
snapshot(a::Enzyme.Const) = a.val
snapshot(a::Union{Enzyme.Duplicated,Enzyme.DuplicatedNoNeed}) = copy(a.val)
snapshot(a::Enzyme.Const,role::Val) = a.val
snapshot(a::Union{Enzyme.Duplicated,Enzyme.DuplicatedNoNeed},::Val{:copy}) = copy(a.val)
snapshot(a::Union{Enzyme.Duplicated,Enzyme.DuplicatedNoNeed},::Val{:borrow}) = a.val
snapshot(a::Union{Enzyme.Duplicated,Enzyme.DuplicatedNoNeed},::Val{:scratch}) = similar(a.val)
const owned_tape_release = Ref(false)
const tape_live_arrays = Ref(0)
const tape_allocated_arrays = Ref(0)
const tape_released_arrays = Ref(0)
function set_owned_tape_release!(enabled::Bool)
    tape_live_arrays[]==0 || error("Cannot change tape ownership policy with live owned arrays")
    owned_tape_release[]=enabled
    tape_allocated_arrays[]=0;tape_released_arrays[]=0
    nothing
end
tape_release_stats() = (;enabled=owned_tape_release[],live_arrays=tape_live_arrays[],
    allocated_arrays=tape_allocated_arrays[],released_arrays=tape_released_arrays[])
owns_snapshot(a::Enzyme.Const,::Val) = false
owns_snapshot(a::Union{Enzyme.Duplicated,Enzyme.DuplicatedNoNeed},::Val{:borrow}) = false
owns_snapshot(a::Union{Enzyme.Duplicated,Enzyme.DuplicatedNoNeed},::Union{Val{:copy},Val{:scratch}}) = true
function snapshot_arguments(kernel,args::NTuple{N,Any}) where {N}
    saved=ntuple(i->snapshot(args[i],snapshot_role(kernel,Val(i))),Val(N))
    if owned_tape_release[]
        count=sum(ntuple(i->Int(owns_snapshot(args[i],snapshot_role(kernel,Val(i)))),Val(N)))
        tape_live_arrays[]+=count;tape_allocated_arrays[]+=count
    end
    saved
end

# Host-only lifetime operation, never a derivative formula. Only our fresh
# copy/scratch CuArrays are owned; original primals, shadows, Const and borrowed
# buffers are never freed. CUDA enqueues freeing after the last use on the same
# stream. This opt-in mode requires one reverse per tape, no concurrent AD calls.
function release_snapshots!(kernel,args::NTuple{N,Any},saved) where {N}
    owned_tape_release[] || return nothing
    ntuple(Val(N)) do i
        if owns_snapshot(args[i],snapshot_role(kernel,Val(i)))
            saved[i]===args[i].val && error("Refusing to free a borrowed primal")
            CUDA.unsafe_free!(saved[i])
            tape_live_arrays[]-=1;tape_released_arrays[]+=1
        end
        nothing
    end
    nothing
end

replay(a::Enzyme.Const, saved) = Enzyme.Const(saved)
replay(a::Union{Enzyme.Duplicated,Enzyme.DuplicatedNoNeed}, saved) =
    Enzyme.Duplicated(saved,a.dval)

function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfigWidth{1},
        f::Enzyme.Const{typeof(ad_launch!)}, ::Type{<:Enzyme.Const},
        kernel::Enzyme.Const, count::Enzyme.Const, threads::Enzyme.Const,
        args::Vararg{Enzyme.Annotation,N}) where {N}
    saved = snapshot_arguments(kernel.val,args)
    ad_launch!(kernel.val,count.val,threads.val,map(a->a.val,args)...)
    return EnzymeRules.AugmentedReturn(nothing,nothing,saved)
end

function EnzymeRules.reverse(config::EnzymeRules.RevConfigWidth{1},
        f::Enzyme.Const{typeof(ad_launch!)}, ::Type{<:Enzyme.Const}, saved,
        kernel::Enzyme.Const, count::Enzyme.Const, threads::Enzyme.Const,
        args::Vararg{Enzyme.Annotation,N}) where {N}
    differentiated = map(replay,args,saved)
    device_kernel = primal_kernel(kernel.val)
    CUDA.@cuda threads=threads.val blocks=cld(count.val,threads.val) reverse_kernel!(device_kernel,differentiated...)
    release_snapshots!(kernel.val,args,saved)
    # Enzyme checks the INFERRED return type, including its exact arity.
    # Julia's integer ntuple path widens to Tuple{Vararg{Nothing}} for the
    # 19-argument energy launch. N is already a method type parameter: keep
    # N+3 in the type domain, rather than relying on constant propagation.
    return ntuple(_->nothing,Val(N+3))
end

# The only mathematical custom rule is the GENERIC complex-to-complex FFT.
# With real-coordinate shadows, fft's real adjoint is unnormalized bfft, and
# bfft's adjoint is fft. Physical/grid normalization stays in the primal graph.
# No Coulomb/density/Skyrme derivative is registered here or anywhere in path A.
function fft_pair!(z, plans, ::Val{:forward})
    mul!(z,plans.forward,z)
    return nothing
end
function fft_pair!(z, plans, ::Val{:backward})
    mul!(z,plans.backward,z)
    return nothing
end
opposite(::Val{:forward}) = Val(:backward)
opposite(::Val{:backward}) = Val(:forward)

function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfigWidth{1},
        f::Enzyme.Const{typeof(fft_pair!)}, ::Type{<:Enzyme.Const},
        z::Enzyme.Duplicated, plans::Enzyme.Const, direction::Enzyme.Const)
    fft_pair!(z.val,plans.val,direction.val)
    # Linear transform: its reverse does not need the overwritten primal.
    return EnzymeRules.AugmentedReturn(nothing,nothing,nothing)
end
function EnzymeRules.reverse(config::EnzymeRules.RevConfigWidth{1},
        f::Enzyme.Const{typeof(fft_pair!)}, ::Type{<:Enzyme.Const}, tape,
        z::Enzyme.Duplicated, plans::Enzyme.Const, direction::Enzyme.Const)
    fft_pair!(z.dval,plans.val,opposite(direction.val))
    return (nothing,nothing,nothing)
end

end
