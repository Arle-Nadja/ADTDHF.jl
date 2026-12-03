module WholeADOwnedMap

using CUDA, Enzyme
import Enzyme.EnzymeRules

export owned_map!, checked_owned_layout, owned_map_forward!, owned_map_reverse!

# Generic disjoint gather/map primitive, not a physical derivative rule.
# A group owns one contiguous point column for each input slot. No two slots
# may name the same input column; no arrays may alias. Input values must remain
# read-only until reverse completes. Calls use one stream with no concurrent AD.
# Parameters/offsets are constant metadata; every gathered scalar is Active.
function checked_owned_layout(out,inputs,offsets::Matrix{Int},parameters::Matrix{Float64},
        ::Val{Slots};inline_calls::Bool=false) where {Slots}
    ndims(out)==3 && eltype(out)==Float64 || error("Owned map requires a real point/group/component output")
    points,groups,outputs=size(out)
    points>0 && groups>0 && outputs>0 || error("Empty owned map")
    size(offsets)==(length(Slots),groups) && size(parameters,2)==groups || error("Owned map metadata shape")
    all(a->a isa CUDA.CuArray && eltype(a)==Float64,(out,inputs...)) || error("Dense Float64 device arrays required")
    ranges=[(UInt(pointer(a)),UInt(pointer(a))+sizeof(eltype(a))*length(a)) for a in (out,inputs...)]
    for i in eachindex(ranges),j in 1:i-1
        max(ranges[i][1],ranges[j][1])<min(ranges[i][2],ranges[j][2]) && error("Owned map arrays alias")
    end
    owners=Set{Tuple{Int,Int}}()
    for group in 1:groups,slot in eachindex(Slots)
        array=Slots[slot];base=offsets[slot,group]
        1<=array<=length(inputs) || error("Invalid input slot")
        base==-1 && continue # Absent column: scalar zero, no gradient destination.
        base>=0 && base%points==0 && base+points<=length(inputs[array]) || error("Invalid owned column")
        key=(array,base)
        key in owners && error("Input column is shared across owned map slots")
        push!(owners,key)
    end
    all(isfinite,parameters) || error("Invalid owned map parameters")
    # Disjoint in-range point columns cover every input element iff this count
    # equals the total input size. Used only by the opt-in first-write reset.
    complete_coverage=Val(length(owners)*points==sum(length,inputs))
    (;points,groups,slots=Val(Slots),outputs=Val(outputs),parameters_count=Val(size(parameters,1)),inline_calls=Val(inline_calls),complete_coverage,
        offsets=CUDA.CuArray(offsets),parameters=CUDA.CuArray(parameters))
end

@generated function load_owned_slots(inputs,offsets,point,group,::Val{Slots}) where {Slots}
    # Expand the memory layout, not a physical derivative. In particular, the
    # heterogeneous 2D/3D array tuple must use literal field indices. ntuple's
    # closure did not preserve this for the 40-slot reverse on Julia 1.13.2.
    reads=Any[]
    for (slot,array) in enumerate(Slots)
        base=gensym(:base)
        push!(reads,quote
            $base=@inbounds offsets[$slot,group]
            $base<0 ? 0.0 : (@inbounds getfield(inputs,$array)[$base+point])
        end)
    end
    Expr(:tuple,reads...)
end
@inline load_parameters(layout,group,::Val{N}) where {N} =
    ntuple(j->(@inbounds layout.parameters[j,group]),Val(N))
@inline load_seed(seed,i,count,::Val{N}) where {N} =
    ntuple(j->(@inbounds seed[i+(j-1)*count]),Val(N))
@generated function store_outputs!(out,i,count,value::NTuple{N,T},::Val{N}) where {N,T}
    writes=Any[]
    for j in 1:N
        push!(writes,:(@inbounds out[i+$(j-1)*count]=getfield(value,$j)))
    end
    Expr(:block,writes...,:(nothing))
end
@inline function clear_seed!(seed,i,count,::Val{N}) where {N}
    ntuple(Val(N)) do j
        @inbounds seed[i+(j-1)*count]=0.0
        nothing
    end
    nothing
end
@generated function add_owned_slots!(shadows,gradient,offsets,point,group,::Val{Slots}) where {Slots}
    writes=Any[]
    for (slot,array) in enumerate(Slots)
        base=gensym(:base)
        push!(writes,quote
            $base=@inbounds offsets[$slot,group]
            if $base>=0
                # Ordinary += requires the checked exclusive column ownership.
                # Both field indices are literals in the emitted device code.
                @inbounds getfield(shadows,$array)[$base+point]+=getfield(gradient,$slot)
            end
        end)
    end
    Expr(:block,writes...,:(nothing))
end

# This scalar seed contraction is the generic VJP interface. Enzyme generates
# every derivative of map_function; no model-specific adjoint enters this file.
@inline function weighted_map_value(values,map_function::F,parameters,seed::NTuple{N,T}) where {F,N,T}
    output=map_function(values,parameters)
    sum(ntuple(j->output[j]*seed[j],Val(N)))
end

function owned_map_forward!(map_function::F,out,inputs,layout) where {F}
    i=(CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    count=layout.points*layout.groups
    if i<=count
        point,group=mod(i-1,layout.points)+1,div(i-1,layout.points)+1
        values=load_owned_slots(inputs,layout.offsets,point,group,layout.slots)
        parameters=load_parameters(layout,group,layout.parameters_count)
        store_outputs!(out,i,count,map_function(values,parameters),layout.outputs)
    end
    nothing
end
function owned_map_reverse!(map_function::F,seed,inputs,shadows,layout) where {F}
    i=(CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    count=layout.points*layout.groups
    if i<=count
        point,group=mod(i-1,layout.points)+1,div(i-1,layout.points)+1
        values=load_owned_slots(inputs,layout.offsets,point,group,layout.slots)
        parameters=load_parameters(layout,group,layout.parameters_count)
        sensitivity=load_seed(seed,i,count,layout.outputs)
        derivatives=Enzyme.autodiff_deferred(Enzyme.Reverse,Enzyme.Const(weighted_map_value),Enzyme.Active,
            Enzyme.Active(values),Enzyme.Const(map_function),Enzyme.Const(parameters),Enzyme.Const(sensitivity))
        add_owned_slots!(shadows,derivatives[1][1],layout.offsets,point,group,layout.slots)
        clear_seed!(seed,i,count,layout.outputs)
    end
    nothing
end

function owned_map!(map_function::F,out,inputs,layout,threads) where {F}
    # Host compiler policy only. Keep the scalar map, AD activity and ownership
    # contract identical; do not relax floating-point semantics or cap registers.
    inline_calls=layout.inline_calls===Val(true)
    CUDA.@cuda always_inline=inline_calls threads=threads blocks=cld(layout.points*layout.groups,threads) owned_map_forward!(map_function,out,inputs,layout)
    nothing
end
# Generic launch hooks. The ordinary map consumes its own output seeds; an
# additive member specialization may share read-only seeds and clear them only
# after every member's reverse kernel has completed on the same stream.
reverse_work_items(map_function,layout)=layout.points*layout.groups
finish_owned_reverse!(map_function,seed)=nothing
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfigWidth{1},
        f::Enzyme.Const{typeof(owned_map!)},::Type{<:Enzyme.Const},map_function::Enzyme.Const,
        out::Union{Enzyme.Duplicated,Enzyme.DuplicatedNoNeed},
        inputs::Union{Enzyme.Duplicated,Enzyme.DuplicatedNoNeed},layout::Enzyme.Const,threads::Enzyme.Const)
    owned_map!(map_function.val,out.val,inputs.val,layout.val,threads.val)
    # All input primals are borrowed and stable. No output primal is needed by
    # the generated scalar VJP. No fresh scratch/copy or device tape is retained.
    EnzymeRules.AugmentedReturn(nothing,nothing,nothing)
end
function EnzymeRules.reverse(config::EnzymeRules.RevConfigWidth{1},
        f::Enzyme.Const{typeof(owned_map!)},::Type{<:Enzyme.Const},tape,map_function::Enzyme.Const,
        out::Union{Enzyme.Duplicated,Enzyme.DuplicatedNoNeed},
        inputs::Union{Enzyme.Duplicated,Enzyme.DuplicatedNoNeed},layout::Enzyme.Const,threads::Enzyme.Const)
    count=reverse_work_items(map_function.val,layout.val)
    inline_calls=layout.val.inline_calls===Val(true)
    CUDA.@cuda always_inline=inline_calls threads=threads.val blocks=cld(count,threads.val) owned_map_reverse!(
        map_function.val,out.dval,inputs.val,inputs.dval,layout.val)
    finish_owned_reverse!(map_function.val,out.dval)
    (nothing,nothing,nothing,nothing,nothing)
end

end
