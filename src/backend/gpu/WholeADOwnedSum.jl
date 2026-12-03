module WholeADOwnedSum

using CUDA, Enzyme
using ..WholeADOwnedMap: load_seed, weighted_map_value
import ..WholeADOwnedMap: owned_map_reverse!, reverse_work_items, finish_owned_reverse!

export checked_owned_sum, deferred_owned_sum, initializes_owned_inputs

# Generic additive PRIMAL map of disjoint members. This type constructs the
# forward sum itself; it does not assert separability of an arbitrary callback.
# Every member formula and its scalar VJP are still generated/differentiated by
# Enzyme. Only memory ownership and the adjoint of the sum are structural.
struct OwnedSum{Width,Members,F,Initialize}
    member_map::F
end
slot_tuple(::Val{Slots}) where {Slots}=Slots

function checked_owned_sum(member_map,layout,::Val{Width},::Val{Members}) where {Width,Members}
    Width>0 && Members in (2,4) || error("Owned sum supports positive member width and two/four members")
    slots=slot_tuple(layout.slots)
    length(slots)==Width*Members || error("Owned sum slot count mismatch")
    all(slots[j]==slots[mod1(j,Width)] for j in eachindex(slots)) || error("Owned sum needs a repeated member array pattern")
    size(layout.parameters,1)==Members && layout.parameters_count===Val(Members) || error("Owned sum needs one fixed parameter per member")
    size(layout.offsets)==(Width*Members,layout.groups) || error("Owned sum offset shape mismatch")
    OwnedSum{Width,Members,typeof(member_map),false}(member_map)
end

# Explicit deferred-initialization contract, NOT a general accumulating VJP:
# the caller owns fresh gradient outputs, and this map must be their FIRST
# reverse writer. Complete/disjoint coverage makes 0 + VJP equivalent to a
# separate zero fill followed by +=, even with poisoned old buffer contents.
# The ordinary checked_owned_sum keeps accumulating nonzero incoming adjoints.
initializes_owned_inputs(map)=false
initializes_owned_inputs(::OwnedSum{W,M,F,I}) where {W,M,F,I}=I
function deferred_owned_sum(map::OwnedSum{W,M,F,false},layout) where {W,M,F}
    layout.complete_coverage===Val(true) || error("Deferred initialization needs complete owned input coverage")
    OwnedSum{W,M,F,true}(map.member_map)
end

@inline function sum_member(map::OwnedSum{W},values,parameters,::Val{M}) where {W,M}
    member_values=ntuple(j->values[W*(M-1)+j],Val(W))
    map.member_map(member_values,(parameters[M],))
end
@inline function (map::OwnedSum{W,M})(values,parameters) where {W,M}
    v1=sum_member(map,values,parameters,Val(1));v2=sum_member(map,values,parameters,Val(2))
    pair=map_pair(v1,v2)
    if M==4
        v3=sum_member(map,values,parameters,Val(3));v4=sum_member(map,values,parameters,Val(4))
        return map_pair(pair,map_pair(v3,v4))
    end
    pair
end
@inline map_pair(a::NTuple{N,T},b::NTuple{N,T}) where {N,T}=ntuple(j->a[j]+b[j],Val(N))

# Literal array fields, dynamic member row. The checked layout guarantees that
# all members repeat the same array-slot pattern and own distinct destinations.
@generated function load_member(inputs,offsets,point,group,member,::Val{Slots},::Val{W}) where {Slots,W}
    reads=Any[]
    for j in 1:W
        array=Slots[j];base=gensym(:base)
        push!(reads,quote
            $base=@inbounds offsets[(member-1)*$W+$j,group]
            $base<0 ? 0.0 : (@inbounds getfield(inputs,$array)[$base+point])
        end)
    end
    Expr(:block,Expr(:meta,:inline),Expr(:tuple,reads...))
end
@generated function add_member!(shadows,gradient,offsets,point,group,member,::Val{Slots},::Val{W},::Val{Initialize}) where {Slots,W,Initialize}
    writes=Any[]
    for j in 1:W
        array=Slots[j];base=gensym(:base)
        update=Initialize ? :(@inbounds getfield(shadows,$array)[$base+point]=0.0+getfield(gradient,$j)) :
            :(@inbounds getfield(shadows,$array)[$base+point]+=getfield(gradient,$j))
        push!(writes,quote
            $base=@inbounds offsets[(member-1)*$W+$j,group]
            if $base>=0
                $update
            end
        end)
    end
    Expr(:block,Expr(:meta,:inline),writes...,:(nothing))
end

reverse_work_items(::OwnedSum{W,M},layout) where {W,M}=layout.points*layout.groups*M
function owned_map_reverse!(map::OwnedSum{W,M,F,Initialize},seed,inputs,shadows,layout) where {W,M,F,Initialize}
    i=(CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if i<=layout.points*layout.groups*M
        point=mod(i-1,layout.points)+1
        column=div(i-1,layout.points)
        member=mod(column,M)+1;group=div(column,M)+1
        values=load_member(inputs,layout.offsets,point,group,member,layout.slots,Val(W))
        parameter=@inbounds layout.parameters[member,group]
        parameters=(parameter,)
        count=layout.points*layout.groups
        sensitivity=load_seed(seed,point+layout.points*(group-1),count,layout.outputs)
        derivatives=Enzyme.autodiff_deferred(Enzyme.Reverse,Enzyme.Const(weighted_map_value),Enzyme.Active,
            Enzyme.Active(values),Enzyme.Const(map.member_map),Enzyme.Const(parameters),Enzyme.Const(sensitivity))
        add_member!(shadows,derivatives[1][1],layout.offsets,point,group,member,layout.slots,Val(W),Val(Initialize))
        # Other members still read the same seed: NEVER clear it in this kernel.
    end
    nothing
end

function finish_owned_reverse!(::OwnedSum,seed)
    # CUDA launches/fills on this task's stream execute in order. This separate
    # clear follows ALL seed readers. Include its cost inside the RHS/profile.
    fill!(seed,0.0)
    nothing
end

end
