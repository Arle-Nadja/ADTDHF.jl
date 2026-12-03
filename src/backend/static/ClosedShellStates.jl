module ClosedShellStates

using ..StaticHF: lowdin!
export calcium40_state, CALCIUM40_GROUPS

const CALCIUM40_GROUPS=(1:20,21:40)

"""Fill all Cartesian oscillator states nx+ny+nz <= 2, both spins/species.

This is an initial guess, not an imposed symmetry of the HF minimization.
The second-shell diagonal polynomial is H2(x/b)/4 = (x/b)^2 - 1/2;
constants cancel on species-wise Löwdin orthonormalization.
"""
function calcium40_state(shape,h,width)
    length(shape)==length(h)==3 && all(n->n isa Integer && n>=6,shape) || error("Invalid oscillator grid")
    all(v->isfinite(v)&&v>0,h) && isfinite(width) && width>0 || error("Invalid oscillator scale")
    coords=[vec([((i[a]-1)-(shape[a]-1)/2)*h[a]/width for i in CartesianIndices(shape)]) for a in 1:3]
    x,y,z=coords
    gaussian=exp.(-(x.^2+y.^2+z.^2)./2)
    polys=(ones(length(x)),x,y,z,x.^2 .- .5,y.^2 .- .5,z.^2 .- .5,x.*y,x.*z,y.*z)
    state=zeros(ComplexF64,prod(shape),2,40)
    for q in 0:1,m in 1:10,s in 1:2
        state[:,s,20*q+2*(m-1)+s].=polys[m].*gaussian
    end
    lowdin!(reshape(state,2*prod(shape),40),CALCIUM40_GROUPS,prod(h))
    return state
end

end
