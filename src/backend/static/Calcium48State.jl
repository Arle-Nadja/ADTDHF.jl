module Calcium48State

using ..StaticHF: lowdin!
using ..ClosedShellStates: calcium40_state
export calcium48_state, CALCIUM48_GROUPS, f7half_solid_spinors

const CALCIUM48_GROUPS=(1:28,29:48)

# r^3 Y_3m, with the Condon--Shortley phase (NIST DLMF 14.30.1).
# Polynomial evaluation is regular at the origin and on the polar axis.
function solid_y3(m,x,y,z)
    abs(m)<=3 || error("Invalid l=3 magnetic quantum number")
    m<0 && return (-1)^(-m).*conj.(solid_y3(-m,x,y,z))
    m==0 && return sqrt(7/(16*pi)).*z.*(2 .*z.^2 .- 3 .*x.^2 .- 3 .*y.^2)
    m==1 && return -sqrt(21/(64*pi)).*(x.+im.*y).*(4 .*z.^2 .- x.^2 .- y.^2)
    m==2 && return sqrt(105/(32*pi)).*z.*(x.+im.*y).^2
    return -sqrt(35/(64*pi)).*(x.+im.*y).^3
end

"""Solid spinor harmonics for l=3, j=7/2, mj=-7/2:7/2.

The two components use m=mj-1/2 and mj+1/2, with coefficients
sqrt((j+mj)/(2j)) and sqrt((j-mj)/(2j)). No angular symmetry is
subsequently imposed on the self-consistent HF iteration.
"""
function f7half_solid_spinors(x,y,z)
    length(x)==length(y)==length(z) || error("Coordinate sizes differ")
    out=zeros(ComplexF64,length(x),2,8)
    for k in 0:7
        k>0 && (out[:,1,k+1].=sqrt(k/7).*solid_y3(k-4,x,y,z))
        k<7 && (out[:,2,k+1].=sqrt((7-k)/7).*solid_y3(k-3,x,y,z))
    end
    return out
end

"""48Ca initial guess: a 40Ca oscillator core plus eight neutron 1f7/2 spinors.

Every orbital has occupation one; neutron/proton blocks contain 28/20 columns.
This is a starting Slater determinant, not a claim of the final ground state.
"""
function calcium48_state(shape,h,width)
    core=calcium40_state(shape,h,width) # Also validates grid and oscillator scale.
    coords=[vec([((i[a]-1)-(shape[a]-1)/2)*h[a]/width for i in CartesianIndices(shape)]) for a in 1:3]
    f=f7half_solid_spinors(coords...)
    gaussian=exp.(-sum(c.^2 for c in coords)./2)
    f .*= reshape(gaussian,:,1,1)
    state=zeros(ComplexF64,prod(shape),2,48)
    state[:,:,1:20].=core[:,:,1:20]
    state[:,:,21:28].=f
    state[:,:,29:48].=core[:,:,21:40]
    lowdin!(reshape(state,2*prod(shape),48),CALCIUM48_GROUPS,prod(h);polish=true)
    return state
end

end
