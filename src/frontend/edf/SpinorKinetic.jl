module SpinorKinetic

using ..PeriodicFD3D: negative_laplacian4_3d_at
export spinor_kinetic_energy, spinor_kinetic_point_energy

@inline spinor_kinetic_point_energy(x,y,kx,ky,weight,occupation,coefficient) =
    weight*occupation*coefficient*(x*kx+y*ky)

# Positive standalone -L4, not a squared centered first derivative.
# Its local quadratic integrand is not used as the Skyrme tau density.
function spinor_kinetic_energy(x, y, shape, spacings, occupations, species, coefficients)
    points, orbitals = size(x,1), size(x,3)
    real_columns, imaginary_columns = reshape(x, points, 2*orbitals), reshape(y, points, 2*orbitals)
    inverse_spacing_squared = (inv(spacings[1]^2), inv(spacings[2]^2), inv(spacings[3]^2))
    weight = prod(spacings)
    value = zero(eltype(x))
    for k in 1:orbitals, s in 1:2, a in 1:points
        column = s + 2*(k-1)
        kx = negative_laplacian4_3d_at(real_columns, a, column, shape, inverse_spacing_squared)
        ky = negative_laplacian4_3d_at(imaginary_columns, a, column, shape, inverse_spacing_squared)
        @inbounds value += spinor_kinetic_point_energy(x[a,s,k],y[a,s,k],kx,ky,weight,occupations[k],coefficients[species[k]])
    end
    return value
end

end
