module PeriodicFD3D

export negative_laplacian4_3d_at, negative_laplacian4_3d!, negative_laplacian_3d_at,
       negative_laplacian_3d!, checked_fd_order

function checked_fd_order(order)
    order isa Integer && order in (4,6,8) || error("Finite-difference order must be 4, 6 or 8")
    return Val(Int(order))
end

@inline laplacian_weights(::Val{6}) = (3/2,-3/20,1/90)
@inline laplacian_weights(::Val{8}) = (8/5,-1/5,8/315,-1/560)

# Columns are orbitals. The first index flattens (x,y,z), with x fastest.
# Uniform spacing within each axis, periodic boundaries, W=dx*dy*dz*I.
@inline function axis_stencil_at(u, a, orbital, coordinate, points, stride)
    am1 = a + (mod(coordinate - 1, points) - coordinate) * stride
    ap1 = a + (mod(coordinate + 1, points) - coordinate) * stride
    am2 = a + (mod(coordinate - 2, points) - coordinate) * stride
    ap2 = a + (mod(coordinate + 2, points) - coordinate) * stride
    @inbounds value = 30*u[a, orbital] - 16*(u[am1, orbital] + u[ap1, orbital]) + u[am2, orbital] + u[ap2, orbital]
    return value / 12
end

@inline function negative_laplacian4_3d_at(u, a, orbital, shape, inverse_spacing_squared)
    nx, ny, nz = shape
    ix = mod(a - 1, nx)
    iy = mod(div(a - 1, nx), ny)
    iz = div(a - 1, nx*ny)
    return axis_stencil_at(u, a, orbital, ix, nx, 1) * inverse_spacing_squared[1] +
           axis_stencil_at(u, a, orbital, iy, ny, nx) * inverse_spacing_squared[2] +
           axis_stencil_at(u, a, orbital, iz, nz, nx*ny) * inverse_spacing_squared[3]
end

function negative_laplacian4_3d!(output, input, shape, spacings)
    inverse_spacing_squared = (inv(spacings[1]^2), inv(spacings[2]^2), inv(spacings[3]^2))
    for orbital in axes(input, 2), a in axes(input, 1)
        @inbounds output[a, orbital] = negative_laplacian4_3d_at(input, a, orbital, shape, inverse_spacing_squared)
    end
    return nothing
end

# Keep the existing fourth-order arithmetic, including its rounding behavior.
@inline negative_laplacian_3d_at(u,a,column,shape,inverse_h2,::Val{4}) =
    negative_laplacian4_3d_at(u,a,column,shape,inverse_h2)

@inline function negative_laplacian_3d_at(u,a,column,shape,inverse_h2,order::Val)
    weights = laplacian_weights(order)
    value = zero(eltype(u))
    @inbounds for axis in 1:3
        stride = axis == 1 ? 1 : (axis == 2 ? shape[1] : shape[1]*shape[2])
        points = shape[axis]
        coordinate = mod(div(a-1,stride),points)
        part = zero(eltype(u))
        for distance in eachindex(weights)
            minus = a+(mod(coordinate-distance,points)-coordinate)*stride
            plus = a+(mod(coordinate+distance,points)-coordinate)*stride
            part += weights[distance]*(2*u[a,column]-u[minus,column]-u[plus,column])
        end
        value += part*inverse_h2[axis]
    end
    return value
end

function negative_laplacian_3d!(output,input,shape,spacings,order::Val)
    inverse_h2 = ntuple(i -> inv(spacings[i]^2),3)
    for column in axes(input,2),a in axes(input,1)
        @inbounds output[a,column] = negative_laplacian_3d_at(input,a,column,shape,inverse_h2,order)
    end
    return nothing
end

end
