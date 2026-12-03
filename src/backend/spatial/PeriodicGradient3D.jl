module PeriodicGradient3D

export derivative4_3d_at, derivative4_3d!, derivative4_adjoint_3d!
export derivative_3d_at, derivative_3d!, derivative_adjoint_3d!

@inline derivative_weights(::Val{6}) = (3/4,-3/20,1/60)
@inline derivative_weights(::Val{8}) = (4/5,-1/5,4/105,-1/280)

# Skew-adjoint centered fourth-order first derivative, on the same x-fastest grid.
@inline function derivative4_3d_at(u,a,column,shape,spacings,axis)
    nx,ny,nz = shape
    stride = axis == 1 ? 1 : (axis == 2 ? nx : nx*ny)
    points = shape[axis]
    coordinate = mod(div(a-1,stride),points)
    am1 = a+(mod(coordinate-1,points)-coordinate)*stride
    ap1 = a+(mod(coordinate+1,points)-coordinate)*stride
    am2 = a+(mod(coordinate-2,points)-coordinate)*stride
    ap2 = a+(mod(coordinate+2,points)-coordinate)*stride
    @inbounds return (u[am2,column]-8*u[am1,column]+8*u[ap1,column]-u[ap2,column])/(12*spacings[axis])
end

function derivative4_3d!(output,input,shape,spacings,axis)
    for column in axes(input,2),a in axes(input,1)
        @inbounds output[a,column] = derivative4_3d_at(input,a,column,shape,spacings,axis)
    end
    return nothing
end

function derivative4_adjoint_3d!(output,input,shape,spacings,axis)
    derivative4_3d!(output,input,shape,spacings,axis)
    output .*= -1
    return nothing
end

@inline derivative_3d_at(u,a,column,shape,spacings,axis,::Val{4}) =
    derivative4_3d_at(u,a,column,shape,spacings,axis)

@inline function derivative_3d_at(u,a,column,shape,spacings,axis,order::Val)
    weights = derivative_weights(order)
    stride = axis == 1 ? 1 : (axis == 2 ? shape[1] : shape[1]*shape[2])
    points = shape[axis]
    coordinate = mod(div(a-1,stride),points)
    value = zero(eltype(u))
    @inbounds for distance in eachindex(weights)
        minus = a+(mod(coordinate-distance,points)-coordinate)*stride
        plus = a+(mod(coordinate+distance,points)-coordinate)*stride
        value += weights[distance]*(u[plus,column]-u[minus,column])
    end
    return value/spacings[axis]
end

function derivative_3d!(output,input,shape,spacings,axis,order::Val)
    for column in axes(input,2),a in axes(input,1)
        @inbounds output[a,column] = derivative_3d_at(input,a,column,shape,spacings,axis,order)
    end
    return nothing
end

function derivative_adjoint_3d!(output,input,shape,spacings,axis,order::Val)
    derivative_3d!(output,input,shape,spacings,axis,order)
    output .*= -1
    return nothing
end

end
