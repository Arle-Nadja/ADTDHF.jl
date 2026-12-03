module WholeADStencils

using ..PeriodicFD3D: negative_laplacian_3d_at, laplacian_weights
using ..PeriodicGradient3D: derivative_3d_at, derivative_weights

export ad_laplacian_at, ad_derivative_at, ad_spatial_at, paired_spatial_at!

# PRIMAL stencils only. Keep the existing weights, periodic indexing and order
# of additions; expose the short, fixed stencil to Enzyme without runtime loops.
# This module supplies no adjoint or derivative rule. Shared CPU/C/B stencils
# remain unchanged and serve as independent references in the remote fixture.
@inline function laplacian_term(u,a,col,coordinate,points,stride,distance,weight)
    minus=a+(mod(coordinate-distance,points)-coordinate)*stride
    plus=a+(mod(coordinate+distance,points)-coordinate)*stride
    @inbounds return weight*(2*u[a,col]-u[minus,col]-u[plus,col])
end

@inline function laplacian_axis(u,a,col,points,stride,weights::NTuple{N,T}) where {N,T}
    coordinate=mod(div(a-1,stride),points)
    part=zero(eltype(u))
    part+=laplacian_term(u,a,col,coordinate,points,stride,1,weights[1])
    part+=laplacian_term(u,a,col,coordinate,points,stride,2,weights[2])
    part+=laplacian_term(u,a,col,coordinate,points,stride,3,weights[3])
    if N==4
        part+=laplacian_term(u,a,col,coordinate,points,stride,4,weights[4])
    end
    return part
end

@inline ad_laplacian_at(u,a,col,shape,inverse_h2,order::Val{4}) =
    negative_laplacian_3d_at(u,a,col,shape,inverse_h2,order)

@inline function ad_laplacian_at(u,a,col,shape,inverse_h2,order::Union{Val{6},Val{8}})
    weights=laplacian_weights(order)
    value=zero(eltype(u))
    value+=laplacian_axis(u,a,col,shape[1],1,weights)*inverse_h2[1]
    value+=laplacian_axis(u,a,col,shape[2],shape[1],weights)*inverse_h2[2]
    value+=laplacian_axis(u,a,col,shape[3],shape[1]*shape[2],weights)*inverse_h2[3]
    return value
end

@inline function derivative_term(u,a,col,coordinate,points,stride,distance,weight)
    minus=a+(mod(coordinate-distance,points)-coordinate)*stride
    plus=a+(mod(coordinate+distance,points)-coordinate)*stride
    @inbounds return weight*(u[plus,col]-u[minus,col])
end

@inline ad_derivative_at(u,a,col,shape,h,axis,order::Val{4}) =
    derivative_3d_at(u,a,col,shape,h,axis,order)

@inline function derivative_sum(u,a,col,coordinate,points,stride,weights::NTuple{N,T}) where {N,T}
    value=zero(eltype(u))
    value+=derivative_term(u,a,col,coordinate,points,stride,1,weights[1])
    value+=derivative_term(u,a,col,coordinate,points,stride,2,weights[2])
    value+=derivative_term(u,a,col,coordinate,points,stride,3,weights[3])
    if N==4
        value+=derivative_term(u,a,col,coordinate,points,stride,4,weights[4])
    end
    return value
end

@inline function ad_derivative_at(u,a,col,shape,h,axis,order::Union{Val{6},Val{8}})
    weights=derivative_weights(order)
    stride=axis==1 ? 1 : axis==2 ? shape[1] : shape[1]*shape[2]
    points=shape[axis]
    coordinate=mod(div(a-1,stride),points)
    return derivative_sum(u,a,col,coordinate,points,stride,weights)/h[axis]
end

# Fused PRIMAL only: share each neighbor load between -Laplacian and gradient.
# Each output keeps the accepted distance/axis addition order. Enzyme generates
# the joint reverse, allowing contributions at the same address to combine.
@inline function spatial_pair(u,a,col,coordinate,points,stride,distance,center,lw,dw)
    minus=a+(mod(coordinate-distance,points)-coordinate)*stride
    plus=a+(mod(coordinate+distance,points)-coordinate)*stride
    @inbounds lo,hi=u[minus,col],u[plus,col]
    return lw*(2*center-lo-hi),dw*(hi-lo)
end

@inline function spatial_axis(u,a,col,points,stride,lw::NTuple{N,T},dw::NTuple{N,T}) where {N,T}
    coordinate=mod(div(a-1,stride),points)
    @inbounds center=u[a,col]
    l=zero(eltype(u));d=zero(eltype(u))
    l1,d1=spatial_pair(u,a,col,coordinate,points,stride,1,center,lw[1],dw[1]);l+=l1;d+=d1
    l2,d2=spatial_pair(u,a,col,coordinate,points,stride,2,center,lw[2],dw[2]);l+=l2;d+=d2
    l3,d3=spatial_pair(u,a,col,coordinate,points,stride,3,center,lw[3],dw[3]);l+=l3;d+=d3
    if N==4
        l4,d4=spatial_pair(u,a,col,coordinate,points,stride,4,center,lw[4],dw[4]);l+=l4;d+=d4
    end
    return l,d
end

@inline function ad_spatial_at(u,a,col,shape,h,inverse_h2,order::Union{Val{6},Val{8}})
    lw,dw=laplacian_weights(order),derivative_weights(order)
    l1,d1=spatial_axis(u,a,col,shape[1],1,lw,dw)
    l2,d2=spatial_axis(u,a,col,shape[2],shape[1],lw,dw)
    l3,d3=spatial_axis(u,a,col,shape[3],shape[1]*shape[2],lw,dw)
    value=zero(eltype(u))
    value+=l1*inverse_h2[1];value+=l2*inverse_h2[2];value+=l3*inverse_h2[3]
    return value,d1/h[1],d2/h[2],d3/h[3]
end

# Preserve the legacy FD4 expression/rounding exactly; still a joint launch.
@inline function ad_spatial_at(u,a,col,shape,h,inverse_h2,order::Val{4})
    return ad_laplacian_at(u,a,col,shape,inverse_h2,order),
        ad_derivative_at(u,a,col,shape,h,1,order),
        ad_derivative_at(u,a,col,shape,h,2,order),
        ad_derivative_at(u,a,col,shape,h,3,order)
end

# Indexed PRIMAL variant. For a validated grid each displacement is smaller
# than its axis length, so wrapping needs one conditional correction, not a
# general signed remainder. Shape/strides are compile-time values; orbital
# amplitudes and all output arrays remain active in the outer Enzyme graph.
# Keep distance/axis arithmetic and weights; only index arithmetic changes.
@inline function indexed_pair(u,i,coordinate,points,stride,distance,center,lw,dw)
    low=coordinate-distance;high=coordinate+distance
    low=ifelse(low<0,low+points,low)
    high=ifelse(high>=points,high-points,high)
    @inbounds lo,hi=u[i+(low-coordinate)*stride],u[i+(high-coordinate)*stride]
    return lw*(2*center-lo-hi),dw*(hi-lo)
end

@inline function indexed_axis(u,i,coordinate,::Val{Points},::Val{Stride},center,
        lw::NTuple{N,T},dw::NTuple{N,T}) where {Points,Stride,N,T}
    indexed_axis(u,i,coordinate,Points,Stride,center,lw,dw)
end

@inline function indexed_axis(u,i,coordinate,points::Integer,stride::Integer,center,
        lw::NTuple{N,T},dw::NTuple{N,T}) where {N,T}
    l=zero(eltype(u));d=zero(eltype(u))
    l1,d1=indexed_pair(u,i,coordinate,points,stride,1,center,lw[1],dw[1]);l+=l1;d+=d1
    l2,d2=indexed_pair(u,i,coordinate,points,stride,2,center,lw[2],dw[2]);l+=l2;d+=d2
    l3,d3=indexed_pair(u,i,coordinate,points,stride,3,center,lw[3],dw[3]);l+=l3;d+=d3
    if N==4
        l4,d4=indexed_pair(u,i,coordinate,points,stride,4,center,lw[4],dw[4]);l+=l4;d+=d4
    end
    return l,d
end


# Preserve the fourth-order primal expression; Shape is still specialized.

# A thread owns consecutive z planes at the same x,y and orbital column.
# Reading the shared FD8 window into a tuple makes its reuse explicit
# in the primal seen by Enzyme. Neighboring threads still have shared inputs.
@inline function fd8_window_axis(window,::Val{C},lw,dw) where {C}
    center = window[C]
    terms = ntuple(Val(4)) do distance
        lo,hi = window[C-distance],window[C+distance]
        (lw[distance]*(2*center-lo-hi), dw[distance]*(hi-lo))
    end
    return terms[1][1]+terms[2][1]+terms[3][1]+terms[4][1],
           terms[1][2]+terms[2][2]+terms[3][2]+terms[4][2]
end

@inline function store_spatial_site!(k,d,i,plane,lx,dx,ly,dy,lz,dz,h,inverse_h2)
    @inbounds begin
        k[i] = lx*inverse_h2[1]+ly*inverse_h2[2]+lz*inverse_h2[3]
        d[i] = dx/h[1]
        d[i+plane] = dy/h[2]
        d[i+2*plane] = dz/h[3]
    end
    nothing
end

@inline function write_paired_site!(k,d,u,i,ix,iy,::Val{Shape},window,c,h,inverse_h2,lw,dw) where {Shape}
    nx,ny,_ = Shape
    center = window_center(window,c)
    lx,dx = indexed_axis(u,i,ix,Val(nx),Val(1),center,lw,dw)
    ly,dy = indexed_axis(u,i,iy,Val(ny),Val(nx),center,lw,dw)
    lz,dz = fd8_window_axis(window,c,lw,dw)
    store_spatial_site!(k,d,i,length(u),lx,dx,ly,dy,lz,dz,h,inverse_h2)
end

@inline window_center(window,::Val{C}) where {C} = window[C]

@inline function paired_spatial_at!(k,d,u,tile,shape::Val{Shape},h,inverse_h2,order::Val{8}) where {Shape}
    sites = 2
    nx,ny,nz = Shape
    stride = nx*ny
    xy = rem(tile-1,stride)
    group = div(tile-1,stride)
    z = sites*rem(group,nz÷sites)
    i = xy+1+sites*group*stride
    window = ntuple(Val(10)) do slot
        wrapped = mod(z+slot-5,nz)
        @inbounds u[i+(wrapped-z)*stride]
    end
    ix,iy = rem(xy,nx),div(xy,nx)
    lw,dw = laplacian_weights(order),derivative_weights(order)
    write_paired_site!(k,d,u,i,ix,iy,shape,window,Val(5),h,inverse_h2,lw,dw)
    write_paired_site!(k,d,u,i+stride,ix,iy,shape,window,Val(6),h,inverse_h2,lw,dw)
    nothing
end

end
