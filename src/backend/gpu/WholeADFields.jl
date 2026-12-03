module WholeADFields

using ..WholeADStencils: ad_derivative_at
using ..SkyrmeSpinGradient: levi_civita, spin_vector_point_energy,
    spin_tensor_point_energy, spin_orbit_point_energy

export pack_component!, ad_spin_gradient_point_energy

# PRIMAL expressions only. Keep the original component order and all coupling
# terms; Enzyme generates the reverse through these ordinary inline functions.
@inline function curl_component(current,a,q,shape,h,order,::Val{1})
    curl=zero(eltype(current))
    curl+=ad_derivative_at(current,a,3+3*(q-1),shape,h,2,order)
    curl+=-1*ad_derivative_at(current,a,2+3*(q-1),shape,h,3,order)
    return curl
end
@inline function curl_component(current,a,q,shape,h,order,::Val{2})
    curl=zero(eltype(current))
    curl+=-1*ad_derivative_at(current,a,3+3*(q-1),shape,h,1,order)
    curl+=ad_derivative_at(current,a,1+3*(q-1),shape,h,3,order)
    return curl
end
@inline function curl_component(current,a,q,shape,h,order,::Val{3})
    curl=zero(eltype(current))
    curl+=ad_derivative_at(current,a,2+3*(q-1),shape,h,1,order)
    curl+=-1*ad_derivative_at(current,a,1+3*(q-1),shape,h,2,order)
    return curl
end

@inline function pack_component!(v,spin,kspin,kinetic,tensor,rho,current,a,shape,h,order,
        ::Val{Q},nu::Val{Nu}) where {Q,Nu}
    b=Nu+3*(Q-1)
    j=1+3*(Nu-1)+9*(Q-1)
    @inbounds begin
        v[b,a],v[6+b,a],v[12+b,a]=spin[a,b],kspin[a,b],kinetic[a,b]
        v[36+b,a]=ad_derivative_at(rho,a,Q,shape,h,Nu,order)
        v[42+b,a]=curl_component(current,a,Q,shape,h,order,nu)
        v[18+j,a]=tensor[a,j]
        v[19+j,a]=tensor[a,j+1]
        v[20+j,a]=tensor[a,j+2]
    end
    nothing
end

@inline function spin_vector_value(v,a,c,::Val{Nu}) where {Nu}
    @inbounds return spin_vector_point_energy(v[Nu,a],v[Nu+3,a],v[6+Nu,a],v[9+Nu,a],
        v[12+Nu,a],v[15+Nu,a],v[42+Nu,a],v[45+Nu,a],c)
end

@inline function spin_pair_value(value,v,a,c,::Val{Mu},::Val{Nu}) where {Mu,Nu}
    @inbounds begin
        jn,jp=v[18+Mu+3*(Nu-1),a],v[27+Mu+3*(Nu-1),a]
        value+=spin_tensor_point_energy(jn,jp,c)
        # Retain all three axis additions, including zero-sign terms, in the
        # same order as the original primal. No profile-dependent pruning.
        value+=spin_orbit_point_energy(v[37,a],v[40,a],jn,jp,levi_civita(1,Mu,Nu),c)
        value+=spin_orbit_point_energy(v[38,a],v[41,a],jn,jp,levi_civita(2,Mu,Nu),c)
        value+=spin_orbit_point_energy(v[39,a],v[42,a],jn,jp,levi_civita(3,Mu,Nu),c)
    end
    return value
end

@inline function ad_spin_gradient_point_energy(v,a,c)
    value=zero(eltype(v))
    value+=spin_vector_value(v,a,c,Val(1))
    value+=spin_vector_value(v,a,c,Val(2))
    value+=spin_vector_value(v,a,c,Val(3))
    value=spin_pair_value(value,v,a,c,Val(1),Val(1))
    value=spin_pair_value(value,v,a,c,Val(1),Val(2))
    value=spin_pair_value(value,v,a,c,Val(1),Val(3))
    value=spin_pair_value(value,v,a,c,Val(2),Val(1))
    value=spin_pair_value(value,v,a,c,Val(2),Val(2))
    value=spin_pair_value(value,v,a,c,Val(2),Val(3))
    value=spin_pair_value(value,v,a,c,Val(3),Val(1))
    value=spin_pair_value(value,v,a,c,Val(3),Val(2))
    value=spin_pair_value(value,v,a,c,Val(3),Val(3))
    return value
end

end
