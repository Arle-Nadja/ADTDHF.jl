module GPUWholeOrbitalAD

using CUDA
using Enzyme
using LinearAlgebra: mul!
using ..WholeADLaunch: ad_launch!, fft_pair!, replay_kernel
using ..WholeADOwnedMap: owned_map!, checked_owned_layout
using ..WholeADOwnedSum: checked_owned_sum, deferred_owned_sum, initializes_owned_inputs
using ..PeriodicFD3D: checked_fd_order
using ..WholeADStencils: ad_laplacian_at, ad_derivative_at, ad_spatial_at, paired_spatial_at!
using ..WholeADFields: pack_component!, ad_spin_gradient_point_energy
using ..SpinorDensities: spinor_point_densities
using ..SpinorRealTime: validate_spinor_metric
using ..SkyrmeLocal: local_point_energy
using ..SkyrmeGradient: surface_point_energy, momentum_point_energy
using ..SkyrmeSpinGradient: pauli_bilinear
using ..IsolatedCoulomb: coulomb_point_energy
using ..GPUCoulombFFT: padded_coulomb_kernel

export whole_ad_problem, whole_energy!, whole_gradient!, whole_rhs!, whole_action!,
       whole_energy, reset_shadows!, owned_bytes

# A single outer Enzyme call differentiates the energy graph, including density
# construction, ALL stencils, and reduction. Do not call path-B gradient/field/
# pullback kernels here. State layout: point, (spin + 2*(orbital-1)).

@inline point_index() = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x

function laplacian!(out,input,shape,inverse_h2,order)
    i = point_index()
    if i <= length(out)
        a,col = mod(i-1,size(out,1))+1,div(i-1,size(out,1))+1
        @inbounds out[i] = ad_laplacian_at(input,a,col,shape,inverse_h2,order)
    end
    return nothing
end

function derivatives!(dx,dy,x,y,shape,h,order)
    i = point_index()
    if i <= length(x)
        a,col = mod(i-1,size(x,1))+1,div(i-1,size(x,1))+1
        @inbounds begin
            dx[a,col,1] = ad_derivative_at(x,a,col,shape,h,1,order)
            dy[a,col,1] = ad_derivative_at(y,a,col,shape,h,1,order)
            dx[a,col,2] = ad_derivative_at(x,a,col,shape,h,2,order)
            dy[a,col,2] = ad_derivative_at(y,a,col,shape,h,2,order)
            dx[a,col,3] = ad_derivative_at(x,a,col,shape,h,3,order)
            dy[a,col,3] = ad_derivative_at(y,a,col,shape,h,3,order)
        end
    end
    return nothing
end

function orbital_spatial!(k,d,u,shape,h,inverse_h2,order)
    i=point_index()
    if i<=length(u)
        a,col=mod(i-1,size(u,1))+1,div(i-1,size(u,1))+1
        value,d1,d2,d3=ad_spatial_at(u,a,col,shape,h,inverse_h2,order)
        @inbounds begin
            k[a,col]=value
            d[a,col,1]=d1;d[a,col,2]=d2;d[a,col,3]=d3
        end
    end
    nothing
end


function paired_orbital_spatial!(k,d,u,shape,h,inverse_h2,order)
    tile = point_index()
    if tile <= length(u)÷2
        paired_spatial_at!(k,d,u,tile,shape,h,inverse_h2,order)
    end
    nothing
end

# Nonlinear PRIMAL products: one thread owns one (point, orbital), all features.
# Features: rho,s[1:3]; tau[up,down]; j[up,down,mu=1:3]; T[1:3]; J[mu,nu].
# Load each spinor coordinate once so Enzyme can combine its 24 contributions
# within a thread. No supplied VJP, atomic rule or activity suppression is used.
@inline function orbital_density_values(xu,yu,xd,yd,kxu,kyu,kxd,kyd,
        dxu1,dyu1,dxd1,dyd1,dxu2,dyu2,dxd2,dyd2,dxu3,dyu3,dxd3,dyd3)
    r,sx,sy,sz=spinor_point_densities(xu,yu,xd,yd)
    t1,_=pauli_bilinear(xu,yu,xd,yd,kxu,kyu,kxd,kyd,1)
    t2,_=pauli_bilinear(xu,yu,xd,yd,kxu,kyu,kxd,kyd,2)
    t3,_=pauli_bilinear(xu,yu,xd,yd,kxu,kyu,kxd,kyd,3)
    _,j11=pauli_bilinear(xu,yu,xd,yd,dxu1,dyu1,dxd1,dyd1,1)
    _,j21=pauli_bilinear(xu,yu,xd,yd,dxu2,dyu2,dxd2,dyd2,1)
    _,j31=pauli_bilinear(xu,yu,xd,yd,dxu3,dyu3,dxd3,dyd3,1)
    _,j12=pauli_bilinear(xu,yu,xd,yd,dxu1,dyu1,dxd1,dyd1,2)
    _,j22=pauli_bilinear(xu,yu,xd,yd,dxu2,dyu2,dxd2,dyd2,2)
    _,j32=pauli_bilinear(xu,yu,xd,yd,dxu3,dyu3,dxd3,dyd3,2)
    _,j13=pauli_bilinear(xu,yu,xd,yd,dxu1,dyu1,dxd1,dyd1,3)
    _,j23=pauli_bilinear(xu,yu,xd,yd,dxu2,dyu2,dxd2,dyd2,3)
    _,j33=pauli_bilinear(xu,yu,xd,yd,dxu3,dyu3,dxd3,dyd3,3)
    return (r,sx,sy,sz,xu*kxu+yu*kyu,xd*kxd+yd*kyd,
        xu*dyu1-yu*dxu1,xd*dyd1-yd*dxd1,
        xu*dyu2-yu*dxu2,xd*dyd2-yd*dxd2,
        xu*dyu3-yu*dxu3,xd*dyd3-yd*dxd3,
        t1,t2,t3,j11,j21,j31,j12,j22,j32,j13,j23,j33)
end

function orbital_density_terms!(terms,x,y,kx,ky,dx,dy,n)
    i = point_index()
    if i <= size(terms,1)*size(terms,2)
        points,count = size(terms,1),size(terms,2)
        a = mod(i-1,points)+1
        k = div(i-1,points)+1
        u,d = 2*k-1,2*k
        @inbounds begin
            v=orbital_density_values(x[a,u],y[a,u],x[a,d],y[a,d],kx[a,u],ky[a,u],kx[a,d],ky[a,d],
                dx[a,u,1],dy[a,u,1],dx[a,d,1],dy[a,d,1],
                dx[a,u,2],dy[a,u,2],dx[a,d,2],dy[a,d,2],
                dx[a,u,3],dy[a,u,3],dx[a,d,3],dy[a,d,3])
            occupation=n[k]
            terms[a,k,1]=occupation*v[1]; terms[a,k,2]=occupation*v[2]
            terms[a,k,3]=occupation*v[3]; terms[a,k,4]=occupation*v[4]
            terms[a,k,5]=occupation*v[5]; terms[a,k,6]=occupation*v[6]
            terms[a,k,7]=occupation*v[7]; terms[a,k,8]=occupation*v[8]
            terms[a,k,9]=occupation*v[9]; terms[a,k,10]=occupation*v[10]
            terms[a,k,11]=occupation*v[11]; terms[a,k,12]=occupation*v[12]
            terms[a,k,13]=occupation*v[13]; terms[a,k,14]=occupation*v[14]
            terms[a,k,15]=occupation*v[15]; terms[a,k,16]=occupation*v[16]
            terms[a,k,17]=occupation*v[17]; terms[a,k,18]=occupation*v[18]
            terms[a,k,19]=occupation*v[19]; terms[a,k,20]=occupation*v[20]
            terms[a,k,21]=occupation*v[21]; terms[a,k,22]=occupation*v[22]
            terms[a,k,23]=occupation*v[23]; terms[a,k,24]=occupation*v[24]
        end
    end
    return nothing
end

# Linear species sums, one thread per output component. Species and occupations
# are constant metadata, but the full terms array and both outputs are active.
function densities!(rho,spin,terms,species)
    i = point_index()
    points = size(rho,1)
    if i <= 8*points
        a,c = mod(i-1,points)+1,div(i-1,points)
        q,f = div(c,4)+1,mod(c,4)+1
        value = 0.0
        @inbounds for k in axes(terms,2)
            if species[k]==q
                value += terms[a,k,f]
            end
        end
        @inbounds if f==1
            rho[a,q] = value
        else
            spin[a,f-1+3*(q-1)] = value
        end
    end
    return nothing
end

function derivative_densities!(tau,current,kinetic,tensor,terms,krho,kspin,species)
    i = point_index()
    points = size(tau,1)
    if i <= 32*points
        a,c = mod(i-1,points)+1,div(i-1,points)
        q,f = div(c,16)+1,mod(c,16)+1
        first = f==1 ? 5 : f<=4 ? 5+2*(f-1) : f+8
        @inbounds begin
            value = f==1 ? -krho[a,q]/2 : 5<=f<=7 ? -kspin[a,f-4+3*(q-1)]/2 : 0.0
            for k in axes(terms,2)
                if species[k]==q
                    value += terms[a,k,first]
                    # Preserve the original up-then-down accumulation order.
                    if f<=4
                        value += terms[a,k,first+1]
                    end
                end
            end
            if f==1
                tau[a,q] = value
            elseif f<=4
                current[a,f-1+3*(q-1)] = value
            elseif f<=7
                kinetic[a,f-4+3*(q-1)] = value
            else
                tensor[a,f-7+9*(q-1)] = value
            end
        end
    end
    return nothing
end

# Compact PRIMAL graph: sum spin partners before storing, then combine two
# orbitals of the same species. The 20 independent density components remain
# active. No physical derivative or special reverse is supplied for this path.
# Pairing is host metadata; it supports interleaved species and odd counts.
function density_pairs(species)
    first=Int32[];second=Int32[];groups=Int32[]
    for q in (1,2)
        indices=findall(==(q),species)
        for i in 1:2:length(indices)
            push!(first,indices[i])
            push!(second,i<length(indices) ? indices[i+1] : 0)
            push!(groups,q)
        end
    end
    (;first,second,species=groups)
end

@inline function compact_orbital_values(x,y,kx,ky,dx,dy,n,a,k)
    # Zero is metadata for the missing partner of an odd species population.
    # Never read orbital zero, and never duplicate the last occupied orbital.
    if k==0
        return (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
                0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0)
    end
    u,d=2*k-1,2*k
    @inbounds begin
        v=orbital_density_values(x[a,u],y[a,u],x[a,d],y[a,d],kx[a,u],ky[a,u],kx[a,d],ky[a,d],
            dx[a,u,1],dy[a,u,1],dx[a,d,1],dy[a,d,1],
            dx[a,u,2],dy[a,u,2],dx[a,d,2],dy[a,d,2],
            dx[a,u,3],dy[a,u,3],dx[a,d,3],dy[a,d,3])
        b=n[k]
        return (b*v[1],b*v[2],b*v[3],b*v[4],b*v[5]+b*v[6],
            b*v[7]+b*v[8],b*v[9]+b*v[10],b*v[11]+b*v[12],
            b*v[13],b*v[14],b*v[15],b*v[16],b*v[17],b*v[18],
            b*v[19],b*v[20],b*v[21],b*v[22],b*v[23],b*v[24])
    end
end

function compact_density_terms!(out,x,y,kx,ky,dx,dy,n,first,second)
    i=point_index()
    if i<=size(out,1)*size(out,2)
        a,t=mod(i-1,size(out,1))+1,div(i-1,size(out,1))+1
        @inbounds begin
            # Exactly two scalar product evaluations, not a runtime nonlinear
            # orbital loop (which previously caused device reverse tape growth).
            v=compact_orbital_values(x,y,kx,ky,dx,dy,n,a,first[t])
            u=compact_orbital_values(x,y,kx,ky,dx,dy,n,a,second[t])
            out[a,t,1]=v[1]+u[1];out[a,t,2]=v[2]+u[2]
            out[a,t,3]=v[3]+u[3];out[a,t,4]=v[4]+u[4]
            out[a,t,5]=v[5]+u[5];out[a,t,6]=v[6]+u[6]
            out[a,t,7]=v[7]+u[7];out[a,t,8]=v[8]+u[8]
            out[a,t,9]=v[9]+u[9];out[a,t,10]=v[10]+u[10]
            out[a,t,11]=v[11]+u[11];out[a,t,12]=v[12]+u[12]
            out[a,t,13]=v[13]+u[13];out[a,t,14]=v[14]+u[14]
            out[a,t,15]=v[15]+u[15];out[a,t,16]=v[16]+u[16]
            out[a,t,17]=v[17]+u[17];out[a,t,18]=v[18]+u[18]
            out[a,t,19]=v[19]+u[19];out[a,t,20]=v[20]+u[20]
        end
    end
    nothing
end

# Scalar PRIMAL map used by the generic owned-map primitive. All 20 real
# orbital/derivative coordinates of each member are Active in its generated VJP.
@inline function owned_density_member(values,occupation,::Val{Member}) where {Member}
    v=orbital_density_values(ntuple(j->values[20*(Member-1)+j],Val(20))...)
    b=occupation
    (b*v[1],b*v[2],b*v[3],b*v[4],b*v[5]+b*v[6],
        b*v[7]+b*v[8],b*v[9]+b*v[10],b*v[11]+b*v[12],
        b*v[13],b*v[14],b*v[15],b*v[16],b*v[17],b*v[18],
        b*v[19],b*v[20],b*v[21],b*v[22],b*v[23],b*v[24])
end
@inline function owned_density_values(values,occupations::NTuple{G,T}) where {G,T}
    v1=owned_density_member(values,occupations[1],Val(1))
    v2=owned_density_member(values,occupations[2],Val(2))
    pair=ntuple(j->v1[j]+v2[j],Val(20))
    if G==4
        v3=owned_density_member(values,occupations[3],Val(3))
        v4=owned_density_member(values,occupations[4],Val(4))
        return ntuple(j->pair[j]+(v3[j]+v4[j]),Val(20))
    end
    pair
end
@inline owned_density_single(values,occupations)=owned_density_member(values,occupations[1],Val(1))

# HOST metadata only: a complete, non-overlapping partition of occupied
# orbitals into same-species groups. Offset -1 is an absent member.
function owned_density_metadata(points,columns,species,occupations,width)
    width in (2,4) && columns==2*length(species)==2*length(occupations) || error("Invalid owned density grouping")
    members=Vector{Vector{Int}}();groups=Int32[]
    for q in (1,2)
        indices=findall(==(q),species)
        for start in 1:width:length(indices)
            push!(members,[start+j-1<=length(indices) ? indices[start+j-1] : 0 for j in 1:width])
            push!(groups,q)
        end
    end
    sort(filter(!=(0),reduce(vcat,members)))==collect(eachindex(species)) || error("Incomplete orbital ownership")
    slot_pattern=(1,2,1,2,3,4,3,4,5,6,5,6,5,6,5,6,5,6,5,6)
    slots=ntuple(j->slot_pattern[mod1(j,20)],20*width)
    offsets=fill(-1,20*width,length(groups));weights=zeros(Float64,width,length(groups))
    plane=points*columns
    for g in eachindex(groups),member in 1:width
        k=members[g][member];k==0 && continue
        u=points*(2*k-2);d=u+points
        indices=(u,u,d,d,u,u,d,d,u,u,d,d,u+plane,u+plane,d+plane,d+plane,u+2*plane,u+2*plane,d+2*plane,d+2*plane)
        offsets[20*(member-1)+1:20*member,g].=indices
        weights[member,g]=occupations[k]
    end
    (;slots=Val(slots),offsets,weights,species=groups,width)
end

# Group orbital density products outside the differentiated graph setup.
# Reuse the existing spatial and FFT workspaces.
function owned_density_problem(p,config,width;inline_calls::Bool=false)
    m=p.metadata
    m.compact_density===Val(true) && m.fused_spatial===Val(true) || error("Use compact A with per-array reset")
    m.indexed_spatial===Val(false) || error("Keep the accepted stencil/index baseline")
    Array(m.n)==config["occupations"] && Array(m.species)==config["species"] || error("Changed ownership metadata")
    host=owned_density_metadata(m.points,m.columns,config["species"],config["occupations"],width)
    groups=length(host.species)
    terms=width==2 ? p.work.orbital_density : CUDA.zeros(Float64,m.points,groups,20)
    shadow=width==2 ? p.shadow.orbital_density : CUDA.zeros(Float64,m.points,groups,20)
    size(terms)==(m.points,groups,20) || error("Owned density layout mismatch")
    layout=checked_owned_layout(terms,(p.x,p.y,p.work.kx,p.work.ky,p.work.dx,p.work.dy),host.offsets,host.weights,host.slots;inline_calls)
    work=merge(p.work,(orbital_density=terms,));shadows=merge(p.shadow,(orbital_density=shadow,))
    metadata=merge(m,(owned_density=Val(true),owned_layout=layout,owned_function=owned_density_values,density_species=CUDA.CuArray(host.species)))
    merge(p,(;work,shadow=shadows,metadata))
end

function split_owned_density_problem(p)
    m=p.metadata
    m.owned_density===Val(true) && m.owned_layout.inline_calls===Val(true) || error("Split reverse needs inline owned density baseline")
    members=size(m.owned_layout.parameters,1)
    f=checked_owned_sum(owned_density_single,m.owned_layout,Val(20),Val(members))
    merge(p,(metadata=merge(m,(owned_function=f,)),))
end

function deferred_owned_reset_problem(p)
    m=p.metadata
    m.owned_density===Val(true) && m.compact_density===Val(true) && m.fused_spatial===Val(true) &&
        m.owned_layout.inline_calls===Val(true) || error("Deferred reset requires the accepted compact split graph")
    # In this graph, kinetic energy depends on orbital_density, not x/y/kx/ky
    # directly. The owned density reverse is the FIRST contributor to these six
    # buffers; orbital spatial reverse runs later and still accumulates into gx/gy.
    f=deferred_owned_sum(m.owned_function,m.owned_layout)
    merge(p,(metadata=merge(m,(owned_function=f,)),deferred_owned_reset=true))
end



function compact_derivative_densities!(tau,current,kinetic,tensor,terms,krho,kspin,species)
    i=point_index();points=size(tau,1)
    if i<=32*points
        a,c=mod(i-1,points)+1,div(i-1,points)
        q,f=div(c,16)+1,mod(c,16)+1
        @inbounds begin
            value=f==1 ? -krho[a,q]/2 : 5<=f<=7 ? -kspin[a,f-4+3*(q-1)]/2 : 0.0
            for t in axes(terms,2)
                if species[t]==q
                    value+=terms[a,t,f+4]
                end
            end
            if f==1
                tau[a,q]=value
            elseif f<=4
                current[a,f-1+3*(q-1)]=value
            elseif f<=7
                kinetic[a,f-4+3*(q-1)]=value
            else
                tensor[a,f-7+9*(q-1)]=value
            end
        end
    end
    nothing
end

# Reuse the raw orbital kinetic products, before the krho correction. This
# avoids recomputing x*kx+y*ky and its generated reverse on another large array.
function compact_kinetic_energy!(output,terms,species,kinetic)
    a=point_index()
    if a<=length(output)
        value=0.0
        @inbounds for t in axes(terms,2)
            value+=kinetic[species[t]]*terms[a,t,5]
        end
        @inbounds output[a]=value
    end
    nothing
end

function pack_fields!(v,spin,kspin,kinetic,tensor,rho,current,shape,h,order)
    a = point_index()
    if a <= size(rho,1)
        pack_component!(v,spin,kspin,kinetic,tensor,rho,current,a,shape,h,order,Val(1),Val(1))
        pack_component!(v,spin,kspin,kinetic,tensor,rho,current,a,shape,h,order,Val(1),Val(2))
        pack_component!(v,spin,kspin,kinetic,tensor,rho,current,a,shape,h,order,Val(1),Val(3))
        pack_component!(v,spin,kspin,kinetic,tensor,rho,current,a,shape,h,order,Val(2),Val(1))
        pack_component!(v,spin,kspin,kinetic,tensor,rho,current,a,shape,h,order,Val(2),Val(2))
        pack_component!(v,spin,kspin,kinetic,tensor,rho,current,a,shape,h,order,Val(2),Val(3))
    end
    return nothing
end

# Direct O(P^2) free-space convolution is a small-grid reference backend. Its
# reverse, including dependence on the proton density, is generated by Enzyme.
# It uses the SAME cell kernel as the padded FFT; no hand Coulomb VJP is used.
function direct_potential!(potential,rho,kernel,shape,scale)
    a = point_index()
    if a <= length(potential)
        ax,ay,az = mod(a-1,shape[1]),mod(div(a-1,shape[1]),shape[2]),div(a-1,shape[1]*shape[2])
        value = 0.0
        @inbounds for b in axes(rho,1)
            bx,by,bz = mod(b-1,shape[1]),mod(div(b-1,shape[1]),shape[2]),div(b-1,shape[1]*shape[2])
            value += kernel[abs(ax-bx)+1,abs(ay-by)+1,abs(az-bz)+1]*rho[b,2]
        end
        @inbounds potential[a] = scale*value
    end
    return nothing
end

function embed!(z,rho,shape,padded)
    i = point_index()
    if i <= length(z)
        ix,iy,iz = mod(i-1,padded[1]),mod(div(i-1,padded[1]),padded[2]),div(i-1,padded[1]*padded[2])
        @inbounds z[i] = ix<shape[1] && iy<shape[2] && iz<shape[3] ?
            complex(rho[ix+shape[1]*iy+shape[1]*shape[2]*iz+1,2],0.0) : 0.0+0.0im
    end
    return nothing
end
function multiply_spectrum!(z,spectrum)
    i = point_index()
    if i <= length(z)
        @inbounds z[i] *= spectrum[i]
    end
    return nothing
end
function crop!(potential,z,shape,padded,scale)
    a = point_index()
    if a <= length(potential)
        ix,iy,iz = mod(a-1,shape[1]),mod(div(a-1,shape[1]),shape[2]),div(a-1,shape[1]*shape[2])
        @inbounds potential[a] = scale*real(z[ix+padded[1]*iy+padded[1]*padded[2]*iz+1])
    end
    return nothing
end

# Keep nonlinear orbital products out of a per-point runtime orbital loop in
# the generated reverse. These are PRIMAL energies, not supplied derivatives.
# Both this kernel and the following linear sum are differentiated by Enzyme.
function kinetic_energy_terms!(terms,x,y,kx,ky,n,species,kinetic)
    i = point_index()
    if i <= length(x)
        col = div(i-1,size(x,1))+1
        k = div(col-1,2)+1
        @inbounds terms[i] = n[k]*kinetic[species[k]]*(x[i]*kx[i]+y[i]*ky[i])
    end
    return nothing
end

function sum_orbital_energy!(output,input)
    a = point_index()
    if a <= length(output)
        value = 0.0
        @inbounds for col in axes(input,2)
            value += input[a,col]
        end
        @inbounds output[a] = value
    end
    return nothing
end

function energy_terms!(terms,kinetic,rho,spin,tau,current,krho,v,potential,w,c)
    a = point_index()
    if a <= length(terms)
        @inbounds begin
            value = kinetic[a]
            value += local_point_energy(rho[a,1],rho[a,2],spin[a,1],spin[a,2],spin[a,3],spin[a,4],spin[a,5],spin[a,6],c.lc)
            value += surface_point_energy(rho[a,1],rho[a,2],krho[a,1],krho[a,2],c.gc)
            value += momentum_point_energy(rho[a,1],rho[a,2],tau[a,1],tau[a,2],current[a,1],current[a,2],current[a,3],current[a,4],current[a,5],current[a,6],c.gc)
            value += ad_spin_gradient_point_energy(v,a,c.sc)
            value += coulomb_point_energy(rho[a,2],potential[a],c.cc)
            terms[a] = w*value
        end
    end
    return nothing
end

# Explicit reduction graph avoids host scalar access / sum(CuArray) inside AD.
# Each output owns a disjoint block of inputs, with no primal atomics.
function reduce_chunks!(output,input,chunk)
    a = point_index()
    if a <= length(output)
        value = zero(eltype(input))
        @inbounds for i in ((a-1)*chunk+1):min(a*chunk,length(input))
            value += input[i]
        end
        @inbounds output[a] = value
    end
    return nothing
end

function make_workspace(points,columns,padded;compact=false,pairs=columns÷2)
    a(dims...) = CUDA.zeros(Float64,dims...)
    return (;kx=a(points,columns),ky=a(points,columns),dx=a(points,columns,3),dy=a(points,columns,3),
        rho=a(points,2),spin=a(points,6),krho=a(points,2),kspin=a(points,6),
        tau=a(points,2),current=a(points,6),kinetic=a(points,6),tensor=a(points,18),v=a(48,points),
        potential=a(points),orbital_energy=a(points,compact ? 0 : columns),kinetic_energy=a(points),
        orbital_density=a(points,compact ? pairs : columns÷2,compact ? 20 : 24),
        terms=a(points),partial=a(cld(points,256)),z=CUDA.zeros(ComplexF64,padded))
end

function whole_ad_problem(state,config,c,kernel;backend=:fft)
    backend in (:direct,:fft) || error("A backend must be direct or fft; B/C fallback is forbidden")
    shape = Tuple(Int.(config["grid_shape"]))
    h = Tuple(Float64.(config["spacings_fm"]))
    length(shape)==3 && all(v->v>=6,shape) || error("Three grid dimensions >=6 required")
    length(h)==3 && all(v->isfinite(v) && v>0,h) || error("Positive grid spacings required")
    points,columns = prod(shape),2*length(config["occupations"])
    size(state)==(points,2,columns÷2) || error("Invalid orbital layout")
    validate_spinor_metric(size(state),prod(h),config["occupations"],config["hbar_c_mev_fm"])
    length(config["species"])==columns÷2 && all(q->q in (1,2),config["species"]) || error("Invalid species")
    size(kernel)==shape || error("Invalid Coulomb kernel shape")
    1<=config["cuda_threads"]<=1024 || error("Invalid CUDA thread count")
    backend==:direct && points>4096 && error("Direct Coulomb A is restricted to <=4096 grid points")
    padded = ntuple(i->2*shape[i],3)
    compact=get(config,"compact_orbital_densities",false)
    pairs=density_pairs(config["species"])
    work = make_workspace(points,columns,padded;compact,pairs=length(pairs.first))
    shadow = make_workspace(points,columns,padded;compact,pairs=length(pairs.first))
    x,y = CUDA.CuArray(reshape(real.(state),points,columns)),CUDA.CuArray(reshape(imag.(state),points,columns))
    gx,gy = CUDA.zeros(Float64,points,columns),CUDA.zeros(Float64,points,columns)
    constants = (;lc=c.lc,gc=c.gc,sc=c.sc,cc=c.cc,kinetic=c.kinetic)
    plans = if backend==:fft
        (;forward=CUDA.cuFFT.plan_fft!(work.z,(1,2,3)),backward=CUDA.cuFFT.plan_bfft!(work.z,(1,2,3)))
    else
        nothing
    end
    spectrum = CUDA.CuArray(padded_coulomb_kernel(kernel,shape,padded))
    if backend==:fft
        mul!(spectrum,plans.forward,spectrum)
    end
    metadata = (;shape,h,inverse_h2=ntuple(i->inv(h[i]^2),3),order=checked_fd_order(get(config,"finite_difference_order",4)),
        fused_spatial=Val(get(config,"fused_orbital_stencils",false)),
        indexed_spatial=Val(false),
        owned_density=Val(false),owned_layout=nothing,owned_function=owned_density_values,
        fixed_shape=Val(shape),
        compact_density=Val(compact),density_first=CUDA.CuArray(pairs.first),
        density_second=CUDA.CuArray(pairs.second),density_species=CUDA.CuArray(pairs.species),
        points,columns,padded,weight=prod(h),n=CUDA.CuArray(Float64.(config["occupations"])),
        column_n=CUDA.CuArray(reshape(repeat(Float64.(config["occupations"]);inner=2),1,:)),
        species=CUDA.CuArray(Int32.(config["species"])),kernel=CUDA.CuArray(kernel),spectrum,plans,
        threads=Int(config["cuda_threads"]),c=constants)
    result,seed = CUDA.zeros(Float64,1),CUDA.ones(Float64,1)
    return (;x,y,gx,gy,work,shadow,result,seed,metadata,backend=Val(backend),deferred_owned_reset=false)
end

function potential_graph!(w,m,::Val{:direct})
    ad_launch!(replay_kernel(direct_potential!,Val((:scratch,:borrow))),m.points,m.threads,w.potential,w.rho,m.kernel,m.shape,m.c.cc.e2*m.weight)
    return nothing
end
function potential_graph!(w,m,::Val{:fft})
    ad_launch!(replay_kernel(embed!,Val((:scratch,:borrow))),length(w.z),m.threads,w.z,w.rho,m.shape,m.padded)
    fft_pair!(w.z,m.plans,Val(:forward))
    ad_launch!(multiply_spectrum!,length(w.z),m.threads,w.z,m.spectrum)
    fft_pair!(w.z,m.plans,Val(:backward))
    ad_launch!(replay_kernel(crop!,Val((:scratch,:copy))),m.points,m.threads,w.potential,w.z,m.shape,m.padded,m.c.cc.e2*m.weight/prod(m.padded))
    return nothing
end

function orbital_spatial_graph!(w,x,y,m,::Val{false})
    ad_launch!(replay_kernel(laplacian!,Val((:scratch,:borrow))),length(x),m.threads,w.kx,x,m.shape,m.inverse_h2,m.order)
    ad_launch!(replay_kernel(laplacian!,Val((:scratch,:borrow))),length(y),m.threads,w.ky,y,m.shape,m.inverse_h2,m.order)
    ad_launch!(replay_kernel(derivatives!,Val((:scratch,:scratch,:borrow,:borrow))),length(x),m.threads,w.dx,w.dy,x,y,m.shape,m.h,m.order)
    nothing
end
function fused_orbital_spatial_graph!(w,x,y,m,::Val{false})
    kernel=replay_kernel(orbital_spatial!,Val((:scratch,:scratch,:borrow)))
    threads=get(m,:orbital_spatial_threads,m.threads)
    ad_launch!(kernel,length(x),threads,w.kx,w.dx,x,m.shape,m.h,m.inverse_h2,m.order)
    ad_launch!(kernel,length(y),threads,w.ky,w.dy,y,m.shape,m.h,m.inverse_h2,m.order)
    nothing
end
function fused_orbital_spatial_graph!(w,x,y,m,::Val{:z_pair})
    kernel = replay_kernel(paired_orbital_spatial!,Val((:scratch,:scratch,:borrow)))
    count = length(x)÷2
    ad_launch!(kernel,count,m.threads,w.kx,w.dx,x,m.fixed_shape,m.h,m.inverse_h2,m.order)
    ad_launch!(kernel,count,m.threads,w.ky,w.dy,y,m.fixed_shape,m.h,m.inverse_h2,m.order)
    nothing
end
function paired_spatial_problem(p)
    m = p.metadata
    m.fused_spatial === Val(true) && m.indexed_spatial === Val(false) &&
        m.order === Val(8) && iseven(m.shape[3]) || error("Paired spatial requires fused FD8 and even nz")
    merge(p,(metadata=merge(m,(indexed_spatial=Val(:z_pair),)),))
end

orbital_spatial_graph!(w,x,y,m,::Val{true})=fused_orbital_spatial_graph!(w,x,y,m,m.indexed_spatial)

function orbital_density_graph!(w,x,y,m,::Val{false})
    ad_launch!(replay_kernel(orbital_density_terms!,Val((:scratch,:borrow,:borrow,:borrow,:borrow,:borrow,:borrow))),m.points*(m.columns÷2),m.threads,w.orbital_density,x,y,w.kx,w.ky,w.dx,w.dy,m.n)
    ad_launch!(replay_kernel(densities!,Val((:scratch,:scratch,:borrow))),8*m.points,m.threads,w.rho,w.spin,w.orbital_density,m.species)
    nothing
end
function compact_products_graph!(w,x,y,m)
    ad_launch!(replay_kernel(compact_density_terms!,Val((:scratch,:borrow,:borrow,:borrow,:borrow,:borrow,:borrow))),m.points*size(w.orbital_density,2),m.threads,w.orbital_density,x,y,w.kx,w.ky,w.dx,w.dy,m.n,m.density_first,m.density_second)
    nothing
end
function orbital_density_graph!(w,x,y,m,::Val{true})
    density_product_dispatch!(w,x,y,m,m.owned_density)
    ad_launch!(replay_kernel(densities!,Val((:scratch,:scratch,:borrow))),8*m.points,m.threads,w.rho,w.spin,w.orbital_density,m.density_species)
    nothing
end
function density_product_dispatch!(w,x,y,m,::Val{false})
    compact_products_graph!(w,x,y,m)
    nothing
end
function density_product_dispatch!(w,x,y,m,::Val{true})
    owned_map!(m.owned_function,w.orbital_density,(x,y,w.kx,w.ky,w.dx,w.dy),m.owned_layout,m.threads)
    nothing
end
function derivative_density_graph!(w,m,::Val{false})
    ad_launch!(replay_kernel(derivative_densities!,Val((:scratch,:scratch,:scratch,:scratch,:borrow,:borrow,:borrow))),32*m.points,m.threads,w.tau,w.current,w.kinetic,w.tensor,w.orbital_density,w.krho,w.kspin,m.species)
    nothing
end
function derivative_density_graph!(w,m,::Val{true})
    ad_launch!(replay_kernel(compact_derivative_densities!,Val((:scratch,:scratch,:scratch,:scratch,:borrow,:borrow,:borrow))),32*m.points,m.threads,w.tau,w.current,w.kinetic,w.tensor,w.orbital_density,w.krho,w.kspin,m.density_species)
    nothing
end
function kinetic_energy_graph!(w,x,y,m,::Val{false})
    ad_launch!(replay_kernel(kinetic_energy_terms!,Val((:scratch,:borrow,:borrow,:borrow,:borrow))),length(x),m.threads,w.orbital_energy,x,y,w.kx,w.ky,m.n,m.species,m.c.kinetic)
    ad_launch!(replay_kernel(sum_orbital_energy!,Val((:scratch,:borrow))),m.points,m.threads,w.kinetic_energy,w.orbital_energy)
    nothing
end
function kinetic_energy_graph!(w,x,y,m,::Val{true})
    ad_launch!(replay_kernel(compact_kinetic_energy!,Val((:scratch,:borrow))),m.points,m.threads,w.kinetic_energy,w.orbital_density,m.density_species,m.c.kinetic)
    nothing
end

function whole_energy!(result,x,y,w,m,backend)
    # Every real workspace output below is written once in the forward graph.
    # Reverse replays write private scratch, so borrowed primal inputs remain
    # unchanged. FFT z is the exception: keep its pre-call copies explicitly.
    orbital_spatial_graph!(w,x,y,m,m.fused_spatial)
    orbital_density_graph!(w,x,y,m,m.compact_density)
    ad_launch!(replay_kernel(laplacian!,Val((:scratch,:borrow))),length(w.rho),m.threads,w.krho,w.rho,m.shape,m.inverse_h2,m.order)
    ad_launch!(replay_kernel(laplacian!,Val((:scratch,:borrow))),length(w.spin),m.threads,w.kspin,w.spin,m.shape,m.inverse_h2,m.order)
    derivative_density_graph!(w,m,m.compact_density)
    ad_launch!(replay_kernel(pack_fields!,Val((:scratch,:borrow,:borrow,:borrow,:borrow,:borrow,:borrow))),m.points,m.threads,w.v,w.spin,w.kspin,w.kinetic,w.tensor,w.rho,w.current,m.shape,m.h,m.order)
    potential_graph!(w,m,backend)
    kinetic_energy_graph!(w,x,y,m,m.compact_density)
    ad_launch!(replay_kernel(energy_terms!,Val((:scratch,:borrow,:borrow,:borrow,:borrow,:borrow,:borrow,:borrow,:borrow))),m.points,m.threads,w.terms,w.kinetic_energy,w.rho,w.spin,w.tau,w.current,w.krho,w.v,w.potential,m.weight,m.c)
    ad_launch!(replay_kernel(reduce_chunks!,Val((:scratch,:borrow))),length(w.partial),m.threads,w.partial,w.terms,256)
    ad_launch!(replay_kernel(reduce_chunks!,Val((:scratch,:borrow))),1,1,result,w.partial,length(w.partial))
    return nothing
end

function reset_shadows!(p)
    if hasproperty(p,:deferred_owned_reset) && p.deferred_owned_reset
        initializes_owned_inputs(p.metadata.owned_function) || error("Missing first-writer initialization contract")
        # Initialize these six buffers at their first owned VJP write, EVERY
        # call. No dependence on consumed zeros from a prior RHS or its success.
        fill!(p.seed,1)
        for (name,a) in pairs(p.shadow)
            name in (:kx,:ky,:dx,:dy) || fill!(a,0)
        end
    else
        fill!(p.gx,0); fill!(p.gy,0); fill!(p.seed,1)
        for a in values(p.shadow)
            fill!(a,0)
        end
    end
    return nothing
end

function whole_gradient!(p,x=p.x,y=p.y;observer=nothing)
    observer===nothing || observer(:before,:shadow_reset)
    reset_shadows!(p)
    observer===nothing || observer(:after,:shadow_reset)
    observer===nothing || observer(:before,:energy_gradient)
    Enzyme.autodiff(Enzyme.Reverse,Enzyme.Const(whole_energy!),Enzyme.Const,
        Enzyme.Duplicated(p.result,p.seed),Enzyme.Duplicated(x,p.gx),Enzyme.Duplicated(y,p.gy),
        Enzyme.Duplicated(p.work,p.shadow),Enzyme.Const(p.metadata),Enzyme.Const(p.backend))
    observer===nothing || observer(:after,:energy_gradient)
    return nothing
end

function whole_energy(p,x=p.x,y=p.y)
    whole_energy!(p.result,x,y,p.work,p.metadata,p.backend)
    CUDA.synchronize()
    return only(Array(p.result))
end

function whole_action!(out,p,x=p.x,y=p.y)
    whole_gradient!(p,x,y)
    out .= complex.(p.gx,p.gy)./(2*p.metadata.weight.*p.metadata.column_n)
    return nothing
end

function whole_rhs!(dx,dy,x,y,p,hbar;observer=nothing)
    whole_gradient!(p,x,y;observer)
    # Metric conversion is not a density/mean-field derivative. Avoid a new
    # repeated occupation allocation at each RHS by using a simple GPU kernel.
    observer===nothing || observer(:before,:metric_conversion)
    CUDA.@cuda threads=p.metadata.threads blocks=cld(length(x),p.metadata.threads) rhs_kernel!(dx,dy,p.gx,p.gy,p.metadata.n,p.metadata.weight,hbar)
    observer===nothing || observer(:after,:metric_conversion)
    return nothing
end
function rhs_kernel!(dx,dy,gx,gy,n,w,hbar)
    i = point_index()
    if i <= length(gx)
        k = div(i-1,2*size(gx,1))+1
        @inbounds begin
            scale = 2*w*n[k]*hbar
            dx[i],dy[i] = gy[i]/scale,-gx[i]/scale
        end
    end
    return nothing
end

owned_bytes(p) = sum(sizeof(eltype(a))*length(a) for a in
    (p.x,p.y,p.gx,p.gy,p.result,p.seed,values(p.work)...,values(p.shadow)...,
     p.metadata.n,p.metadata.column_n,p.metadata.species,p.metadata.kernel,p.metadata.spectrum,
     p.metadata.density_first,p.metadata.density_second,p.metadata.density_species))

end
