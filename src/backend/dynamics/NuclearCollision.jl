module NuclearCollision

using LinearAlgebra
using ..StaticHF: lowdin!
export collision_kinematics, embed_oxygen_pair, boost_oxygen_pair!, collision_geometry,
       collision_observables, collision_boundary_fractions, density_slice, gram_error, OXYGEN_PAIR_GROUPS

const OXYGEN_PAIR_GROUPS = (1:16,17:32)

"""Two equal, spherical 16O nuclei at (+/-R/2,0,0), on an incoming Coulomb orbit.

E and b are asymptotic CM energy and impact parameter. L/hbar=b*p_infinity/hbar.
The incoming direction at finite R need not equal the asymptotic beam direction.
This constructs the point-charge continuum orbit, not a discrete-EDF energy fit.
"""
function collision_kinematics(energy,b,separation,kappa,e2)
    all(isfinite,(energy,b,separation,kappa,e2)) && energy>0 && b>=0 && separation>0 &&
        kappa>0 && e2>0 || error("Invalid collision parameters")
    a,z=16,8
    coulomb=z*z*e2/separation
    ell=b*sqrt(a*energy/(2*kappa))
    kt=ell/(a*separation)
    kr2=(energy-coulomb)/(2*a*kappa)-kt^2
    kr2>0 || error("Initial separation is inside the classical radial turning point")
    left=[sqrt(kr2),-kt,0.0]
    return Dict{String,Any}("ecm_infinity_mev"=>energy,"impact_parameter_infinity_fm"=>b,
        "initial_separation_fm"=>separation,"point_coulomb_mev"=>coulomb,
        "relative_kinetic_mev"=>energy-coulomb,"orbital_Lz_hbar"=>ell,
        "left_center_fm"=>[-separation/2,0.,0.],"right_center_fm"=>[separation/2,0.,0.],
        "left_wavevector_fm_minus1"=>left,"right_wavevector_fm_minus1"=>-left,
        "convention"=>"incoming point-Coulomb orbit; separation along x; L along +z")
end

"""Zero-pad two copies, keeping neutron columns together, without periodic wrap.

Only grid-aligned translations are accepted. Reject clipping even of the source
box. Antisymmetrization within each species is performed after the two boosts.
"""
function embed_oxygen_pair(state,source_shape,target_shape,h,separation)
    size(state)==(prod(source_shape),2,16) || error("Expected all 16 oxygen spinors")
    length(source_shape)==length(target_shape)==length(h)==3 || error("Three axes required")
    all(isfinite,state) && all(v->isfinite(v)&&v>0,h) || error("Invalid state/grid")
    output=zeros(ComplexF64,prod(target_shape),2,32)
    src=reshape(state,source_shape...,2,16);dst=reshape(output,target_shape...,2,32)
    for (fragment,center) in enumerate((-separation/2,separation/2))
        shifts=[(target_shape[d]-source_shape[d])/2+(d==1 ? center/h[1] : 0.) for d in 1:3]
        all(s->abs(s-round(s))<1e-10,shifts) || error("Grid-aligned translations required")
        offsets=round.(Int,shifts)
        all(d->0<=offsets[d] && offsets[d]+source_shape[d]<=target_shape[d],1:3) ||
            error("Source box would be clipped; enlarge the collision box")
        ranges=ntuple(d->offsets[d]+1:offsets[d]+source_shape[d],3)
        for species in 0:1
            from=8*species+1:8*species+8
            to=16*species+8*(fragment-1)+1:16*species+8*fragment
            dst[ranges...,1:2,to].=src[:,:,:,1:2,from]
        end
    end
    output
end

function boost_oxygen_pair!(state,shape,h,kinematics)
    size(state)==(prod(shape),2,32) || error("Expected 32 collision spinors")
    for (fragment,key) in enumerate(("left","right"))
        k=kinematics[key*"_wavevector_fm_minus1"];center=kinematics[key*"_center_fm"]
        phase=[cis(sum(k[d]*((i[d]-1-(shape[d]-1)/2)*h[d]-center[d]) for d in 1:3)) for i in CartesianIndices(shape)]
        for q in 0:1
            columns=16*q+8*(fragment-1)+1:16*q+8*fragment
            view(state,:,:,columns).*=reshape(phase,:,1,1)
        end
    end
    # Both sets now belong to a single Slater determinant. No retraction is
    # inserted during the subsequent TDHF evolution.
    lowdin!(reshape(state,:,32),OXYGEN_PAIR_GROUPS,prod(h);polish=true)
    state
end

function gram_error(state,weight;groups=OXYGEN_PAIR_GROUPS)
    x=reshape(state,:,size(state,3))
    maximum(maximum(abs,weight.*Array(view(x,:,g)'*view(x,:,g))-I) for g in groups)
end

function collision_geometry(shape,h;edge_cells=4)
    length(shape)==length(h)==3 && all(d->shape[d]>2*edge_cells && h[d]>0,1:3) || error("Invalid observation grid")
    xyz=ntuple(d->vec([((i[d]-1)-(shape[d]-1)/2)*h[d] for i in CartesianIndices(shape)]),3)
    edge=vec([any(d->i[d]<=edge_cells || i[d]>shape[d]-edge_cells,1:3) for i in CartesianIndices(shape)])
    faces=ntuple(6) do f
        d=(f+1)÷2
        vec([isodd(f) ? i[d]<=edge_cells : i[d]>shape[d]-edge_cells for i in CartesianIndices(shape)])
    end
    center=vec([all(d->abs(xyz[d][LinearIndices(shape)[i]])<=h[d]/2+1e-12,1:3) for i in CartesianIndices(shape)])
    (;shape,h,xyz,edge,faces,center,weight=prod(h))
end

"""Per-face fractions of ALL particles. Edges/corners overlap between faces."""
function collision_boundary_fractions(rho,g)
    size(rho)==(prod(g.shape),2) || error("Boundary density dimensions")
    all(isfinite,rho) && minimum(rho)>=0 || error("Invalid boundary density")
    total=vec(sum(rho;dims=2));number=sum(total)
    number>0 || error("Missing particles")
    result=Dict{String,Any}("edge_fraction"=>sum(total[g.edge])/number)
    for (f,label) in enumerate(("x_minus","x_plus","y_minus","y_plus","z_minus","z_plus"))
        result[label*"_fraction"]=sum(total[g.faces[f]])/number
    end
    result
end

function collision_observables(rho,current,spin,g,hbar)
    size(rho)==(prod(g.shape),2) && size(current)==size(spin)==(prod(g.shape),3,2) || error("Density dimensions")
    all(isfinite,rho) && all(isfinite,current) && all(isfinite,spin) && minimum(rho)>=0 || error("Nonfinite/negative densities")
    total=vec(sum(rho;dims=2));numbers=g.weight.*vec(sum(rho;dims=1));number=sum(numbers)
    minimum(numbers)>0 || error("Missing particles")
    center=[g.weight*dot(c,total)/number for c in g.xyz]
    xyz=ntuple(d->g.xyz[d].-center[d],3);x,y,z=xyz
    rms=sqrt(g.weight*dot(x.^2+y.^2+z.^2,total)/number)
    q20=g.weight*dot(2 .*x.^2-y.^2-z.^2,total)
    j=dropdims(sum(current;dims=3);dims=3)
    momentum=hbar*g.weight.*vec(sum(j;dims=1))
    orbital=g.weight.*[dot(y,j[:,3])-dot(z,j[:,2]),dot(z,j[:,1])-dot(x,j[:,3]),dot(x,j[:,2])-dot(y,j[:,1])]
    angular=orbital+0.5*g.weight.*vec(sum(spin;dims=(1,3)))
    # Fixed x hemispheres are a geometric diagnostic, not fragment assignment.
    # Even a fused nucleus has a nonzero value; never use this as a fusion flag.
    left=x.<0;right=.!left
    masses=[g.weight*sum(total[mask]) for mask in (left,right)]
    centers=[[g.weight*dot(c[mask],total[mask])/m for c in xyz] for (mask,m) in zip((left,right),masses)]
    Dict{String,Any}("neutrons"=>numbers[1],"protons"=>numbers[2],"rms_fm"=>rms,
        "q20_x_fm2"=>q20,"center_x_fm"=>center[1],"center_y_fm"=>center[2],"center_z_fm"=>center[3],
        "edge_fraction"=>sum(total[g.edge])/sum(total),"central_density_fm3"=>sum(total[g.center])/count(g.center),
        "hemisphere_distance_fm"=>norm(centers[2]-centers[1]),
        ("momentum_"*string(d)*"_mev_c"=>momentum[i] for (i,d) in enumerate((:x,:y,:z)))...,
        ("angular_"*string(d)*"_hbar"=>angular[i] for (i,d) in enumerate((:x,:y,:z)))...)
end

"""Species-resolved Float32 central plane (average middle planes if even)."""
function density_slice(rho,shape;plane=:xy)
    size(rho)==(prod(shape),2) || error("Density shape mismatch")
    axis=plane===:xy ? 3 : plane===:xz ? 2 : plane===:yz ? 1 : error("Unknown density plane")
    r=reshape(rho,shape...,2);lo=div(shape[axis]+1,2);hi=div(shape[axis],2)+1
    Float32.((selectdim(r,axis,lo)+selectdim(r,axis,hi))./2)
end
end
