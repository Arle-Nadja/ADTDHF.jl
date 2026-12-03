module IsovectorDipole
using LinearAlgebra
export dipole_coordinates,dipole_charges,dipole_kick,dipole_observables

function dipole_coordinates(shape,h)
    length(shape)==length(h)==3 && all(n->n isa Integer && n>=2,shape) || error("Invalid grid")
    all(d->isfinite(d)&&d>0,h) || error("Invalid spacings")
    hcat((vec([((i[a]-1)-(shape[a]-1)/2)*h[a] for i in CartesianIndices(Tuple(shape))]) for a in 1:3)...)
end

function dipole_charges(neutrons,protons)
    neutrons isa Integer && protons isa Integer && min(neutrons,protons)>0 || error("Positive integer particle counts required")
    (-protons/(neutrons+protons),neutrons/(neutrons+protons))
end

"""exp(+i eta e_q z), eta in fm^-1, e_n=-Z/A and e_p=N/A.

D_z=(N/A)sum_p z-(Z/A)sum_n z is one Cartesian component in fm.
No electric charge, spherical harmonic, per-particle factor or cutoff is used.
"""
function dipole_kick(state,z,eta,species,neutrons,protons)
    ndims(state)==3 && size(state,2)==2 && size(state,1)==length(z) || error("Spinor/coordinate shape")
    size(state,3)==length(species)==neutrons+protons || error("Retain all occupied spinors")
    count(==(1),species)==neutrons && count(==(2),species)==protons || error("Species counts differ")
    isfinite(eta) && all(isfinite,state) && all(isfinite,z) || error("Nonfinite kick")
    charges=dipole_charges(neutrons,protons)
    state .* reshape(cis.(eta.*z.*transpose([charges[q] for q in species])),length(z),1,length(species))
end

function dipole_observables(rho,coordinates,w,neutrons,protons)
    size(rho)==(size(coordinates,1),2) && size(coordinates,2)==3 || error("Density/coordinate shape")
    isfinite(w)&&w>0 && all(isfinite,rho) && all(>=(0),rho) && all(isfinite,coordinates) || error("Invalid density")
    charges=dipole_charges(neutrons,protons)
    numbers=w.*vec(sum(rho;dims=1));all(>(0),numbers) || error("Empty species")
    moments=w.*(transpose(coordinates)*rho)
    vector=moments*collect(charges)
    Dict("dipole_moment_fm"=>vector[3],"dipole_vector_fm"=>vector,
        "species_centers_fm"=>[moments[:,q]./numbers[q] for q in 1:2],
        "species_first_moments_fm"=>[moments[:,q] for q in 1:2])
end
end
