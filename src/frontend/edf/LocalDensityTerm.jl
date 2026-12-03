module LocalDensityTerms

export LocalDensityTerm, with_local_term, has_manual_fields

"""Add energy(rho_n, rho_p, parameters) to the energy density.

The optional partials function returns (dE/drho_n, dE/drho_p) for an
independent manual comparison. The functions and parameters must be GPU-compatible.
"""
struct LocalDensityTerm{F,P,D}
    energy::F
    parameters::P
    partials::D
end

LocalDensityTerm(energy, parameters; partials=nothing) = LocalDensityTerm(energy, parameters, partials)

struct ExtendedLocal{C,T}
    base::C
    term::T
end

with_local_term(base, ::Nothing) = base
with_local_term(base, term::LocalDensityTerm) = ExtendedLocal(base,term)
has_manual_fields(::Nothing) = true
has_manual_fields(term::LocalDensityTerm) = !isnothing(term.partials)

end
