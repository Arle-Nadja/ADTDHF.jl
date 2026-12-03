"""Assemble the Skyrme EDF for both derivative implementations.

The profile selects the spin terms. The force file supplies all coupling parameters.
An optional local term contributes to the whole-orbital energy and to the manual
fields when its analytical partial derivatives are supplied.
"""
function full_profile(parameters, charge_parameters, profile; local_term=nothing)
    include_spin = profile == :force_central
    local_coupling = select_local_terms(local_couplings(parameters), :combined; include_spin)
    gradient = gradient_couplings(parameters)
    spin_gradient = spin_gradient_couplings(parameters, profile)
    coulomb = coulomb_couplings(charge_parameters)

    manual_local = manual_local_constants(parameters, :combined; include_spin)
    manual_spin = manual_spin_gradient_constants(parameters, :combined; profile)
    return (;
        profile, local_term,
        kinetic = Tuple(Float64.(parameters["kinetic_coefficients_mev_fm2"])),
        lc = with_local_term(local_coupling, local_term), gc = gradient, sc = spin_gradient, cc = coulomb,
        lm = with_local_term(manual_local, local_term), gm = manual_gradient_constants(parameters, :combined),
        sm = (;surface=Tuple(manual_spin.surface), kinetic=Tuple(manual_spin.kinetic), orbit=Tuple(manual_spin.orbit)),
        lterms = map(t -> select_local_terms(local_coupling,t), (:rho_t0,:spin_t0,:rho_t3,:spin_t3)),
        gterms = map(t -> select_gradient_terms(gradient,t), (:surface,:momentum)),
        sterms = map(t -> select_spin_gradient_terms(spin_gradient,t), (:surface,:kinetic,:orbit)),
    )
end
