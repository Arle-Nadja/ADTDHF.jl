# An additional energy density in MeV fm^-3. Set C_extra (MeV fm^3) in the force parameter file.
isovector_energy(rho_n, rho_p, coupling) = coupling * (rho_n - rho_p)^2

function isovector_partials(rho_n, rho_p, coupling)
    neutron_field = 2 * coupling * (rho_n - rho_p)
    return neutron_field, -neutron_field
end

# The last expression is a factory that receives the force parameters.
parameters -> LocalDensityTerm(isovector_energy, Float64(parameters["C_extra"]); partials=isovector_partials)
