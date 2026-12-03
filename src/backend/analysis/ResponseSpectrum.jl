module ResponseSpectrum
export strength_spectrum, spectrum_from_trajectories, write_spectrum
using TOML

"""S(E) for psi'=exp(+i eta Q)psi and a TOTAL moment Q in fm^2.

operator selects the explicit normalization label, not an extra scale factor:
monopole=sum(r^2), quadrupole=sum(2z^2-x^2-y^2) for one Cartesian component.
For isovector_dipole_z the total moment is in fm, eta in fm^-1 and S in
fm^2/MeV; its result uses strength_fm2_per_mev instead of the fm^4 key.

S = (pi*hbar*eta)^-1 integral (Qkick-Qcontrol)*sin(E*t/hbar)*window dt.
Composite trapezoids use both endpoints. No FFT padding, clipping or detrend.
The exponential gamma is a Lorentzian FWHM in MeV, not a time decay rate.
"""
function strength_spectrum(times,delta_q,eta,hbar,settings;operator="monopole")
    operator in ("monopole","quadrupole","isovector_dipole_z") || error("Unknown response operator")
    dipole=operator=="isovector_dipole_z"
    length(times)==length(delta_q)>=3 || error("Incomplete time trace")
    all(isfinite,times) && all(isfinite,delta_q) && times[1]==0. || error("Invalid time trace")
    isfinite(eta) && eta!=0 && isfinite(hbar) && hbar>0 || error("Invalid kick/time units")
    dt=times[2]-times[1];duration=times[end]
    dt>0 && all(i->isapprox(times[i],(i-1)*dt;atol=1e-10,rtol=1e-12),eachindex(times)) || error("Nonuniform time sampling")
    emin,emax,de=(settings[k] for k in ("energy_min_mev","energy_max_mev","energy_step_mev"))
    all(isfinite,(emin,emax,de)) && 0<=emin<emax && de>0 || error("Invalid energy grid")
    emax<pi*hbar/dt || error("Energy exceeds sampling Nyquist bound")
    count=round(Int,(emax-emin)/de)
    isapprox(emin+count*de,emax;atol=1e-10,rtol=0) || error("Nonintegral energy grid")
    gamma=settings["exponential_fwhm_mev"];power=settings["cosine_power"]
    gamma isa Real && isfinite(gamma) && gamma>0 && power isa Integer && power>0 || error("Invalid window")
    energy=[Float64(emin+i*de) for i in 0:count]
    raw=Float64.(delta_q)./eta
    windows=Dict("exponential"=>exp.(-gamma.*times./(2*hbar)),"cosine"=>cos.(pi.*times./(2*duration)).^power,"none"=>ones(length(times)))
    spectra=Dict{String,Any}()
    for name in ("exponential","cosine","none")
        weighted=raw.*windows[name];weighted[1]/=2;weighted[end]/=2
        spectra[name]=[dt*sum(weighted.*sin.(e.*times./hbar))/(pi*hbar) for e in energy]
    end
    result=Dict("energy_mev"=>energy,(dipole ? "strength_fm2_per_mev" : "strength_fm4_per_mev")=>spectra,"primary_window"=>"exponential",
        "exponential_fwhm_mev"=>gamma,"cosine_power"=>power,"duration_fm_c"=>duration,"sample_interval_fm_c"=>dt,
        "nominal_energy_bin_mev"=>2*pi*hbar/duration,"sampling_nyquist_mev"=>pi*hbar/dt,
        "display_energy_step_is_resolution"=>false,"kick_sign"=>eta>0 ? 1 : -1,
        "moment_normalization"=>(dipole ? "total_Dz_(N/A)_sum_proton_z_minus_(Z/A)_sum_neutron_z_fm; single_Cartesian_component; no electric_charge, spherical_harmonic, per_particle or three_component_factor" : operator=="monopole" ? "total_Q_sum_r_squared_fm2; no per-particle or spherical-harmonic factor" :
            "total_Q20_sum_2z_squared_minus_x_squared_minus_y_squared_fm2; single_Cartesian_component; no per-particle, spherical-harmonic or five-component factor"),
        "transform"=>"positive_sine_composite_trapezoid; control_subtracted; no clipping, detrend or zero padding",
        "hbar_c_mev_fm"=>hbar,"settings"=>settings)
    if dipole
        result["moment_units"]="fm";result["eta_units"]="fm^-1";result["strength_units"]="fm^2/MeV"
    end
    result
end

function spectrum_from_trajectories(trajectories,c)
    op=only(c["operators"])
    op in ("monopole","quadrupole") || error("Unknown response operator")
    control=trajectories["control"];excited=trajectories[op*"_b"]
    control["status"]==excited["status"]=="passed" || error("Incomplete trajectories")
    control["operator"]=="none" && control["eta_fm_minus2"]==0. && excited["operator"]==op || error("Operator mismatch")
    eta=only(c["kick_strengths_fm_minus2"])
    isfinite(eta) && eta!=0 && excited["eta_fm_minus2"]==eta && c["kick_sign"]==sign(eta) || error("Kick normalization mismatch")
    control["dt_fm_c"]==excited["dt_fm_c"]==only(c["time_steps_fm_c"]) || error("Evolution steps differ")
    times=[r["time_fm_c"] for r in control["history"]]
    times==[r["time_fm_c"] for r in excited["history"]] || error("Control/sample times differ")
    times[end]==c["duration_fm_c"] && length(times)==round(Int,c["duration_fm_c"]/c["observation_interval_fm_c"])+1 || error("Partial observation window")
    delta=[a["multipole_moments_fm2"][op]-b["multipole_moments_fm2"][op] for (a,b) in zip(excited["history"],control["history"])]
    result=strength_spectrum(times,delta,eta,c["hbar_c_mev_fm"],c["spectrum"];operator=op)
    result["times_fm_c"]=times;result["control_subtracted_total_moment_fm2"]=delta
    result["eta_fm_minus2"]=eta;result["operator"]=op;result["particles"]=40
    return result
end

function write_spectrum(directory,spectrum)
    dipole=haskey(spectrum,"strength_fm2_per_mev")
    dipole != haskey(spectrum,"strength_fm4_per_mev") || error("Ambiguous spectrum units")
    key=dipole ? "strength_fm2_per_mev" : "strength_fm4_per_mev"
    unit=dipole ? "fm2" : "fm4"
    mkpath(directory)
    open(io->TOML.print(io,spectrum;sorted=true),joinpath(directory,"spectrum.toml"),"w")
    open(joinpath(directory,"strength.tsv"),"w") do io
        println(io,"energy_MeV\texponential_$(unit)_per_MeV\tcosine_$(unit)_per_MeV\tunwindowed_$(unit)_per_MeV")
        for (i,e) in enumerate(spectrum["energy_mev"])
            println(io,join((e,(spectrum[key][name][i] for name in ("exponential","cosine","none"))...), '\t'))
        end
    end
    return nothing
end
end
