function dipole_band(energy,strength)
    length(energy)==length(strength) && all(isfinite,strength) || error("Invalid strength curve")
    lo,hi = findfirst(==(10.0),energy),findfirst(==(30.0),energy)
    (isnothing(lo) || isnothing(hi)) && error("Missing band endpoints")
    m0,m1 = 0.0,0.0
    for i in lo:hi-1
        j = i+1
        half_width = (energy[j]-energy[i])/2
        m0 += half_width*(strength[i]+strength[j])
        m1 += half_width*(energy[i]*strength[i]+energy[j]*strength[j])
    end
    m0>0 && isfinite(m1) || error("Undefined signed band centroid")
    peak = argmax(strength)
    return (;peak_mev=energy[peak],height=strength[peak],m0,m1,centroid=m1/m0)
end

function dipole_evolution(ground,cfg,profile,kernel,::Val{:A})
    a = whole_orbital_problem(ground,cfg,profile,kernel)
    hbar = cfg["hbar_c_mev_fm"]
    rhs! = (dx,dy,x,y)->whole_rhs!(dx,dy,x,y,a,hbar)
    energy_density = ()->(whole_energy(a), Array(a.work.rho))
    return (;x=a.x,y=a.y,weight=a.metadata.weight,work=rk4_workspace(a.x,a.y),rhs!,energy_density,path=:A)
end

function dipole_evolution(ground,cfg,profile,kernel,::Val{:C})
    c = GPUOptimizedEDF.gpu_optimized_problem(ground,cfg,profile,kernel)
    rhs! = (dx,dy,x,y)->GPUOptimizedEDF.gpu_optimized_rhs!(dx,dy,x,y,c;path=:C)
    energy_density = ()->(gpu_tdhf_energy!(c), Array(c.edf.nuclear.base.buffers.rho))
    return (;x=c.x,y=c.y,weight=c.weight,work=c.work,rhs!,energy_density,path=:C)
end

function spectrum_observation!(a,spinors,coordinates,shape,h)
    energy,rho = a.energy_density()
    weight = a.weight
    moment = dipole_observables(rho,coordinates,weight,28,20)["dipole_moment_fm"]
    obs = StaticHF.density_observables(rho,shape,h)
    reshape(spinors,size(a.x)) .= complex.(a.x,a.y)
    gram_error = 0.0
    for cols in (1:28,29:48)
        z = view(spinors,:,cols)
        gram_error = max(gram_error,maximum(abs,weight.*Array(z'*z)-I))
    end
    return (;energy,moment,gram_error,numbers=obs["particle_numbers"],center=obs["matter_center_fm"],
        edge=maximum(obs["edge_particle_fractions"]))
end

function evolve_dipole_trace!(directory,label,a,work,spinors,cfg,coordinates)
    dt = cfg["dt_fm_c"]
    steps = round(Int,cfg["duration_fm_c"]/dt)
    stride = round(Int,cfg["observation_interval_fm_c"]/dt)
    dt>0 && stride>0 && steps>=2*stride && steps%stride==0 &&
        isapprox(steps*dt,cfg["duration_fm_c"]) && isapprox(stride*dt,cfg["observation_interval_fm_c"]) ||
        error("Time steps must resolve the observation grid and end on an observation")
    calls = Ref(0)
    function rhs!(dx,dy,x,y)
        a.rhs!(dx,dy,x,y)
        calls[] += 1
        return nothing
    end
    trace = Float64[]
    times = Float64[]
    shape,h = Tuple(cfg["grid_shape"]),Tuple(cfg["spacings_fm"])
    println("Starting ",label," dipole trajectory")
    open(joinpath(directory,label*"_"*string(a.path)*".csv"),"w") do io
        println(io,"step,time_fm_c,Dz_fm,energy_MeV,N,Z,energy_drift_MeV_per_particle,number_drift,gram_error,center_drift_fm,max_edge_fraction")
        initial = nothing
        for step in 0:steps
            step>0 && rk4_step!(a.x,a.y,rhs!,work,dt)
            step%stride==0 || continue
            obs = spectrum_observation!(a,spinors,coordinates,shape,h)
            step==0 && (initial=obs)
            energy_drift = abs(obs.energy-initial.energy)/48
            number_drift = maximum(abs,obs.numbers.-initial.numbers)
            center_drift = maximum(abs,obs.center.-initial.center)
            println(io,join((step,step*dt,obs.moment,obs.energy,obs.numbers...,energy_drift,
                number_drift,obs.gram_error,center_drift,obs.edge),','))
            flush(io)
            for (value,key) in ((energy_drift,"maximum_energy_drift_per_particle_mev"),
                    (number_drift,"maximum_particle_number_drift"),(center_drift,"maximum_center_change_fm"),
                    (obs.gram_error,"maximum_gram_error"),(obs.edge,"maximum_edge_particle_fraction"))
                isfinite(value) && value<=cfg[key] || error("$label step $step: $key exceeded ($value)")
            end
            isfinite(obs.moment) && maximum(abs,obs.numbers.-(28,20))<=cfg["maximum_particle_number_drift"] ||
                error("Invalid $label moment or number at step $step")
            push!(times,step*dt)
            push!(trace,obs.moment)
            if step>0 && step%2000==0
                a.path === :A && WholeADLaunch.tape_release_stats().live_arrays != 0 && error("Unreleased AD replay storage")
                println(label," step ",step," / ",steps)
            end
        end
    end
    calls[]==4*steps && length(trace)==stepsﾃｷstride+1 || error("Incomplete $label trajectory")
    return (;times,trace)
end

"""Construct the 48Ca starting determinant by static HF, then evolve control and kicked copies."""
function calcium_dipole(directory,config,parameters,charge;path=:A,hf_path=:B,initial_state=nothing)
    config = with_launch_defaults(config)
    shape, h = Tuple(config["grid_shape"]), Tuple(config["spacings_fm"])
    config["species"] == vcat(fill(1,28),fill(2,20)) || error("48Ca requires 28 neutron and 20 proton orbitals")
    profile = full_profile(parameters,charge,Symbol(config["profile"]))
    ground, kernel = calcium_ground_state(directory,config,profile,shape,h;path=hf_path,initial_state)
    return calcium_response(directory,config,profile,ground,kernel,path)
end

function calcium_response(directory,config,profile,ground,kernel,path)
    shape, h = Tuple(config["grid_shape"]), Tuple(config["spacings_fm"])
    GC.gc(true)
    CUDA.reclaim()
    cfg = merge(config,Dict("dt_fm_c"=>only(config["time_steps_fm_c"])))
    a = dipole_evolution(ground,cfg,profile,kernel,Val(path))
    coordinates = dipole_coordinates(shape,h)
    eta = only(cfg["kick_strengths_fm_minus1"])
    kicked = dipole_kick(ground,coordinates[:,3],eta,cfg["species"],28,20)
    work = a.work
    spinors = similar(a.x,ComplexF64,(2*prod(shape),48))
    control = evolve_dipole_trace!(directory,"control",a,work,spinors,cfg,coordinates)
    copyto!(a.x,reshape(real.(kicked),size(a.x)))
    copyto!(a.y,reshape(imag.(kicked),size(a.y)))
    excited = evolve_dipole_trace!(directory,"kicked",a,work,spinors,cfg,coordinates)
    control.times == excited.times || error("Control and kicked observation grids differ")
    delta = excited.trace .- control.trace
    maximum(abs,delta) >= cfg["minimum_response_signal_fm"] || error("Unresolved dipole response")
    spectrum = ResponseSpectrum.strength_spectrum(control.times,delta,eta,cfg["hbar_c_mev_fm"],
        cfg["spectrum"];operator="isovector_dipole_z")
    merge!(spectrum, Dict("times_fm_c"=>control.times, "control_subtracted_total_dipole_fm"=>delta,
        "eta_fm_minus1"=>eta, "operator"=>"isovector_dipole_z", "evolution_path"=>string(path)))
    energy = spectrum["energy_mev"]
    spectrum["resonance"] = Dict(window => Dict(string(k)=>v for (k,v) in pairs(dipole_band(energy,curve)))
        for (window,curve) in spectrum["strength_fm2_per_mev"])
    spectrum["centroid_band_mev"] = [10.0,30.0]
    ResponseSpectrum.write_spectrum(directory,spectrum)
    return spectrum
end

function calcium_ground_state(directory,config,profile,shape,h;path=:B,initial_state=nothing)
    path in (:A,:B,:C) || error("Unknown HF method")
    initial = isnothing(initial_state) ? calcium48_state(shape,h,config["oscillator_width_fm"]) : initial_state
    p = gpu_hf_problem(initial,config,profile,config["preconditioner_shift_mev"];allocate_structured_edf=path !== :A)
    energy_fn,action! = path === :A ? whole_hf_operators(initial,config,profile,p.coulomb_kernel) :
        (x->gpu_hf_energy!(p,x),(out,x)->gpu_hf_action!(out,p,x;path))
    solver = config["solver"]
    baseline = nothing
    for label in ("baseline", "refined")
        options = copy(solver)
        if label == "refined"
            options["residual_tolerance_mev"] = config["refined_residual_tolerance_mev"]
        end
        fit = minimize!(p.x, energy_fn, action!,
            (out,r)->gpu_hf_precondition!(out,p,r), CALCIUM48_GROUPS,p.weight,options)
        fit.status == "converged" || error("48Ca $label HF ended with $(fit.status)")
        obs = density_observables(Array(species_density(p.x,CALCIUM48_GROUPS)),shape,h)
        energy = last(fit.history)["energy_mev"]
        write_toml(joinpath(directory,"hf_"*label*".toml"),
            Dict("path"=>string(path),"status"=>fit.status,"energy_mev"=>energy,"observables"=>obs,"history"=>fit.history))
        if label == "baseline"
            baseline = (energy=energy,radii=obs["point_rms_radii_fm"])
        else
            abs(energy-baseline.energy)/48 <= config["refinement_energy_per_particle_tolerance_mev"] ||
                error("48Ca HF energy changed beyond its refinement tolerance")
            maximum(abs,obs["point_rms_radii_fm"] .- baseline.radii) <= config["refinement_radius_tolerance_fm"] ||
                error("48Ca HF radii changed beyond their refinement tolerance")
            maximum(obs["edge_particle_fractions"]) <= config["maximum_edge_particle_fraction"] ||
                error("48Ca HF density reaches the box boundary")
        end
    end
    return reshape(Array(p.x),prod(shape),2,48), p.coulomb_kernel
end
