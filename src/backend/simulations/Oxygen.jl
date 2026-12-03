# The numerical kernels and solvers are the existing production implementation.
# This file adds collision assembly, measurements and bounded density output.

function collision_action_gate(p,c;paths=(:B,:C))
    results=Dict{String,Any}();previous=nothing
    for path in paths
        out=similar(p.x,ComplexF64);gpu_tdhf_action!(out,p;path)
        all(isfinite,out) || error("Nonfinite $path Hamiltonian action")
        host=Array(out)
        if previous!==nothing
            err=maximum(abs,host-previous);scale=maximum(abs,previous)
            results["maximum_action_difference_mev_fm_minus3half"]=err
            err<=c["action_absolute_tolerance"]+c["action_relative_tolerance"]*scale || error("AD/manual initial collision action disagreement")
        end
        previous=host
    end
    results["paths"]=string.(collect(paths));results
end

function oxygen_hf(directory,c,parameters,charge;action_path=:A,initial_state=nothing,profile=full_profile(parameters,charge,Symbol(c["profile"])),sync=()->CUDA.synchronize(),check_memory=()->nothing)
    cfg=with_launch_defaults(orbital_config(c;hf=true));shape=Tuple(cfg["grid_shape"]);h=Tuple(cfg["spacings_fm"])
    initial=isnothing(initial_state) ? oxygen16_state(shape,h,c["oscillator_width_fm"]) : initial_state
    p=gpu_hf_problem(initial,cfg,profile,c["preconditioner_shift_mev"];allocate_structured_edf=action_path!==:A)
    check_memory()
    energy,action! = if action_path===:A
        whole_hf_operators(initial,cfg,profile,p.coulomb_kernel)
    else
        (x->gpu_hf_energy!(p,x),(out,x)->gpu_hf_action!(out,p,x;path=action_path))
    end
    function observe(row,x,hx)
        check_memory()
        if row["iteration"]%20==0
            println("16O HF iteration ",row["iteration"]," E=",row["energy_mev"]," residual=",row["residual_max_mev"]);flush(stdout)
        end
    end
    result=minimize!(p.x,energy,action!,
        (out,r)->gpu_hf_precondition!(out,p,r),(1:8,9:16),p.weight,c["solver"];observe)
    state=reshape(Array(p.x),prod(shape),2,16)
    rho=Array(species_density(p.x,(1:8,9:16)))
    obs=density_observables(rho,shape,h;edge_cells=c["edge_cells"])
    report=Dict{String,Any}("status"=>result.status,"history"=>result.history,"observables"=>obs,
        "energy_mev"=>energy(p.x),"path"=>string(action_path),"shape"=>collect(shape))
    write_toml(joinpath(directory,"hf.toml"),report)
    result.status=="converged" || error("16O HF did not converge; inspect hf.toml")
    maximum(obs["edge_particle_fractions"])<=c["maximum_hf_edge_fraction"] || error("16O tails reach the source box boundary")
    sync()
    return state,report
end

function write_collision_frame(directory,rho,shape,step,time)
    filename="density-"*lpad(string(step),8,'0')*".f32"
    path=joinpath(directory,"frames",filename);a=density_slice(rho,shape)
    open(path*".tmp","w") do io
        write(io,a)==sizeof(a) || error("Short density-frame write")
    end
    mv(path*".tmp",path;force=true)
    Dict{String,Any}("file"=>"frames/"*filename,"step"=>step,"time_fm_c"=>time,
        "bytes"=>sizeof(a),"sha256"=>bytes2hex(open(sha256,path)))
end

function write_collision_terminal_planes(directory,rho,shape,step,time)
    mkpath(joinpath(directory,"diagnostics"))
    planes=Dict{String,Any}[]
    for plane in (:xz,:yz)
        filename="diagnostics/final-"*string(plane)*".f32";path=joinpath(directory,filename)
        a=density_slice(rho,shape;plane)
        open(path*".tmp","w") do io
            write(io,a)==sizeof(a) || error("Short terminal-plane write")
        end
        mv(path*".tmp",path;force=true)
        push!(planes,Dict("file"=>filename,"plane"=>string(plane),"step"=>step,"time_fm_c"=>time,
            "shape"=>collect(size(a)),"dtype"=>"little_endian_float32",
            "layout"=>"Fortran_"*string(plane)*"_species","bytes"=>sizeof(a),
            "sha256"=>bytes2hex(open(sha256,path))))
    end
    planes
end

function oxygen_local_evolution(state,cfg,profile,kernel,path,gate_paths)
    p=gpu_tdhf_problem(state,cfg,profile,kernel)
    gate=collision_action_gate(p,cfg;paths=gate_paths)
    function observe()
        e=gpu_tdhf_energy!(p)
        base=p.edf.nuclear.base;buffers=p.edf.nuclear.buffers
        return e,Array(base.buffers.rho),Array(buffers.current),Array(base.buffers.spin)
    end
    rhs! = path === :C ? ((dx,dy,x,y)->GPUOptimizedEDF.gpu_optimized_rhs!(dx,dy,x,y,p;path=:C)) :
        ((dx,dy,x,y)->gpu_tdhf_rhs!(dx,dy,x,y,p;path))
    bytes=gpu_full_workspace_bytes(p.edf)
    persistent=bytes+sum(sizeof(eltype(a))*length(a) for a in (p.x,p.y,p.n,values(p.work)...))
    return (;p,gate,rhs!,observe,edf_bytes=bytes,persistent_bytes=persistent)
end

function run_oxygen_collision(directory,c,parameters,charge,hfstate,hfreport,case_name;
        path=:A,gate_paths=(:B,:C),profile=full_profile(parameters,charge,Symbol(c["profile"])),sync=()->CUDA.synchronize(),keep_final_state=false,backend="gpu")
    validate_collision_config(c);haskey(c["cases"],case_name) || error("Unknown collision case")
    boundary_policy=get(c,"boundary_policy","stop")
    path in (:A,:B,:C) || error("Unknown evolution path")
    path===:A && (backend!="gpu" || get(hfreport,"path","")!="A" || hfreport["status"]!="converged") &&
        error("Whole-orbital oxygen evolution requires converged GPU A oxygen HF")
    cfg=with_launch_defaults(orbital_config(c));shape=Tuple(cfg["grid_shape"]);h=Tuple(cfg["spacings_fm"])
    profile.kinetic[1]==profile.kinetic[2] || error("Current equal-mass boost expects equal n/p kinetic coefficients")
    spec=c["cases"][case_name]
    kin=collision_kinematics(spec["ecm_mev"],spec["impact_parameter_fm"],c["initial_separation_fm"],profile.kinetic[1],profile.cc.e2)
    state=embed_oxygen_pair(hfstate,Tuple(c["hf_grid_shape"]),shape,h,c["initial_separation_fm"])
    boost_oxygen_pair!(state,shape,h,kin)
    kernel=gpu_selected_coulomb_kernel(shape,h,c["coulomb_kernel"])
    evolution=path===:A ? oxygen_whole_evolution(state,cfg,profile,kernel) :
        oxygen_local_evolution(state,cfg,profile,kernel,path,gate_paths)
    p=evolution.p;gate=evolution.gate
    initial_gram=gram_error(state,prod(h));initial_gram<=c["solver"]["gram_tolerance"] || error("Initial collision Gram error")
    geom=collision_geometry(shape,h;edge_cells=c["edge_cells"])
    frames=Dict{String,Any}[];mkpath(joinpath(directory,"frames"))
    persistent_bytes=evolution.persistent_bytes
    println("Persistent EDF + state + RK arrays: ",round(persistent_bytes/1024^3;digits=3),
        " GiB (excludes temporary arrays, FFT plans and allocator pool)");flush(stdout)
    report=Dict{String,Any}("schema_version"=>1,"status"=>"running","case"=>case_name,"backend"=>backend,
        "path"=>string(path),"config"=>cfg,"initial_kinematics"=>kin,"initial_action_comparison"=>gate,
        "initial_gram_error"=>initial_gram,"hf_energy_mev"=>hfreport["energy_mev"],"frames"=>frames,
        "frame_shape"=>[shape[1],shape[2],2],"frame_dtype"=>"little_endian_float32",
        "frame_layout"=>"Fortran_x_y_species","plane"=>"z=0, average of adjacent planes",
        "external_comparison_verified"=>false,"fusion_identified"=>false,
        "official_sv_bas_case_reproduced"=>false,"whole_gpu_energy_ad"=>(path===:A),"hf_path"=>get(hfreport,"path","unspecified"),
        "density_frames_are_visualization_only"=>true,"requested_duration_fm_c"=>c["duration_fm_c"],
        "rhs_evaluations"=>0,"completed_time_fm_c"=>0.,"persistent_edf_array_bytes"=>evolution.edf_bytes,
        "persistent_edf_state_rk_array_bytes"=>persistent_bytes,
        "boundary_policy"=>boundary_policy,
        "boundary_monitor"=>Dict{String,Any}("threshold_fraction"=>c["maximum_edge_fraction"],
            "threshold_exceeded"=>false,"maximum_fraction"=>0.,"observations_above_threshold"=>0),
        "boundary_diagnostics"=>Dict{String,Any}("file"=>"boundary.tsv","columns"=>boundary_columns,
            "faces_overlap"=>true,"terminal_slices"=>Dict{String,Any}[]))
    reportfile=joinpath(directory,"collision.toml");write_toml(reportfile,report)
    dt=c["dt_fm_c"];steps=round(Int,c["duration_fm_c"]/dt)
    every=round(Int,c["observation_interval_fm_c"]/dt);frame_every=round(Int,c["frame_interval_fm_c"]/dt)
    log_every=round(Int,c["log_interval_fm_c"]/dt)
    energy0=0.;number0=zeros(2);calls=Ref(0);last_frame=-1
    function rhs!(dx,dy,x,y)
        evolution.rhs!(dx,dy,x,y);calls[]+=1
    end
    sync();started=time_ns()
    try
        open(joinpath(directory,"boundary.tsv"),"w") do bio
            println(bio,"# ",join(boundary_columns,'\t'))
        open(joinpath(directory,"observables.tsv"),"w") do io
            println(io,"# ",join(observation_columns,'\t'))
            for step in 0:steps
                step>0 && rk4_step!(p.x,p.y,rhs!,p.work,dt)
                step%every==0 || step==steps || continue
                e,rho,current,spin=evolution.observe()
                row=collision_observables(rho,current,spin,geom,p.hbar)
                row["energy_mev"]=e;row["time_fm_c"]=step*dt
                # Small 16x16 Gram matrices return to the host, not all orbitals.
                row["gram_error"]=gram_error(reshape(complex.(p.x,p.y),size(state)),p.weight)
                all(isfinite,values(row)) || error("Nonfinite collision observation")
                boundary=collision_boundary_fractions(rho,geom);boundary["time_fm_c"]=step*dt
                boundary["edge_fraction"]==row["edge_fraction"] || error("Boundary union disagrees with observation")
                if step==0
                    energy0=e;number0=[row["neutrons"],row["protons"]]
                    report["initial_observation"]=row
                    report["actual_initial_ecm_mev"]=e-2*hfreport["energy_mev"]
                    report["initial_ecm_difference_mev"]=report["actual_initial_ecm_mev"]-spec["ecm_mev"]
                end
                println(io,join([repr(row[k]) for k in observation_columns],'\t'));flush(io)
                println(bio,join([repr(boundary[k]) for k in boundary_columns],'\t'));flush(bio)
                report["boundary_diagnostics"]["last_observation"]=boundary
                exceeded=row["edge_fraction"]>c["maximum_edge_fraction"]
                monitor=report["boundary_monitor"]
                monitor["maximum_fraction"]=max(monitor["maximum_fraction"],row["edge_fraction"])
                if exceeded
                    monitor["observations_above_threshold"]+=1
                    if !monitor["threshold_exceeded"]
                        monitor["threshold_exceeded"]=true
                        monitor["first_time_fm_c"]=step*dt
                        monitor["first_fraction"]=row["edge_fraction"]
                        if boundary_policy=="warn"
                            println("WARNING: Boundary threshold exceeded at t=",step*dt,
                                " fm/c; union=",row["edge_fraction"],"; threshold=",c["maximum_edge_fraction"],
                                "; continuing to ",c["duration_fm_c"]," fm/c. Boundary effects remain unverified.")
                            flush(stdout)
                        end
                    end
                end
                report["completed_time_fm_c"]=step*dt;report["rhs_evaluations"]=calls[];report["last_observation"]=row
                if step%frame_every==0 || step==steps
                    push!(frames,write_collision_frame(directory,rho,shape,step,step*dt));last_frame=step
                end
                if step==steps || (exceeded && boundary_policy=="stop")
                    report["boundary_diagnostics"]["terminal_slices"]=write_collision_terminal_planes(directory,rho,shape,step,step*dt)
                end
                de=abs(e-energy0)/32;dn=maximum(abs.([row["neutrons"],row["protons"]]-number0))
                if step%log_every==0 || step==steps
                    sync();elapsed=(time_ns()-started)/1e9
                    remaining=step>0 ? elapsed*(steps-step)/step : 0.
                    println("collision ",case_name," path=",path," t=",step*dt,"/",c["duration_fm_c"],
                        " E=",e," dE/A=",de," edge=",row["edge_fraction"]," estimated_remaining_s=",round(remaining))
                    flush(stdout)
                end
                write_toml(reportfile,report)
                abs(report["initial_ecm_difference_mev"])<=c["maximum_initial_ecm_difference_mev"] || error("Discrete initial energy differs from requested asymptotic energy; inspect initialization")
                de<=c["maximum_energy_drift_per_particle_mev"] && dn<=c["maximum_particle_number_drift"] &&
                    row["gram_error"]<=c["maximum_gram_error"] || error("Collision conservation guard exceeded")
                if exceeded && boundary_policy=="stop"
                    last_frame==step || push!(frames,write_collision_frame(directory,rho,shape,step,step*dt))
                    println("Boundary stop at t=",step*dt," fm/c; union=",row["edge_fraction"],
                        "; ",join([k*"="*string(boundary[k]) for k in boundary_columns[3:end]],", "),
                        " (face regions overlap)");flush(stdout)
                    report["status"]="stopped_at_boundary";break
                end
            end
        end
        end
        if report["status"]=="running"
            calls[]==4*steps || error("Incorrect RK4 call count")
            report["status"]="completed"
        end
        if keep_final_state
            statefile=joinpath(directory,"final.c128");a=reshape(complex.(Array(p.x),Array(p.y)),size(state))
            open(io->write(io,a),statefile,"w")==sizeof(a) || error("Short final-state write")
            report["final_state"]=Dict("file"=>"final.c128","sha256"=>bytes2hex(open(sha256,statefile)),"shape"=>collect(size(a)))
        end
    catch err
        report["status"]="failed";report["error"]=sprint(showerror,err);rethrow()
    finally
        sync();report["evolution_seconds_including_observations"]=(time_ns()-started)/1e9
        write_toml(reportfile,report)
    end
    report
end
