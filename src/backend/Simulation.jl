# Host-side setup. The chosen RHS is bound before the RK4 loop.
function validate_inputs(input, term)
    options = input.options
    paths = evolution_paths(input.method)
    options["profile"] in ("reference_minimal", "force_central") || error("Unknown Skyrme profile")
    options["spatial_derivative"] == "finite_difference" || error("These workflows use finite differences")
    PeriodicFD3D.checked_fd_order(options["finite_difference_order"])
    length(options["spacings_fm"]) == 3 && all(x->isfinite(x) && x>0, options["spacings_fm"]) ||
        error("Specify three positive grid spacings")
    shape_key = input.example == "calcium-dipole" ? "grid_shape" : "hf_grid_shape"
    shape = options[shape_key]
    length(shape) == 3 && all(n->n isa Integer && n >= 6, shape) || error("Invalid HF grid")
    length(input.parameters["kinetic_coefficients_mev_fm2"]) == 2 &&
        all(x->isfinite(x) && x>0, input.parameters["kinetic_coefficients_mev_fm2"]) ||
        error("Specify positive neutron and proton kinetic coefficients")
    term isa Union{Nothing,LocalDensityTerm} && isbits(term) ||
        error("The local EDF term must contain GPU-compatible functions and immutable parameters")
    if (:C in paths || preparation_path(input) === :C) && !has_manual_fields(term)
        error("Manual calculation requires partials for the additional local density term")
    end
    if input.example == "oxygen-collision"
        validate_collision_config(options)
        haskey(options["cases"], input.collision_case) || error("Unknown collision case $(input.collision_case)")
    elseif input.example == "calcium-dipole"
        options["species"] == vcat(fill(1,28),fill(2,20)) && options["neutrons"] == 28 && options["protons"] == 20 &&
            length(options["occupations"]) == 48 && all(isone,options["occupations"]) ||
            error("The calcium dipole workflow requires the occupied spinors of 48Ca")
        eta = only(options["kick_strengths_fm_minus1"])
        isfinite(eta) && !iszero(eta) || error("Choose a finite, nonzero dipole kick")
        dt = only(options["time_steps_fm_c"])
        isfinite(dt) && dt > 0 || error("Choose a positive time step")
    end
    return nothing
end

function prepare_hf_seed(input, supplied)
    BLAS.set_num_threads(1)
    calcium = input.example == "calcium-dipole"
    options = input.options
    shape = Tuple(options[calcium ? "grid_shape" : "hf_grid_shape"])
    dims = (prod(shape), 2, calcium ? 48 : 16)
    if !isnothing(input.orbital_file)
        isnothing(supplied) || error("Specify either an orbital file or a Julia array")
        Base.ENDIAN_BOM == 0x04030201 || error("Orbital files require a little-endian host")
        filesize(input.orbital_file) == prod(dims)*sizeof(ComplexF64) || error("Wrong HF orbital file size")
        seed = open(io->read!(io, Array{ComplexF64}(undef,dims)), input.orbital_file)
    elseif !isnothing(supplied)
        size(supplied) == dims || error("Expected HF orbital dimensions $dims")
        seed = Array{ComplexF64,3}(supplied)
    else
        generator = calcium ? calcium48_state : oxygen16_state
        seed = generator(shape, Tuple(options["spacings_fm"]), options["oscillator_width_fm"])
    end
    size(seed) == dims && all(isfinite,seed) || error("Invalid HF seed")
    return seed
end

orbital_digest(seed) = bytes2hex(sha256(reinterpret(UInt8,vec(seed))))

function record_inputs(directory, input, seed, term)
    write_toml(joinpath(directory,"parameters.toml"),input.parameters)
    write_toml(joinpath(directory,"coulomb.toml"),input.coulomb)
    settings = Dict("method"=>string(input.method), "parameters"=>"parameters.toml", "coulomb"=>"coulomb.toml",
                    "hf_method"=>string(input.hf_method), "collision_case"=>input.collision_case)
    if !isnothing(input.orbital_file)
        settings["initial_orbitals"] = input.orbital_file
    end
    write_toml(joinpath(directory,"config.toml"),merge(input.options,Dict("calculation"=>settings)))
    write_toml(joinpath(directory,"initial_state.toml"),Dict(
        "shape"=>collect(size(seed)), "sha256"=>orbital_digest(seed), "workflow"=>input.example,
        "additional_local_term"=>isnothing(term) ? "none" : repr(term)))
end

function release_gpu_workspace()
    CUDA.synchronize()
    GC.gc(true)
    CUDA.reclaim()
end

function configure_gpu(paths, hf_path)
    CUDA.functional(true) || error("A functioning CUDA GPU is required")
    CUDA.device!(0)
    CUDA.allowscalar(false)
    if :A in paths || hf_path === :A
        heap = 512*1024^2
        if CUDA.limit(CUDA.LIMIT_MALLOC_HEAP_SIZE) < heap
            CUDA.limit!(CUDA.LIMIT_MALLOC_HEAP_SIZE,heap)
        end
        CUDA.limit(CUDA.LIMIT_MALLOC_HEAP_SIZE) >= heap || error("Insufficient AD device heap")
        WholeADLaunch.set_owned_tape_release!(true)
    end
end

# One CUDA driver reading before allocating orbitals; shared devices can fill up later.
function preflight_gpu_memory(input, local_term)
    stages = gpu_memory_phases(input; extra_local=!isnothing(local_term),
                               manual_reference=has_manual_fields(local_term))
    configure_gpu(evolution_paths(input.method), preparation_path(input))
    free, total = CUDA.memory_info()
    total > 0 && 0 <= free <= total || error("Invalid CUDA device capacity")
    status = gpu_memory_fit(stages,free)
    print_gpu_estimate(stages)
    gib(n) = round(n/1024.0^3; digits=3)
    device = CUDA.device()
    println("Selected GPU: ",CUDA.name(device),", total ",gib(total),
            " GiB, available at startup ",gib(free)," GiB: ",status)
    status === :insufficient && error("Estimated persistent arrays exceed available GPU memory; choose a smaller grid or a GPU with more free memory")
    if status === :tight
        @warn "Arrays fit but the estimated temporary reserve does not; the calculation may run out of GPU memory"
    end
    return Dict("device_uuid"=>string(CUDA.uuid(device)), "total_bytes"=>Int(total),
                "available_bytes_at_start"=>Int(free), "status"=>string(status),
                "phases"=>[Dict("phase"=>s.label,"path"=>string(s.path),
                                "persistent_bytes"=>s.persistent,"recommended_bytes"=>s.recommended) for s in stages])
end

function run_gpu_calculation(directory, input, profile, seed)
    # Physical inputs are shared. Launch geometry belongs to this backend.
    cfg = with_launch_defaults(input.options)
    paths = evolution_paths(input.method)
    hf_path = preparation_path(input)
    compare = input.method === :compare
    function output(path)
        dir = compare ? joinpath(directory,string(path)) : directory
        mkpath(dir)
        return dir
    end
    oxygen(dir, path) = oxygen_hf(dir,cfg,input.parameters,input.coulomb;
                                  action_path=path,initial_state=seed,profile)
    results = Dict{Symbol,Any}()
    if input.example == "oxygen-hf"
        for path in paths
            dir = output(path)
            _,results[path] = oxygen(dir,path)
            release_gpu_workspace()
        end
    elseif input.example == "oxygen-collision"
        state,hf = oxygen(directory,hf_path)
        release_gpu_workspace()
        for path in paths
            dir = output(path)
            results[path] = run_oxygen_collision(dir,cfg,input.parameters,input.coulomb,state,hf,
                                                  input.collision_case;path,profile,gate_paths=(path,))
            results[path]["status"] == "completed" || error("Collision stopped. See $dir/collision.toml")
            release_gpu_workspace()
        end
    else
        state,kernel = calcium_ground_state(directory,cfg,profile,Tuple(cfg["grid_shape"]),Tuple(cfg["spacings_fm"]);
                                           path=hf_path,initial_state=seed)
        release_gpu_workspace()
        for path in paths
            results[path] = calcium_response(output(path),cfg,profile,state,kernel,path)
            release_gpu_workspace()
        end
    end
    if compare
        write_comparison(directory,input.example,results[:A],results[:C])
    end
    return nothing
end
