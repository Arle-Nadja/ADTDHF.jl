# Shared by the Julia simulation and the offline CLI. Only scalar size arithmetic
# belongs here: estimating a larger grid must never allocate that grid.
function gpu_memory_phases(input::Calculation; extra_local=false, manual_reference=true)
    cfg = input.options
    cfg["spatial_derivative"] == "finite_difference" || error("The GPU estimate requires finite differences")
    calcium = input.example == "calcium-dipole"
    stages = NamedTuple[]
    paths = evolution_paths(input.method)
    hf_path = preparation_path(input)

    function stage!(label, shape, species_counts, path, kind)
        length(shape) == 3 && all(n -> n isa Integer && n > 0, shape) || error("Invalid memory estimate grid")
        # Use wide arithmetic before converting the final byte counts to machine integers.
        points = prod(big.(shape))
        plane = points * sizeof(Float64)
        orbitals = sum(species_counts)
        columns = 2 * orbitals
        spinor = columns * plane  # one real or imaginary component, all orbitals
        if path === :A
            # make_workspace, its Enzyme shadow, x/y and their gradients,
            # the Coulomb kernel and padded spectrum. Groups never cross species.
            groups = sum(n -> cld(n,4), species_counts)
            pairs = sum(n -> cld(n,2), species_counts)
            work = (8*columns + 20*groups + 99 + 16)*plane + 8*cld(points,256)
            # result/seed, occupations, species, pair indices and owned offsets/weights.
            # Four members per group, each with 20 Int offsets and one Float64 weight.
            metadata = 16 + 28*orbitals + 8*pairs + 4*groups + groups*4*(20*sizeof(Int)+8)
            edf = 2*work + 4*spinor + 17*plane + metadata
        else
            # FD GPUFullEDF: shared spinor base, gradient sector, isolated
            # Coulomb (two padded complex arrays) and energy components.
            base = 18*spinor + 26*plane + 12*orbitals
            gradient = 10*spinor + 197*plane
            coulomb = (32 + 7)*plane + 2*spinor
            edf = base + gradient + coulomb + 2*spinor + (12 + Int(extra_local))*plane
        end

        if kind === :hf
            # Complex x, preconditioner FFT buffer, four complex descent arrays,
            # real preconditioner symbol, and two two-species densities.
            persistent = edf + 12*spinor + orbitals*plane + 4*plane
        elseif kind === :reference
            persistent = edf + 2*spinor  # complex Hamiltonian action
        else
            # 10 real RK4 buffers. C owns a separate x/y and occupation vector.
            persistent = edf + 10*spinor
            path === :C && (persistent += 2*spinor + 8*orbitals)
            calcium && (persistent += 2*spinor)  # complex observation buffer
        end
        reserve = if path === :A
            work + 3*1024^3  # replay storage, FFT plans, device heap and allocator
        else
            max(2*1024^3, cld(persistent,5))
        end
        push!(stages,(; label, path, persistent=Int(persistent), recommended=Int(persistent+reserve)))
    end

    hf_shape = cfg[calcium ? "grid_shape" : "hf_grid_shape"]
    hf_species = calcium ? (28,20) : (8,8)
    for path in (input.example == "oxygen-hf" ? paths : (hf_path,))
        stage!("HF",hf_shape,hf_species,path,:hf)
    end
    if input.example == "oxygen-collision"
        if :A in paths && manual_reference
            stage!("initial manual reference",cfg["grid_shape"],(16,16),:C,:reference)
        end
        for path in paths
            stage!("collision RK4",cfg["grid_shape"],(16,16),path,:rk4)
        end
    elseif calcium
        for path in paths
            stage!("dipole RK4",cfg["grid_shape"],hf_species,path,:rk4)
        end
    end
    return stages
end

function gpu_memory_fit(stages, capacity)
    persistent = maximum(s -> s.persistent, stages)
    recommended = maximum(s -> s.recommended, stages)
    capacity < persistent && return :insufficient
    capacity < recommended && return :tight
    return :fits
end

function print_gpu_estimate(stages)
    gib(n) = round(n/1024.0^3; digits=3)
    println("GPU memory estimates in GiB (sequential phases)")
    for s in stages
        println("  ",s.label," ",s.path,": arrays ",gib(s.persistent),
                ", with temporary reserve ",gib(s.recommended))
    end
    println("Largest arrays: ",gib(maximum(s -> s.persistent, stages)),
            " GiB; recommended available: ",gib(maximum(s -> s.recommended, stages))," GiB")
end
