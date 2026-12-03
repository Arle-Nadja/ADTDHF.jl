#!/usr/bin/env julia
# Numeric and estimate-only modes use just the standard library.
using TOML
include(joinpath(@__DIR__, "..", "src", "frontend", "Inputs.jl"))
include(joinpath(@__DIR__, "..", "src", "backend", "GPUMemoryEstimate.jl"))

const USAGE = "julia scripts/estimate_memory.jl EXAMPLE [--method ad|manual|compare] [--config FILE] [--capacity-gib N|auto] [--local-edf FILE]"

function parse_options(args)
    isempty(args) && throw(ArgumentError(USAGE))
    example = first(args)
    options = Dict{String,String}()
    iseven(length(args)-1) || throw(ArgumentError(USAGE))
    for i in 2:2:length(args)
        key = args[i]
        key in ("--method","--config","--capacity-gib","--local-edf") || throw(ArgumentError("Unknown option $key"))
        haskey(options,key) && throw(ArgumentError("Repeated option $key"))
        options[key] = args[i+1]
    end
    return example, options
end

function estimate(example, options)
    input = load_calculation(example; config=get(options,"--config",nothing), method=get(options,"--method",nothing))
    extra = haskey(options,"--local-edf")
    extra && !isfile(options["--local-edf"]) && throw(ArgumentError("Missing local EDF source file"))
    stages = gpu_memory_phases(input; extra_local=extra)
    print_gpu_estimate(stages)
    value = get(options,"--capacity-gib",nothing)
    isnothing(value) && return 0
    if value == "auto"
        CUDA.functional(true) || error("A working CUDA device is required for automatic capacity detection")
        CUDA.device!(0)  # First device visible to this process, as in the simulation.
        free, total = CUDA.memory_info()
        total > 0 && 0 <= free <= total || error("Invalid CUDA device capacity")
        status = gpu_memory_fit(stages,free)
        gib(bytes) = round(bytes/1024.0^3; digits=3)
        device = CUDA.device()
        println("Selected GPU: ",CUDA.name(device)," (",CUDA.uuid(device),"), total ",
                gib(total)," GiB, available ",gib(free)," GiB: ",status)
    else
        capacity = tryparse(Float64,value)
        !isnothing(capacity) && isfinite(capacity) && capacity > 0 || throw(ArgumentError("Expected a positive capacity in GiB or auto"))
        status = gpu_memory_fit(stages,capacity*1024^3)
        println("Capacity ",value," GiB: ",status)
    end
    return status === :insufficient ? 1 : 0
end

if ARGS == ["--help"]
    println(USAGE)
    exit(0)
end
example, options = parse_options(ARGS)
if get(options,"--capacity-gib",nothing) == "auto"
    get!(ENV,"CUDA_DEVICE_ORDER","PCI_BUS_ID")
    get!(ENV,"CUDA_VISIBLE_DEVICES","0")
    isnothing(Base.find_package("CUDA")) && error("Use --project=environments/linux with the installed CUDA.jl environment for --capacity-gib auto")
    import CUDA
end
exit(estimate(example,options))
