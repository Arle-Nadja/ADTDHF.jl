include(joinpath(@__DIR__, "..", "src", "ADTDHF.jl"))
using .ADTDHF

function read_arguments(args)
    isempty(args) && error("Usage: run.jl EXAMPLE [ad|manual|compare] [--config FILE] [--local-edf FILE]")
    example, rest = first(args), args[2:end]
    config = nothing
    local_edf = nothing
    method = nothing
    while !isempty(rest)
        value = popfirst!(rest)
        if value == "--config"
            !isnothing(config) && error("Specify --config once")
            isempty(rest) && error("--config requires a file")
            config = popfirst!(rest)
        elseif value == "--local-edf"
            isnothing(local_edf) && !isempty(rest) || error("Specify one EDF source file")
            local_edf = abspath(popfirst!(rest))
        elseif value == "--method"
            isnothing(method) && !isempty(rest) || error("Specify one method")
            method = popfirst!(rest)
        else
            isnothing(method) || error("Unexpected argument $value")
            method = value
        end
    end
    return load_calculation(example; config, method), local_edf
end

calculation, edf_file = read_arguments(ARGS)
# Load user code at top level so its Julia methods are visible to Enzyme during compilation.
build_term = isnothing(edf_file) ? nothing : include(edf_file)
term = isnothing(build_term) ? nothing : build_term(calculation.parameters)
run_simulation(calculation; local_term=term)
