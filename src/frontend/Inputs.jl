const PACKAGE_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const INPUT_DIRECTORY = joinpath(PACKAGE_ROOT, "configs")

"""Physical inputs for one workflow. All paths are resolved when the input is read."""
struct Calculation
    example::String
    method::Symbol
    hf_method::Symbol
    collision_case::String
    options::Dict{String,Any}
    parameters::Dict{String,Any}
    coulomb::Dict{String,Any}
    orbital_file::Union{Nothing,String}
end

function calculation_method(value)
    name = lowercase(string(value))
    name in ("ad", "a") && return :ad
    name in ("manual", "c") && return :manual
    name == "compare" && return :compare
    throw(ArgumentError("method must be ad, manual, or compare (aliases A and C)"))
end

function default_input(example)
    example in ("oxygen-hf", "oxygen-collision") && return joinpath(INPUT_DIRECTORY, "oxygen16.toml")
    example == "calcium-dipole" && return joinpath(INPUT_DIRECTORY, "calcium48.toml")
    throw(ArgumentError("Unknown example $example"))
end

"""Read a TOML input. An explicit method overrides the one in the file."""
function load_calculation(example; config=nothing, method=nothing)
    default = default_input(example)
    filename = abspath(isnothing(config) ? default : config)
    options = TOML.parsefile(filename)
    settings = pop!(options, "calculation", Dict{String,Any}())
    known = ("method", "hf_method", "collision_case", "initial_orbitals", "parameters", "coulomb")
    unknown = setdiff(keys(settings), known)
    isempty(unknown) || throw(ArgumentError("Unknown calculation settings: $(join(unknown, ", "))"))
    folder = dirname(filename)
    relative(file) = isabspath(file) ? normpath(file) : normpath(joinpath(folder, file))
    parameters = TOML.parsefile(relative(get(settings, "parameters", joinpath(INPUT_DIRECTORY, "sly4.toml"))))
    coulomb = TOML.parsefile(relative(get(settings, "coulomb", joinpath(INPUT_DIRECTORY, "coulomb.toml"))))
    coulomb["kernel"] = options["coulomb_kernel"]
    selected = calculation_method(isnothing(method) ? get(settings, "method", "ad") : method)
    hf = Symbol(get(settings, "hf_method", "match"))
    hf in (:match, :ad, :manual, :structured) || throw(ArgumentError("Unknown hf_method $hf"))
    if example != "calcium-dipole" && hf != :match
        throw(ArgumentError("Oxygen uses the selected method for HF. Use hf_method = \"match\"."))
    end
    case = get(settings, "collision_case", "inelastic")
    orbitals = get(settings, "initial_orbitals", nothing)
    file = isnothing(orbitals) ? nothing : relative(orbitals)
    return Calculation(example, selected, hf, case, options, parameters, coulomb, file)
end

const METHOD_PATH = Dict(:ad=>:A, :manual=>:C, :structured=>:B)
evolution_paths(method) = method === :compare ? (:A, :C) : (METHOD_PATH[method],)

function preparation_path(input)
    if input.hf_method === :match
        return first(evolution_paths(input.method))
    end
    return METHOD_PATH[input.hf_method]
end
