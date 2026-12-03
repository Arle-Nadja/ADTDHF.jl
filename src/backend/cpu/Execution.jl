module CPUExecution
export launch!,require_enzyme
const ENZYME_INSTALLED=Base.find_package("Enzyme")!==nothing

# One native CPU iteration per logical point/spinor; no CUDA API or lane state.
function launch!(count,kernel::F,args::Vararg{Any,N}) where {F,N}
    Threads.@threads :static for index in 1:count
        kernel(index,args...)
    end
    nothing
end

function require_enzyme()
    ENZYME_INSTALLED || error("CPU B needs the real installed Enzyme package; no substitute is permitted")
    nothing
end
end
