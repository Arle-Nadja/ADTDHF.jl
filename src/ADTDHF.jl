module ADTDHF

using LinearAlgebra, SHA, TOML
import CUDA

include("backend/spatial/PeriodicFD3D.jl")
include("backend/spatial/PeriodicGradient3D.jl")
include("backend/spatial/PeriodicFourier3D.jl")
include("frontend/edf/SpinorDensities.jl")
include("frontend/edf/SpinorKinetic.jl")
include("frontend/edf/LocalDensityTerm.jl")
include("frontend/edf/SkyrmeLocal.jl")
include("frontend/edf/SkyrmeGradient.jl")
include("frontend/edf/SkyrmeSpinGradient.jl")
include("frontend/edf/IsolatedCoulomb.jl")
include("backend/dynamics/RealTime.jl")
include("backend/dynamics/SpinorRealTime.jl")
include("backend/dynamics/IsovectorDipole.jl")
include("backend/dynamics/MultipoleKick.jl")
include("backend/static/StaticHF.jl")
include("backend/static/ClosedShellStates.jl")
include("backend/static/Calcium48State.jl")
include("backend/dynamics/NuclearCollision.jl")
include("backend/analysis/ResponseSpectrum.jl")
include("backend/gpu/SpinorLocal.jl")
include("backend/gpu/SpinorGradient.jl")
include("backend/gpu/CoulombFFT.jl")
include("backend/gpu/FullEDF.jl")
include("backend/gpu/PeriodicFourier.jl")
include("backend/gpu/FourierEDF.jl")
include("backend/gpu/RealTime.jl")
include("backend/gpu/OptimizedEDF.jl")
include("backend/gpu/StaticHF.jl")
include("backend/gpu/WholeADLaunch.jl")
include("backend/gpu/WholeADOwnedMap.jl")
include("backend/gpu/WholeADOwnedSum.jl")
include("backend/gpu/WholeADStencils.jl")
include("backend/gpu/WholeADFields.jl")
include("backend/gpu/WholeOrbitalAD.jl")
include("backend/cpu/Execution.jl")
include("backend/cpu/FFT.jl")
include("backend/cpu/SpinorLocal.jl")
include("backend/cpu/SpinorGradient.jl")
include("backend/cpu/CoulombFFT.jl")
include("backend/cpu/FullEDF.jl")
include("backend/cpu/RealTime.jl")
include("backend/cpu/OptimizedEDF.jl")

using .SpinorDensities, .SkyrmeLocal, .SkyrmeGradient, .SkyrmeSpinGradient, .IsolatedCoulomb
using .StaticHF, .Calcium48State, .NuclearCollision, .RealTime, .IsovectorDipole
using .GPUStaticHF, .GPURealTime, .GPUFullEDF, .GPUCoulombFFT
using .GPUWholeOrbitalAD: whole_rhs!, whole_energy

using .LocalDensityTerms
include("backend/ManualCouplings.jl")
include("frontend/edf/Profile.jl")
include("frontend/Inputs.jl")
include("backend/GPUMemoryEstimate.jl")
include("backend/simulations/CollisionProtocol.jl")
using .CollisionProtocol
include("backend/simulations/OrbitalAD.jl")
include("backend/simulations/Oxygen.jl")
include("backend/simulations/Calcium.jl")

include("backend/analysis/Comparison.jl")
include("backend/Simulation.jl")
include("frontend/Run.jl")

export Calculation, load_calculation, run_simulation, LocalDensityTerm
export full_profile, whole_orbital_problem, oxygen_hf, run_oxygen_collision, calcium_dipole

end
