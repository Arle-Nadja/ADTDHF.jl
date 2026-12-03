module PeriodicFourier3D

export fourier_symbols, fourier_preconditioner, fourier_discretization

"""Periodic collocation symbols; real skew-adjoint D, positive K != D' D."""
function fourier_symbols(shape,h)
    length(shape)==length(h)==3 || error("Three spatial axes required")
    all(n -> n isa Integer && n>=2,shape) || error("Invalid Fourier grid")
    all(d -> d isa Real && isfinite(d) && d>0,h) || error("Invalid grid spacing")
    wave=ntuple(3) do axis
        n=shape[axis]
        # cuFFT order: 0,...,floor((N-1)/2),-floor(N/2),...,-1.
        [2*pi*(j<=div(n-1,2) ? j : j-n)/(n*h[axis]) for j in 0:n-1]
    end
    k2=[sum(wave[a][i[a]]^2 for a in 1:3) for i in CartesianIndices(shape)]
    first=ntuple(3) do axis
        n=shape[axis]
        [iseven(n) && i[axis]==div(n,2)+1 ? 0.0 : wave[axis][i[axis]] for i in CartesianIndices(shape)]
    end
    return (;k2,first)
end

function fourier_preconditioner(shape,h,kappa,shift)
    isfinite(shift) && shift>0 || error("Positive preconditioner shift required")
    all(k -> isfinite(k) && k>0,kappa) || error("Positive kinetic coefficients required")
    k2=fourier_symbols(shape,h).k2
    result=Array{Float64}(undef,shape...,length(kappa))
    for (orb,k) in enumerate(kappa)
        selectdim(result,4,orb) .= inv.(shift .+ k.*k2)
    end
    return result
end

fourier_discretization()=Dict("method"=>"periodic_fourier_collocation",
    "first_derivative_symbol"=>"i*k; even-axis Nyquist set to zero",
    "negative_laplacian_symbol"=>"sum(k^2); Nyquist retained; not D_adjoint_D",
    "first_derivative_adjoint"=>"-D","negative_laplacian_adjoint"=>"K",
    "nonlinear_products"=>"same-grid collocation without dealiasing",
    "tau"=>"Re_sum_conj_psi_K_psi_minus_K_rho_over_2")

end
