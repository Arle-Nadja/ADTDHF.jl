module SpinorRealTime

export validate_spinor_metric, spinor_rhs_from_gradient!

function validate_spinor_metric(shape,w,n,hbar)
    length(shape)==3 && shape[2]==2 && shape[3]==length(n) || error("Expected grid, spin, orbital layout")
    all(v -> isfinite(v) && v>0,(w,hbar,n...)) || error("Positive finite metric and hbar required")
    return nothing
end

# Euclidean discrete-energy gradient -> -i*h*psi/hbar, including occupation.
# n may live on the GPU; validation is done on the host at construction.
function spinor_rhs_from_gradient!(dx,dy,gx,gy,w,n,hbar)
    scale=reshape(n,1,1,:).*(2*w*hbar)
    dx .= gy./scale
    dy .= .-gx./scale
    return nothing
end

end
