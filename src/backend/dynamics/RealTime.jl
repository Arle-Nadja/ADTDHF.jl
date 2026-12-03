module RealTime

export action_from_gradient!, rhs_from_action!, rk4_workspace, rk4_step!

# Euclidean derivatives of the *discrete* real energy -> real/imaginary h*psi.
# Positive grid weights and positive occupations must be checked on the host.
function action_from_gradient!(hx, hy, gx, gy, weights, occupations)
    w, n = reshape(weights, :, 1), reshape(occupations, 1, :)
    @. hx = gx / (2 * w * n)
    @. hy = gy / (2 * w * n)
    return nothing
end

# energy_time is hbar in compatible units: numerically hbar*c for MeV and fm/c.
function rhs_from_action!(dx, dy, hx, hy, energy_time)
    @. dx = hy / energy_time
    @. dy = -hx / energy_time
    return nothing
end

function rk4_workspace(x, y)
    return (; sx=similar(x), sy=similar(y),
        k1x=similar(x), k1y=similar(y), k2x=similar(x), k2y=similar(y),
        k3x=similar(x), k3y=similar(y), k4x=similar(x), k4y=similar(y))
end

# Autonomous RHS; each stage recomputes the field at its own intermediate state.
# No normalization or orthogonalization is performed during a step.
function rk4_step!(x, y, rhs!, work, dt)
    rhs!(work.k1x, work.k1y, x, y)
    @. work.sx = x + (dt / 2) * work.k1x
    @. work.sy = y + (dt / 2) * work.k1y
    rhs!(work.k2x, work.k2y, work.sx, work.sy)
    @. work.sx = x + (dt / 2) * work.k2x
    @. work.sy = y + (dt / 2) * work.k2y
    rhs!(work.k3x, work.k3y, work.sx, work.sy)
    @. work.sx = x + dt * work.k3x
    @. work.sy = y + dt * work.k3y
    rhs!(work.k4x, work.k4y, work.sx, work.sy)
    @. x = x + (dt / 6) * (work.k1x + 2 * work.k2x + 2 * work.k3x + work.k4x)
    @. y = y + (dt / 6) * (work.k1y + 2 * work.k2y + 2 * work.k3y + work.k4y)
    return nothing
end

end
