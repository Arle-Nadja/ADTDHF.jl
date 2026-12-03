function manual_local_constants(parameters,term;include_spin=true)
    t0,t3,x0,x3 = (Float64(parameters[k]) for k in ("t0","t3","x0","x3"))
    r0,s0 = term in (:rho_t0,:combined),include_spin && term in (:spin_t0,:combined)
    r3,s3 = term in (:rho_t3,:combined),include_spin && term in (:spin_t3,:combined)
    return (; a=parameters["alpha_numerator"]/parameters["alpha_denominator"],
        c0r=r0*3*t0/8,c1r=-r0*t0*(2*x0+1)/8,
        c0s=s0*t0*(2*x0-1)/8,c1s=-s0*t0/8,
        d0r=r3*t3/16,d1r=-r3*t3*(2*x3+1)/48,
        d0s=s3*t3*(2*x3-1)/48,d1s=-s3*t3/48)
end

function manual_gradient_constants(parameters,term)
    t1,t2,x1,x2 = (Float64(parameters[k]) for k in ("t1","t2","x1","x2"))
    g,m = term in (:surface,:combined),term in (:momentum,:combined)
    return (;g0=g*(9*t1-(5+4*x2)*t2)/64,g1=-g*(3*t1*(2*x1+1)+t2*(2*x2+1))/64,
        m0=m*(3*t1+(5+4*x2)*t2)/16,m1=m*(-t1*(2*x1+1)+t2*(2*x2+1))/16)
end

function manual_spin_gradient_constants(p,term;profile=:force_central)
    t1,t2,x1,x2,w0 = (Float64(p[k]) for k in ("t1","t2","x1","x2","W0"))
    full = profile == :force_central
    g,t,o = full && term in (:surface,:combined),full && term in (:kinetic,:combined),term in (:orbit,:combined)
    return (;surface=g.*[(3*t1*(1-2*x1)+t2*(1+2*x2))/64,(3*t1+t2)/64],
        kinetic=t.*[-(t1*(0.5-x1)-t2*(0.5+x2))/8,-(t1-t2)/16],orbit=o.*[-3*w0/4,-w0/4])
end
