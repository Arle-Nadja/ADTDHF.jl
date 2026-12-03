using Test,TOML
using ADTDHF.ResponseSpectrum
settings=Dict{String,Any}("energy_min_mev"=>0.,"energy_max_mev"=>40.,"energy_step_mev"=>.2,"exponential_fwhm_mev"=>1.,"cosine_power"=>6)
hbar=197.3269804;eta=.0002;gap=20.;q=2.5

@testset "Positive kick, total-moment normalization and finite exponential window" begin
    times=collect(0.:.5:2000.)
    # Exact two-level boost: Q12=q; exp(+i eta Q) gives a positive sine.
    delta=q*sin(2*eta*q).*sin.(gap.*times./hbar)
    s=strength_spectrum(times,delta,eta,hbar,settings)
    function exact_strength(e,T)
        a=1/(2*hbar)
        j(d)=real(expm1((-a+im*d)*T)/(-a+im*d))
        return q*sin(2*eta*q)/eta*(j((gap-e)/hbar)-j((gap+e)/hbar))/(2*pi*hbar)
    end
    expected=exact_strength.(s["energy_mev"],times[end])
    error=maximum(abs,s["strength_fm4_per_mev"]["exponential"]-expected)
    @test error<2e-6
    finer=collect(0.:.25:2000.)
    fine=strength_spectrum(finer,q*sin(2*eta*q).*sin.(gap.*finer./hbar),eta,hbar,settings)
    fine_error=maximum(abs,fine["strength_fm4_per_mev"]["exponential"]-expected)
    @test 3.9<error/fine_error<4.1
    @test s["energy_mev"][argmax(s["strength_fm4_per_mev"]["exponential"])]==gap
    @test s["strength_fm4_per_mev"]["exponential"][101]>0
    @test s["nominal_energy_bin_mev"]≈.6199209919 rtol=1e-9
    @test !s["display_energy_step_is_resolution"]
    @test all(first(v)==0. for v in values(s["strength_fm4_per_mev"]))
    double=strength_spectrum(times,2*delta,2*eta,hbar,settings)
    @test double["strength_fm4_per_mev"]==s["strength_fm4_per_mev"]
    negative=strength_spectrum(times,-delta,-eta,hbar,settings)
    @test negative["strength_fm4_per_mev"]==s["strength_fm4_per_mev"]
    @test negative["kick_sign"]==-1
    @test minimum(s["strength_fm4_per_mev"]["none"])<0 # Preserve ringing; never clip.
    short=strength_spectrum(times[1:401],delta[1:401],eta,hbar,settings)
    @test short["nominal_energy_bin_mev"]≈10*s["nominal_energy_bin_mev"]
end

@testset "Reject partial, misaligned or dimensionally invalid inputs" begin
    t=collect(0.:1.:10.);v=sin.(t)
    for (time,value,strength,unit,options) in ((t,v[1:3],eta,hbar,settings),(t.+1,v,eta,hbar,settings),
        (t,v,0.,hbar,settings),(t,v,eta,0.,settings),(t,v,eta,hbar,merge(settings,Dict("exponential_fwhm_mev"=>-1.))),
        (t,v,eta,hbar,merge(settings,Dict("energy_max_mev"=>1000.))))
        @test_throws ErrorException strength_spectrum(time,value,strength,unit,options)
    end
    bad=copy(t);bad[5]+=.1
    @test_throws ErrorException strength_spectrum(bad,v,eta,hbar,settings)
    @test_throws ErrorException strength_spectrum(t,fill(NaN,length(t)),eta,hbar,settings)
end

@testset "Quadrupole operator selection and absolute normalization" begin
    times=collect(0.:1.:100.);eta=.0002;hbar=197.3269804
    settings=Dict("energy_min_mev"=>0.,"energy_max_mev"=>60.,"energy_step_mev"=>.1,"exponential_fwhm_mev"=>1.,"cosine_power"=>6)
    delta=.03 .*sin.(20. .*times./hbar)
    rows(kicked)=[Dict("time_fm_c"=>t,"multipole_moments_fm2"=>Dict(
        "monopole"=>100. + (kicked ? 999. : 0.),"quadrupole"=>2. + (kicked ? delta[i] : 0.))) for (i,t) in enumerate(times)]
    trajectories=Dict("control"=>Dict("status"=>"passed","operator"=>"none","eta_fm_minus2"=>0.,"dt_fm_c"=>.05,"history"=>rows(false)),
        "quadrupole_b"=>Dict("status"=>"passed","operator"=>"quadrupole","eta_fm_minus2"=>eta,"dt_fm_c"=>.05,"history"=>rows(true)))
    c=Dict("operators"=>["quadrupole"],"kick_strengths_fm_minus2"=>[eta],"time_steps_fm_c"=>[.05],"kick_sign"=>1,
        "duration_fm_c"=>100.,"observation_interval_fm_c"=>1.,"hbar_c_mev_fm"=>hbar,"spectrum"=>settings)
    s=spectrum_from_trajectories(trajectories,c)
    direct=strength_spectrum(times,delta,eta,hbar,settings;operator="quadrupole")
    @test s["operator"]=="quadrupole"
    @test occursin("single_Cartesian_component",s["moment_normalization"])
    @test maximum(abs,s["control_subtracted_total_moment_fm2"]-delta)<3e-16
    @test maximum(abs,s["strength_fm4_per_mev"]["exponential"]-direct["strength_fm4_per_mev"]["exponential"])<1e-12
    # Merely labelling a given numerical Q as Cartesian must not insert 5, 4pi or 1/A.
    mono=strength_spectrum(times,delta,eta,hbar,settings)
    @test direct["strength_fm4_per_mev"]==mono["strength_fm4_per_mev"]
    trajectories["quadrupole_b"]["operator"]="monopole"
    @test_throws ErrorException spectrum_from_trajectories(trajectories,c)
    @test_throws ErrorException strength_spectrum(times,delta,eta,hbar,settings;operator="unknown")
end
