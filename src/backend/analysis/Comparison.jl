function compare_hf(directory, ad, manual)
    a, c = ad["history"], manual["history"]
    max_delta = 0.0
    open(joinpath(directory,"comparison.tsv"),"w") do io
        println(io,"iteration\tenergy_ad_MeV\tenergy_manual_MeV\tad_minus_manual_MeV\tresidual_ad_MeV\tresidual_manual_MeV")
        for (left,right) in zip(a,c)
            left["iteration"] == right["iteration"] || error("HF iteration indices differ")
            delta = left["energy_mev"] - right["energy_mev"]
            max_delta = max(max_delta,abs(delta))
            println(io,join((left["iteration"],left["energy_mev"],right["energy_mev"],delta,
                left["residual_max_mev"],right["residual_max_mev"]),'\t'))
        end
    end
    endpoint(r) = Dict("energy_MeV"=>r["energy_mev"],"iteration"=>last(r["history"])["iteration"],
                       "max_residual_MeV"=>last(r["history"])["residual_max_mev"])
    return Dict("ad"=>endpoint(ad), "manual"=>endpoint(manual),
                "final_energy_ad_minus_manual_MeV"=>ad["energy_mev"]-manual["energy_mev"],
                "max_matched_energy_difference_MeV"=>max_delta)
end

function compare_collision(directory)
    columns = ("energy_mev","rms_fm","hemisphere_distance_fm","neutrons","protons")
    maxima = zeros(length(columns))
    open(joinpath(directory,"comparison.tsv"),"w") do out
        println(out,join(("time_fm_c",("ad_minus_manual_"*k for k in columns)...),'\t'))
        open(joinpath(directory,"A","observables.tsv")) do ad
            open(joinpath(directory,"C","observables.tsv")) do manual
                header = readline(ad)
                header == readline(manual) || error("Collision columns differ")
                names = split(chop(header;head=2,tail=0),'\t')
                indices = [only(findall(==(k),names)) for k in columns]
                while !eof(ad) && !eof(manual)
                    a = parse.(Float64,split(readline(ad),'\t'))
                    c = parse.(Float64,split(readline(manual),'\t'))
                    a[1] == c[1] || error("Collision observation times differ")
                    delta = a[indices] .- c[indices]
                    maxima .= max.(maxima,abs.(delta))
                    println(out,join((a[1],delta...),'\t'))
                end
                eof(ad) && eof(manual) || error("Collision observation counts differ")
            end
        end
    end
    return Dict("max_absolute_difference"=>Dict(zip(columns,maxima)))
end

function compare_dipole(directory, ad, manual)
    times = ad["times_fm_c"]
    times == manual["times_fm_c"] && ad["energy_mev"] == manual["energy_mev"] ||
        error("Dipole comparison requires identical time and energy grids")
    a,c = (r["control_subtracted_total_dipole_fm"] for r in (ad,manual))
    open(joinpath(directory,"comparison.tsv"),"w") do io
        println(io,"time_fm_c\tdipole_ad_fm\tdipole_manual_fm\tad_minus_manual_fm")
        for i in eachindex(times)
            println(io,join((times[i],a[i],c[i],a[i]-c[i]),'\t'))
        end
    end
    windows = Dict{String,Any}()
    for window in keys(ad["strength_fm2_per_mev"])
        peaks = [r["resonance"][window]["peak_mev"] for r in (ad,manual)]
        diff = ad["strength_fm2_per_mev"][window] .- manual["strength_fm2_per_mev"][window]
        windows[window] = Dict("ad_peak_MeV"=>peaks[1], "manual_peak_MeV"=>peaks[2],
                              "max_strength_difference_fm2_per_MeV"=>maximum(abs,diff))
    end
    return Dict("max_dipole_difference_fm"=>maximum(abs,a.-c), "windows"=>windows)
end

function write_comparison(directory, example, ad, manual)
    summary = if example == "oxygen-hf"
        compare_hf(directory,ad,manual)
    elseif example == "oxygen-collision"
        compare_collision(directory)
    else
        compare_dipole(directory,ad,manual)
    end
    write_toml(joinpath(directory,"comparison.toml"),summary)
end
