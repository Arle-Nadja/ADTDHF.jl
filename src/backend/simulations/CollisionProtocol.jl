module CollisionProtocol
using TOML
export validate_collision_config, orbital_config, observation_columns, boundary_columns, write_toml

const boundary_columns=["time_fm_c","edge_fraction","x_minus_fraction","x_plus_fraction",
    "y_minus_fraction","y_plus_fraction","z_minus_fraction","z_plus_fraction"]

const observation_columns=["time_fm_c","energy_mev","neutrons","protons","rms_fm","q20_x_fm2",
    "central_density_fm3","hemisphere_distance_fm","edge_fraction","gram_error",
    "center_x_fm","center_y_fm","center_z_fm","momentum_x_mev_c","momentum_y_mev_c","momentum_z_mev_c",
    "angular_x_hbar","angular_y_hbar","angular_z_hbar"]

function validate_collision_config(c)
    get(c,"boundary_policy","stop") in ("stop","warn") || error("Invalid boundary policy")
    c["system"]=="16O+16O" || error("This workflow prepares two oxygen-16 fragments")
    c["spatial_derivative"]=="finite_difference" && c["finite_difference_order"] in (4,6,8) || error("Select finite-difference order 4, 6 or 8")
    c["coulomb_kernel"]=="truncated_spectral_1_over_r" || error("Use isolated Coulomb")
    shape,source,h=c["grid_shape"],c["hf_grid_shape"],c["spacings_fm"]
    length(shape)==length(source)==length(h)==3 && all(d->shape[d]>=source[d]>=8 &&
        shape[d] isa Integer && source[d] isa Integer && isfinite(h[d]) && h[d]>0,1:3) || error("Invalid grid")
    c["edge_cells"] isa Integer && 0<c["edge_cells"]<minimum(source)/2 || error("Invalid edge shell")
    for key in ("initial_separation_fm","dt_fm_c","duration_fm_c","observation_interval_fm_c",
        "frame_interval_fm_c","log_interval_fm_c","maximum_edge_fraction","maximum_energy_drift_per_particle_mev",
        "maximum_particle_number_drift","maximum_gram_error","maximum_initial_ecm_difference_mev",
        "maximum_hf_edge_fraction","action_absolute_tolerance","action_relative_tolerance")
        isfinite(c[key]) && c[key]>0 || error("Invalid $key")
    end
    for (interval,unit) in (("duration_fm_c","observation_interval_fm_c"),("frame_interval_fm_c","observation_interval_fm_c"),
            ("log_interval_fm_c","observation_interval_fm_c"),("observation_interval_fm_c","dt_fm_c"))
        n=c[interval]/c[unit];n>=1 && abs(n-round(n))<1e-9 || error("Nonintegral schedule: $interval")
    end
    c["duration_fm_c"]/c["dt_fm_c"]<=1_000_000 || error("Unbounded step count")
    for sign in (-1,1),d in 1:3
        offset=(shape[d]-source[d])/2+(d==1 ? sign*c["initial_separation_fm"]/(2*h[1]) : 0.)
        abs(offset-round(offset))<1e-9 && 0<=offset<=shape[d]-source[d] || error("Fragment boxes must fit on integer grid shifts")
    end
    for v in values(c["cases"])
        all(isfinite,(v["ecm_mev"],v["impact_parameter_fm"])) && v["ecm_mev"]>0 && v["impact_parameter_fm"]>=0 || error("Invalid collision case")
    end
    nothing
end

function orbital_config(c;hf=false)
    count=hf ? 16 : 32
    merge(c,Dict("grid_shape"=>c[hf ? "hf_grid_shape" : "grid_shape"],
        "occupations"=>ones(count),"species"=>vcat(fill(1,count÷2),fill(2,count÷2))))
end

function write_toml(path,data)
    open(path*".tmp","w") do io
        TOML.print(io,data;sorted=true)
    end
    mv(path*".tmp",path;force=true)
end
end
