# analysis/patch_sim_data_features.jl
#
# Patches the feat_* columns in an existing All_sim_data.csv to fix the
# run_group_fit bug (see worker_functions.jl and
# analysis/model_free_features_real_traces.jl): feat_* was extracted from the
# fitted SIMULATED trace instead of the real recording, so it spuriously
# varied across the 25 Sobol-nuisance tables for the SAME real individual.
#
# Model-free features depend only on the real recording + its own fitted foot
# (find_foot!), never on the fitted/nuisance kinetic parameters -- so the
# correct value for a given (group, indiv) is a SINGLE number, recomputed once
# here from the raw trace and broadcast back across all 25 of that
# individual's rows. No re-optimisation (BlackBoxOptim/NelderMead) is needed
# or performed -- only find_foot! + extract_ap_features(use_experimental=true).
# Every non-feat_* column (fitted parameters, score, convergence) is untouched.
#
# Run from the project root:
#   julia --project=. analysis/patch_sim_data_features.jl [path/to/All_sim_data.csv]
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl"))
include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
using CSV, DataFrames, Printf

csv_path = length(ARGS) >= 1 ? ARGS[1] :
           joinpath(output_folder, "Group_Trace", "latest", "All_sim_data.csv")
sim_data = CSV.read(csv_path, DataFrame)
@printf("Loaded %d rows from %s\n", nrow(sim_data), csv_path)

old_feat_cols = [c for c in names(sim_data) if startswith(c, "feat_")]
println("Existing (buggy) feat_ columns: ", old_feat_cols)

trace_files = [("WT", "Atratus_WT.csv"), ("P", "Atratus_P.csv"), ("EPN", "Atratus_EPN.csv")]

# Compute the correct per-individual feature dict, keyed by (group, indiv).
correct = Dict{Tuple{String,Int}, NamedTuple}()
for (group, file) in trace_files
    filepath    = joinpath(data_folder, file)
    header_line = readlines(filepath)[4]
    num_cols    = length(split(header_line, ','))
    type_map    = [Float64 for _ in 1:num_cols]
    df_raw      = CSV.read(filepath, DataFrame; header=4, types=type_map, missingstring="")
    n_indiv     = Int(ncol(df_raw) / 2)
    for i in 1:n_indiv
        trace = collect(skipmissing(df_raw[:, 2i]))
        time  = collect(skipmissing(df_raw[:, 2i-1]))
        ap    = ActionPotentialModel.ActionPotential(par_0, trace, time, name="$(group)_$i")
        ActionPotentialModel.find_foot!(ap)
        feats = ActionPotentialModel.extract_ap_features(ap; use_experimental=true)
        if !isnothing(feats)
            correct[(group, i)] = feats
        else
            @warn "No AP detected for $group #$i -- leaving existing feat_ values for this individual"
        end
    end
end

# Make sure every feature the (current) extractor emits has a column — e.g. feat_min_dvdt,
# added with the sampling-rate-robust extractor, is absent from older CSVs.
let sample = first(values(correct))
    for k in keys(sample)
        col = Symbol("feat_", k)
        hasproperty(sim_data, col) || (sim_data[!, col] = Vector{Union{Missing,Float64}}(missing, nrow(sim_data)))
    end
end

# Map sim_data's group label (WT/P/EPN, already strings) + indiv number onto the
# correct dict, and overwrite every feat_ column in place.
n_patched = 0
for row in eachrow(sim_data)
    key = (String(row.group), Int(row.indiv))
    haskey(correct, key) || continue
    feats = correct[key]
    for (k, v) in pairs(feats)
        col = Symbol("feat_", k)
        hasproperty(sim_data, col) && (row[col] = v)
    end
    global n_patched += 1
end
@printf("Patched feat_ columns on %d/%d rows (%d unique individuals recomputed)\n",
        n_patched, nrow(sim_data), length(correct))

CSV.write(csv_path, sim_data)
println("Wrote corrected file: $csv_path")
