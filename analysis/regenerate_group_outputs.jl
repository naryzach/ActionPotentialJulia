# analysis/regenerate_group_outputs.jl
#
# Regenerate group boxplots, the average-trace overlay, and the mixed-effects
# models from an existing All_sim_data.csv — WITHOUT re-running the (multi-hour)
# fit. Use this to salvage a run whose post-processing crashed (e.g. the NaN
# boxplot bug). Run from the project root:
#
#   julia analysis/regenerate_group_outputs.jl [path/to/All_sim_data.csv]

# Scripts live in analysis/; resolve project files relative to the repo root and
# run as if from there (config.jl derives its data/output folders from pwd()).
const _ROOT = dirname(@__DIR__)
cd(_ROOT)
include(joinpath(_ROOT, "config.jl"))
include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
using CSV, DataFrames, Statistics, Printf, Dates
using Plots, StatsPlots, MixedModels, CategoricalArrays

csv_path = length(ARGS) >= 1 ? ARGS[1] :
           joinpath(output_folder, "Group_Trace", "latest", "All_sim_data.csv")
isfile(csv_path) || error("Not found: $csv_path  (run the group workflow first)")
out_dir = dirname(csv_path)

sim_data = CSV.read(csv_path, DataFrame)
group_names         = ["WT", "P", "EPN"]
opt_par_group_names = (:N_6, :N_7, :M_6, :M_7, :M_1, :M_2, :g_Na, :g_K, :RMP)
@printf("Loaded %d fits from %s\n", nrow(sim_data), csv_path)

# Backfill indiv_id for CSVs written before this column existed (see
# workflow_group_trace.jl) — needed for the (1 | indiv_id) LMM term below.
if !hasproperty(sim_data, :indiv_id) && hasproperty(sim_data, :indiv)
    sim_data.indiv_id = string.(sim_data.group, "_", sim_data.indiv)
end

# Force WT as the reference level — a plain String column defaults to
# ALPHABETICAL factor levels in @formula's contrasts ("EPN" sorts first),
# which would silently make every LMM coefficient "difference from EPN"
# rather than the intended "difference from wild type".
sim_data.group = categorical(sim_data.group; levels=group_names)

# --- robust boxplots (skip NaN/missing; some features have undefined crossings) ---
param_cols = [c for c in opt_par_group_names if hasproperty(sim_data, c)]
feat_cols  = [Symbol(c) for c in names(sim_data) if startswith(String(c), "feat_")]
for col in vcat(param_cols, feat_cols)
    sub = sim_data[.!ismissing.(sim_data[!, col]) .&
                   isfinite.(coalesce.(sim_data[!, col], NaN)), :]
    nrow(sub) < 2 && (@warn "Skipping boxplot for $col (no finite data)"; continue)
    try
        p = @df sub boxplot(:group, cols(col), group=:group, legend=false,
                            title="$(col) by group")
        savefig(p, joinpath(out_dir, "boxplot_$(col).png"))
    catch e
        @warn "Boxplot failed for $col: $e"
    end
end
println("Boxplots regenerated.")

# --- average-parameter trace overlay (finite group means) ---
p_avg = plot(title="Average Fitted AP by Group", xlabel="Time (ms)", ylabel="Voltage (mV)")
dummy_time  = collect(0.0:0.02:20.0)
dummy_trace = fill(-70.0, length(dummy_time))
for g in group_names
    gdf = filter(r -> r.group == g, sim_data)
    nrow(gdf) == 0 && continue
    pmean = Dict{Symbol,Float64}()
    for k in keys(par_0)
        if hasproperty(gdf, k)
            v = filter(isfinite, collect(skipmissing(gdf[!, k])))
            pmean[k] = isempty(v) ? par_0[k] : mean(v)
        end
    end
    ap = ActionPotentialModel.ActionPotential(merge(par_0, NamedTuple(pmean)),
                                              dummy_trace, dummy_time, name=g)
    plot!(p_avg, ap.time_points, ap.Vs, label=g, lw=2)
end
savefig(p_avg, joinpath(out_dir, "average_traces.png"))
println("Average-trace overlay regenerated.")

# --- mixed-effects models: model-free features first, params (g_Na flagged) second ---
sort!(feat_cols; by = c -> (c === :feat_max_dvdt ? "" : String(c)))
function lmm(fh, resp)
    println(fh, "\n" * "="^60); println(fh, "Response: $resp"); println(fh, "="^60)
    try
        # NaN (not `missing`) responses — e.g. undefined APD50/AHP crossings —
        # silently propagate through the fit instead of being dropped; filter
        # to finite rows first (same rule the boxplots above already use).
        valid = .!ismissing.(sim_data[!, resp]) .& isfinite.(coalesce.(sim_data[!, resp], NaN))
        f = @eval @formula($resp ~ 1 + group + (1 + group | tbl) + (1 | indiv_id))
        m = fit(MixedModel, f, sim_data[valid, :]); show(fh, m); println(fh, "\n")
    catch e
        println(fh, "Could not fit LMM for $resp: $e")
    end
end
open(joinpath(out_dir, "statistical_summary.txt"), "w") do fh
    println(fh, "Linear Mixed-Effects Model Summary (regenerated $(now()))")
    # (1 | indiv_id) avoids pseudoreplication: each individual trace is refit
    # from all 25 tables, so those fits are repeated measures of one sample,
    # not independent replicates — see workflow_group_trace.jl for detail.
    println(fh, "Model: response ~ 1 + group + (1 + group | tbl) + (1 | indiv_id)\n")
    println(fh, "#"^64)
    println(fh, "# PRIMARY — model-free AP features (feat_max_dvdt is the g_Na proxy)")
    println(fh, "#"^64)
    for r in feat_cols; lmm(fh, r); end
    println(fh, "\n" * "#"^64)
    println(fh, "# SECONDARY — fitted HH parameters")
    println(fh, "# WARNING: g_Na is NON-IDENTIFIABLE (see report.jmd Critical Findings)")
    println(fh, "#"^64)
    for r in opt_par_group_names; lmm(fh, r); end
end
println("Statistical summary regenerated at $(joinpath(out_dir, "statistical_summary.txt"))")
println("Done — no re-fitting required.")
