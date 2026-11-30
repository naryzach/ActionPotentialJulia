# analysis/model_free_features_real_traces.jl
#
# CORRECTED model-free feature comparison across genotypes.
#
# Bug found while investigating a user request about foot-centering: worker_functions.jl's
# run_group_fit() (used by the `group` workflow, which produced the "headline" 4/36
# significant-timing-features result in report.jmd) extracts feat_* columns via
# extract_ap_features(ap) WITHOUT use_experimental=true -- i.e. from the FITTED
# SIMULATED trace (ap.Vs), not the real recording (ap.AP_val). Since each of the 25
# per-table refits uses a different Sobol-randomised nuisance-parameter draw, the
# simulated trace (and hence feat_max_dvdt/feat_APD50/etc.) varies table-to-table for
# the SAME real individual -- these are not the "model-free, identifiable, measured
# directly from each trace" observables the report claims them to be; they are
# refit-dependent, contaminated by which nuisance parameters happened to be drawn.
# (This is visible directly in the existing LMM output: feat_max_dvdt's `tbl` random
# effect has variance 139.4 and a `tbl`-by-group interaction, which is only possible if
# the response actually changes across tables for a fixed individual -- a real
# experimental measurement can't do that.)
#
# The `traces` workflow's fit_trace() (worker_functions.jl) does NOT have this bug --
# it already calls extract_ap_features(ap; use_experimental=true), and ap.tot_wait is
# fit per-trace by find_foot!() directly against that trace's own real recording
# (ap.AP_val), which is exactly the per-trace foot-centering the user asked about:
# every timing feature (t_peak_ms, t_threshold_ms, APD50) is computed relative to
# ap.tot_wait (see ActionPotential.jl, extract_ap_features docstring: "All times are
# relative to the stimulus onset"), not the arbitrary/loose recording-start crop.
# Additionally, find_foot!'s synthetic stimulus charge integral
# (stim_h*stim_d/(stim_dim+1)) is held at the SAME fixed value for every trace (derived
# from the ActionPotential constructor's hardcoded defaults, never from per-trace data),
# so the "amount of charge" driving the fitted upslope is already standardized across
# traces -- only the onset time, duration and shape are allowed to adapt per trace.
#
# So: the correctly-centered, correctly-sourced real feature values for all 30 traces
# ALREADY EXIST in Parameter_Files/Trace/latest/*.csv (written by the `traces`
# workflow) -- no new fits are needed. Because these features don't depend on the
# fitted/nuisance parameters at all (only on the real recording + its own fitted
# foot), there is exactly ONE real observation per individual -- no table
# pseudoreplication, so a simple per-individual group comparison (not a mixed model
# with a `tbl` random effect) is the statistically correct test here.
#
# This script loads those three CSVs, and for each feat_* column runs an exact
# permutation test (label-shuffling ANOVA F-stat, dependency-free -- no Distributions.jl
# needed) for the omnibus 3-group difference, plus pairwise P-vs-WT and EPN-vs-WT mean-
# difference permutation tests (matching the LMM's WT-referenced contrasts for
# comparability with the earlier, bug-affected result).
using CSV, DataFrames, Statistics, Random, Printf

const _ROOT = dirname(@__DIR__)

files = [("WT", joinpath(_ROOT, "Parameter_Files/Trace/latest/Atratus_WT_trace_parameters.csv")),
         ("P",  joinpath(_ROOT, "Parameter_Files/Trace/latest/Atratus_P_trace_parameters.csv")),
         ("EPN",joinpath(_ROOT, "Parameter_Files/Trace/latest/Atratus_EPN_trace_parameters.csv"))]

dfs = DataFrame[]
for (g, f) in files
    d = CSV.read(f, DataFrame)
    d.group = fill(g, nrow(d))
    push!(dfs, d)
end
data = vcat(dfs...; cols=:union)
feat_cols = [c for c in names(data) if startswith(c, "feat_")]
sort!(feat_cols; by = c -> (c == "feat_max_dvdt" ? "" : c))

println("Loaded $(nrow(data)) real traces: ", combine(groupby(data, :group), nrow => :n))

Random.seed!(20260906)
const N_PERM = 100_000

# One-way ANOVA F-statistic (omnibus test across all 3 groups)
function anova_F(vals::Vector{Float64}, groups::Vector{String})
    gnames = unique(groups)
    grand  = mean(vals)
    ss_between = sum(length(vals[groups .== g]) * (mean(vals[groups .== g]) - grand)^2 for g in gnames)
    ss_within  = sum(sum((vals[groups .== g] .- mean(vals[groups .== g])).^2) for g in gnames)
    df_b, df_w = length(gnames) - 1, length(vals) - length(gnames)
    (ss_within <= 0 || df_w <= 0) && return 0.0
    return (ss_between / df_b) / (ss_within / df_w)
end

function perm_test_omnibus(vals::Vector{Float64}, groups::Vector{String}; n_perm=N_PERM)
    obs = anova_F(vals, groups)
    count_ge = 0
    shuffled = copy(groups)
    for _ in 1:n_perm
        shuffle!(shuffled)
        count_ge += anova_F(vals, shuffled) >= obs
    end
    return obs, count_ge / n_perm
end

function perm_test_pairwise(vals::Vector{Float64}, groups::Vector{String}, g1::String, g2::String; n_perm=N_PERM)
    mask = (groups .== g1) .| (groups .== g2)
    v, g = vals[mask], groups[mask]
    obs = mean(v[g .== g2]) - mean(v[g .== g1])
    count_ge = 0
    shuffled = copy(g)
    for _ in 1:n_perm
        shuffle!(shuffled)
        d = mean(v[shuffled .== g2]) - mean(v[shuffled .== g1])
        count_ge += abs(d) >= abs(obs)
    end
    return obs, count_ge / n_perm
end

results = DataFrame(feature=String[], n_WT=Int[], n_P=Int[], n_EPN=Int[],
                     mean_WT=Float64[], mean_P=Float64[], mean_EPN=Float64[],
                     F_omnibus=Float64[], p_omnibus=Float64[],
                     diff_P_vs_WT=Float64[], p_P_vs_WT=Float64[],
                     diff_EPN_vs_WT=Float64[], p_EPN_vs_WT=Float64[])

for feat in feat_cols
    valid = .!ismissing.(data[!, feat]) .& isfinite.(coalesce.(data[!, feat], NaN))
    sub = data[valid, [feat, "group"]]
    vals = Float64.(sub[!, feat])
    groups = String.(sub.group)
    nrow(sub) < 5 && continue

    F, p_omni = perm_test_omnibus(vals, groups)
    dP, pP     = perm_test_pairwise(vals, groups, "WT", "P")
    dE, pE     = perm_test_pairwise(vals, groups, "WT", "EPN")

    means = Dict(g => mean(vals[groups .== g]) for g in unique(groups))
    ns    = Dict(g => count(==(g), groups) for g in unique(groups))

    push!(results, (feat, get(ns,"WT",0), get(ns,"P",0), get(ns,"EPN",0),
                     get(means,"WT",NaN), get(means,"P",NaN), get(means,"EPN",NaN),
                     F, p_omni, dP, pP, dE, pE))

    @printf("%-22s F=%6.2f p_omni=%.4f | P-WT: diff=%9.3f p=%.4f | EPN-WT: diff=%9.3f p=%.4f\n",
            feat, F, p_omni, dP, pP, dE, pE)
end

out = joinpath(@__DIR__, "model_free_features_real_traces.csv")
CSV.write(out, results)
println("\nSaved: $out")

n_sig_omni = count(<(0.05), results.p_omnibus)
n_sig_pair = count(<(0.05), results.p_P_vs_WT) + count(<(0.05), results.p_EPN_vs_WT)
println("\n$(n_sig_omni)/$(nrow(results)) features have omnibus p<0.05 (permutation test, exact, no distributional assumption)")
println("$(n_sig_pair)/$(2*nrow(results)) pairwise (P-vs-WT, EPN-vs-WT) contrasts have p<0.05")
