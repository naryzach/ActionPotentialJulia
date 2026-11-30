# analysis/identifiability_reduced_subsets.jl
#
# Tests a specific hypothesis raised about the g_Na non-identifiability finding
# in report.jmd's Critical Findings: that g_Na is unidentifiable when ALL
# kinetic parameters are free (already established — see profile_gNa.jl), but
# a smaller, biologically-motivated subset of free parameters (holding the
# rest at their default/literature-calibrated values) might make g_Na
# identifiable while still fitting the trace well.
#
# Method: profile likelihood for g_Na (fix g_Na at a grid, re-optimise the
# REMAINING free parameters in each candidate subset, record the best score),
# repeated for progressively larger free-parameter subsets:
#   1. g_Na alone (every other parameter fixed at par_0 — no refitting at all,
#      just a direct score curve)
#   2. g_Na + g_K (the classic Na/K trade-off pair)
#   3. g_Na + g_K + M_2 (+ the m-gate activation threshold)
#   4. g_Na + g_K + M_2 + M_1 (+ the m-gate scale)
#   5. The full original 8-parameter set (N_7,N_6,M_6,M_7,M_1,M_2,g_Na,g_K) —
#      the already-established flat/non-identifiable baseline, for comparison.
#
# A subset is "identifiable" here if its profile develops a well-defined
# minimum (narrow 95% CI band) rather than the flat valley seen in the full
# free set. Run from the project root:
#
#   julia --project=. -t 4 analysis/identifiability_reduced_subsets.jl
#
# Writes analysis/identifiability_reduced_subsets.png and prints a summary
# table (also saved to analysis/identifiability_reduced_subsets_log.txt).
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl"))
include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
using CSV, DataFrames, Plots, Printf, Optim

df    = CSV.read(joinpath(data_folder, "Atratus_WT.csv"), DataFrame; header=4, missingstring="")
trace = collect(skipmissing(df[:, 2]))
time  = collect(skipmissing(df[:, 1]))
ap    = ActionPotentialModel.ActionPotential(par_0, trace, time, name="WT_1")
ActionPotentialModel.find_foot!(ap)
@printf("Reference trace: WT #1, RMP=%.2f, tot_wait=%.3f, stim_d=%.3f\n",
        ap.params.RMP, ap.tot_wait, ap.stim_d)

# g_Na grid: same range/count style as the original profile_gNa.jl for
# comparability (10-400 mS/cm^2 equivalent via multiplicative range on the
# current g_Na).
n_points  = 15
gNa_vals  = collect(range(10.0, 400.0, length=n_points))

subsets = [
    ("g_Na alone",              Symbol[]),
    ("g_Na + g_K",              [:g_K]),
    ("g_Na + g_K + M_2",        [:g_K, :M_2]),
    ("g_Na + g_K + M_2 + M_1",  [:g_K, :M_2, :M_1]),
    ("Full 8-param (baseline)", [:N_7, :N_6, :M_6, :M_7, :M_1, :M_2, :g_K]),
]

static_data = (
    time_points    = ap.time_points, dt = ap.dt, experimental_trace = ap.AP_val,
    stim_d = ap.stim_d, stim_h = ap.stim_h, stim_dim = ap.stim_dim, tot_wait = ap.tot_wait,
    stabil_time = ap.stabil_time, trace_data_len = length(ap.trace_data)
)
masks = ActionPotentialModel._score_masks(ap.tot_wait, ap.time_points, ap.dt,
                                           ap.stabil_time, length(ap.trace_data))

results = Dict{String, Vector{Float64}}()
open(joinpath(@__DIR__, "identifiability_reduced_subsets_log.txt"), "w") do log
    println(log, "Reference trace: Atratus_WT #1  RMP=$(ap.params.RMP)  tot_wait=$(ap.tot_wait)  stim_d=$(ap.stim_d)")
    println(log, "g_Na grid: $(n_points) points, $(first(gNa_vals)) to $(last(gNa_vals)) mS/cm^2\n")

    for (label, free) in subsets
        scores = Vector{Float64}(undef, n_points)
        Threads.@threads for i in 1:n_points
            gNa_fixed = gNa_vals[i]
            fixed_p   = merge(ap.params, (g_Na = gNa_fixed,))
            if isempty(free)
                # No free parameters at all: just score the fixed set directly.
                iter_p = merge(fixed_p, static_data)
                scores[i] = ActionPotentialModel._calculate_score(
                    iter_p, static_data.time_points, static_data.dt,
                    static_data.experimental_trace, masks)
            else
                init_vec = [fixed_p[k] for k in free]
                scale    = [v == 0 ? 1.0 : abs(v) for v in init_vec]
                function obj(x)
                    p_vec  = x .* scale
                    iter_p = merge(fixed_p, static_data, (; zip(Tuple(free), p_vec)...))
                    s = ActionPotentialModel._calculate_score(
                        iter_p, static_data.time_points, static_data.dt,
                        static_data.experimental_trace, masks)
                    s += ActionPotentialModel._bounds_penalty(p_vec, Tuple(free), par_bounds)
                    return s
                end
                res = optimize(obj, init_vec ./ scale, NelderMead(),
                                Optim.Options(iterations=2000, f_reltol=1e-8))
                scores[i] = Optim.minimum(res)
            end
        end
        results[label] = scores
        best = minimum(scores)
        # NOTE: the classic chi-square Delta=1.92 threshold (used in
        # analysis/profile_gNa.jl / report.jmd's original identifiability
        # finding) assumes an SSE scale of O(1000), calibrated on the short,
        # coarsely-sampled average-WT trace. This script scores a single raw
        # trace at its native (much finer, dt=0.005 ms) resolution, giving a
        # far larger absolute SSE (more residual terms) for which Delta=1.92
        # is negligible — it would degenerately call EVERY subset "sharp"
        # regardless of real identifiability. Use a scale-invariant relative
        # threshold instead: how far (as a fraction of the minimum) can g_Na
        # move while the achievable SSE stays within 1% of best. A flat/non-
        # identifiable profile keeps almost the whole grid within 1%; a
        # sharply-identified one only keeps points right at the minimum.
        rel_mask   = scores .<= best * 1.01
        ci_lo, ci_hi = gNa_vals[findfirst(rel_mask)], gNa_vals[findlast(rel_mask)]
        frac_within_1pct = count(rel_mask) / n_points
        spread_ratio = maximum(scores) / best   # how much SSE varies across the WHOLE grid
        n_free = length(free) + 1  # +1 for g_Na itself
        msg = @sprintf("%-26s (%dD free): best SSE=%9.1f at g_Na=%6.1f | within 1%% of best: g_Na in [%6.1f, %6.1f] (%d/%d grid pts) | max/min SSE ratio over full grid=%.2fx",
                        label, n_free, best, gNa_vals[argmin(scores)], ci_lo, ci_hi,
                        count(rel_mask), n_points, spread_ratio)
        println(msg); println(log, msg)
        println(log, "  full SSE grid: ", [(@sprintf("%.0f", g), @sprintf("%.1f", s)) for (g,s) in zip(gNa_vals, scores)])
    end
end

p = plot(xlabel="g_Na (mS/cm²)", ylabel="Profile SSE (log scale)", yscale=:log10,
         title="g_Na identifiability vs. free-parameter subset size (WT trace 1)",
         legend=:outertopright, size=(900, 500))
for (label, _) in subsets
    plot!(p, gNa_vals, results[label] .+ 1.0, label=label, lw=2, marker=:circle, markersize=3)
end
savefig(p, joinpath(@__DIR__, "identifiability_reduced_subsets.png"))
println("\nSaved: analysis/identifiability_reduced_subsets.png")
println("Saved: analysis/identifiability_reduced_subsets_log.txt")
