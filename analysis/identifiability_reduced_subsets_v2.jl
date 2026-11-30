# analysis/identifiability_reduced_subsets_v2.jl
#
# Follow-up to identifiability_reduced_subsets.jl. That script re-optimised
# the free-parameter subset at each fixed g_Na grid point with a SINGLE
# NelderMead run started from par_0. The resulting profiles showed a sharp
# drop to a local optimum near g_Na~35-95, then a hard FLAT CEILING for all
# higher g_Na values (the "no AP fires" quiescence-penalty value, identical
# across dozens of grid points) — that flat ceiling is a symptom of NelderMead
# getting stuck in the no-fire basin, not evidence the model truly cannot fire
# at high g_Na with the right compensating kinetics. A local method cannot
# tell "the trace forbids this g_Na" apart from "my optimizer didn't find the
# firing regime for this g_Na".
#
# This version replaces the per-grid-point re-fit with the SAME global search
# the real pipeline uses (BlackBoxOptim via global_optimize, then a NelderMead
# polish via optimize_model) — i.e. a genuine profile likelihood, not a
# single-start local one. It also repeats the test on 3 different traces
# (WT #1, P #1, EPN #1) to check whether any "identifiable" g_Na estimate is
# a property of the trace or an artifact of one recording.
#
# Run from the project root:
#   julia --project=. -t 4 analysis/identifiability_reduced_subsets_v2.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl"))
include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
using CSV, DataFrames, Plots, Printf, Dates

traces = [
    ("WT_1",  "Atratus_WT.csv",  2),
    ("P_1",   "Atratus_P.csv",   2),
    ("EPN_1", "Atratus_EPN.csv", 2),
]

n_points = 11
gNa_vals = collect(range(10.0, 400.0, length=n_points))

subsets = [
    ("g_Na + g_K",             (:g_K,)),
    ("g_Na + g_K + M_2",       (:g_K, :M_2)),
    ("g_Na + g_K + M_2 + M_1", (:g_K, :M_2, :M_1)),
]

# Modest budget per grid point: global_optimize's default full 8-D search
# uses up to 20_000 evals; these subsets are 1-3 D (g_Na fixed, so only the
# `free` names below are actually searched), so far fewer evals should
# suffice to find the true global optimum at each fixed g_Na.
const MAX_EVALS = 4000

results = Dict{Tuple{String,String}, Vector{Float64}}()

open(joinpath(@__DIR__, "identifiability_reduced_subsets_v2_log.txt"), "w") do log
    println(log, "Generated: $(now())")
    println(log, "Method: global_optimize (BlackBoxOptim, max_evals=$MAX_EVALS) + NelderMead polish, per g_Na grid point")
    println(log, "g_Na grid: $n_points points, $(first(gNa_vals)) to $(last(gNa_vals)) mS/cm^2\n")

    for (tname, file, col) in traces
        df    = CSV.read(joinpath(data_folder, file), DataFrame; header=4, missingstring="")
        trace = collect(skipmissing(df[:, col]))
        time  = collect(skipmissing(df[:, col-1]))
        ap0   = ActionPotentialModel.ActionPotential(par_0, trace, time, name=tname)
        ActionPotentialModel.find_foot!(ap0)
        @printf("\n=== Trace %s: RMP=%.2f tot_wait=%.3f stim_d=%.3f ===\n",
                tname, ap0.params.RMP, ap0.tot_wait, ap0.stim_d)
        println(log, "=== Trace $tname: RMP=$(ap0.params.RMP) tot_wait=$(ap0.tot_wait) stim_d=$(ap0.stim_d) ===")

        for (label, free) in subsets
            scores = Vector{Float64}(undef, n_points)
            for i in 1:n_points
                ap = ActionPotentialModel.ActionPotential(
                        merge(par_0, (g_Na = gNa_vals[i],)), trace, time, name=tname)
                ap.tot_wait = ap0.tot_wait; ap.stim_d = ap0.stim_d
                ap.stim_h = ap0.stim_h; ap.stim_dim = ap0.stim_dim
                ap.params = merge(ap.params, (RMP = ap0.params.RMP,))

                gr = ActionPotentialModel.global_optimize(ap, free;
                        max_evals=MAX_EVALS, bounds=par_bounds)
                ActionPotentialModel.update_model!(ap, gr["par"])
                fr = ActionPotentialModel.optimize_model(ap, free; bounds=par_bounds)
                scores[i] = fr["value"]
                @printf("  [%s | %s] g_Na=%.1f -> SSE=%.1f\n", tname, label, gNa_vals[i], scores[i])
            end
            results[(tname, label)] = scores
            best = minimum(scores)
            rel_mask = scores .<= best * 1.01
            ci_lo, ci_hi = gNa_vals[findfirst(rel_mask)], gNa_vals[findlast(rel_mask)]
            spread_ratio = maximum(scores) / best
            msg = @sprintf("%-8s %-26s best SSE=%9.1f at g_Na=%6.1f | within 1%% of best: g_Na in [%6.1f, %6.1f] (%d/%d pts) | max/min ratio=%.2fx",
                            tname, label, best, gNa_vals[argmin(scores)], ci_lo, ci_hi, count(rel_mask), n_points, spread_ratio)
            println(msg); println(log, msg); flush(stdout); flush(log)
        end
    end
end

p = plot(xlabel="g_Na (mS/cm²)", ylabel="Profile SSE (log scale)", yscale=:log10,
         title="g_Na identifiability (global-search profile) by trace + subset",
         legend=:outertopright, size=(1000, 550))
for (tname, _, _) in traces, (label, _) in subsets
    plot!(p, gNa_vals, results[(tname, label)] .+ 1.0, label="$tname / $label", lw=2, marker=:circle, markersize=3)
end
savefig(p, joinpath(@__DIR__, "identifiability_reduced_subsets_v2.png"))
println("\nSaved: analysis/identifiability_reduced_subsets_v2.png")
println("Saved: analysis/identifiability_reduced_subsets_v2_log.txt")
