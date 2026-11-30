# analysis/gNa_fixed_kinetics_by_group.jl
#
# Direct test of the user's identifiability hypothesis, now literature-motivated:
# Del Carlo et al. 2024 (eLife reviewed preprint 94633, "Coevolution with toxic
# prey produces functional trade-offs in sodium channels of predatory snakes")
# heterologously expressed the WT and EPN (Th. atratus, 3-substitution:
# D1277E/A1281P/D1568N) Nav1.4 channels studied in THIS project (same "EPN"
# label) and report, by whole-cell/noise-analysis electrophysiology:
#   - voltage-dependence of activation is IDENTICAL across WT/EPN (and a third,
#     non-EPN variant) -- i.e. m-gate kinetics do not differ by genotype
#   - voltage-dependence of inactivation is also unchanged across variants
#   - EPN's unitary Na+ conductance is ~29-30% LOWER than WT (p=0.032); the
#     other resistant variant tested (not present in this dataset) is ~54% lower
#   - i.e. ONLY current magnitude (g_Na) differs; gating kinetics do not.
#
# This directly justifies the reduced-subset approach explored in
# identifiability_reduced_subsets*.jl with literature-anchored (not arbitrary
# par_0) fixed kinetics: hold every m/h/n-gate parameter at par_0 for ALL
# groups (as the paper says they should be shared) and free ONLY g_Na (plus a
# g_Na+g_K variant, since g_K is not addressed by the Na-channel paper and
# could still be a nuisance confound) -- fit EVERY real trace this way and
# compare g_Na directly across WT/P/EPN. This is cheap (30 single/double-
# parameter fits, no Sobol nuisance-resampling) and testable without touching
# the underlying HH model or the main pipeline.
#
# Prediction from the literature, if the trace data + model are informative
# enough to see it: EPN g_Na should come out ~25-35% below WT; P (presumably a
# subset of the 3 EPN substitutions) somewhere between WT and EPN or close to WT.
#
# Run from the project root:
#   julia --project=. analysis/gNa_fixed_kinetics_by_group.jl
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl"))
include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
using CSV, DataFrames, Printf, Statistics

trace_files = [("WT", "Atratus_WT.csv"), ("P", "Atratus_P.csv"), ("EPN", "Atratus_EPN.csv")]

subsets = [
    ("g_Na alone", (:g_Na,)),
    ("g_Na + g_K", (:g_Na, :g_K)),
]

rows = DataFrame(group=String[], indiv=Int[], subset=String[],
                  g_Na=Float64[], g_K=Float64[], RMP=Float64[],
                  score=Float64[], converged=Bool[])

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
        for (label, free) in subsets
            ap = ActionPotentialModel.ActionPotential(par_0, trace, time, name="$(group)_$i")
            res = ActionPotentialModel.optimize!(ap, free; bounds=par_bounds, max_evals=8000)
            @printf("%-4s #%-2d [%-11s] g_Na=%7.2f g_K=%6.2f RMP=%7.2f score=%10.1f conv=%s\n",
                    group, i, label, res["par"].g_Na, res["par"].g_K, res["par"].RMP,
                    res["value"], res["convergence"])
            push!(rows, (group, i, label, res["par"].g_Na, res["par"].g_K, res["par"].RMP,
                          res["value"], res["convergence"]))
            flush(stdout)
        end
    end
end

out_path = joinpath(@__DIR__, "gNa_fixed_kinetics_by_group.csv")
CSV.write(out_path, rows)
println("\nSaved: $out_path")

for (label, _) in subsets
    println("\n=== $label ===")
    for (group, _) in trace_files
        sub = filter(r -> r.group == group && r.subset == label, rows)
        gvals = sub.g_Na
        @printf("  %-4s n=%2d  g_Na mean=%7.2f  sd=%6.2f  median=%7.2f  min=%6.2f  max=%6.2f\n",
                group, length(gvals), mean(gvals), std(gvals), median(gvals), minimum(gvals), maximum(gvals))
    end
    wt = filter(r -> r.group == "WT" && r.subset == label, rows).g_Na
    for group in ("P", "EPN")
        gv = filter(r -> r.group == group && r.subset == label, rows).g_Na
        pct = 100 * (mean(gv) - mean(wt)) / mean(wt)
        @printf("  %s vs WT: %+.1f%% (literature prediction for EPN: ~-30%%)\n", group, pct)
    end
end
