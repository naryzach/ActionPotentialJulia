# analysis/conducted_combine_tables.jl — the tables of the report (markdown) from the CSV files of conducted_combine_eval.jl
using CSV, DataFrames, Printf
const SETS = [("sim", "matched equations (120 fibres)"), ("squid", "squid-axon rate laws (60)"), ("drift", "baseline drift (60)")]
const RULES = ["E (original)", "M(eps=0.47, a=0.0)", "W(delta=12)"]
const LABEL = Dict("E (original)" => "evidence", "M(eps=0.47, a=0.0)" => "mode", "W(delta=12)" => "window", "U (equal)" => "equal")
pct(x) = @sprintf("%.0f%%", 100x)
println("| fibres | copies | rule | median error | 90th percentile error | disagreement between runs: 90th percentile | pairs of runs differing by >15% | floor | 90% half-width |")
println("|---|---|---|---|---|---|---|---|---|")
for q in ("g_avail",), (key, lab) in SETS
    f = joinpath(@__DIR__, "conducted_combine_eval_$(key).csv"); isfile(f) || continue
    d = CSV.read(f, DataFrame)
    for c in (4, 12), r in RULES
        row = d[(d.quantity .== q) .& (d.copies .== c) .& (d.rule .== r), :][1, :]
        @printf("| %s | %d | %s | %s | %s | %s | %s | %.3f | %.2f |\n", lab, c, LABEL[r], pct(exp(row.med_err) - 1), pct(exp(row.p90_err) - 1), pct(exp(row.rep_p90) - 1), pct(row.rep_gt15), row.floor, row.halfwidth)
    end
end
println("\n(peak current and open conductance, matched fibres, 4 copies)")
println("| quantity | rule | median error | 90th percentile error | disagreement between runs: 90th percentile | floor |")
println("|---|---|---|---|---|---|")
d = CSV.read(joinpath(@__DIR__, "conducted_combine_eval_sim.csv"), DataFrame)
for q in ("I_Na", "g_open"), r in RULES
    row = d[(d.quantity .== q) .& (d.copies .== 4) .& (d.rule .== r), :][1, :]
    @printf("| %s | %s | %s | %s | %s | %.3f |\n", q, LABEL[r], pct(exp(row.med_err) - 1), pct(exp(row.p90_err) - 1), pct(exp(row.rep_p90) - 1), row.floor)
end
