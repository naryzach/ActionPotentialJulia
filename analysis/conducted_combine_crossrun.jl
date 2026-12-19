# analysis/conducted_combine_crossrun.jl
#
# Two independent 48-copy runs on the real recordings (analysis/conducted_combine_run.jl real thorough 51 / 52):
# how well does each rule for combining the copies reproduce its own answer in the other run?
#
#   julia --project=. analysis/conducted_combine_crossrun.jl [fileA] [fileB]
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
include(joinpath(_ROOT, "conducted.jl")); using .ConductedAP; const CA = ConductedAP
using Statistics, Printf, Serialization, Random
include(joinpath(@__DIR__, "conducted_combine_common.jl"))

const FA = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "conducted_combine_real_thorough_51.jls")
const FB = length(ARGS) >= 2 ? ARGS[2] : joinpath(@__DIR__, "conducted_combine_real_thorough_52.jls")
load(f) = (r = deserialize(f); es = [e for k in sort(collect(keys(r.done))) for e in r.done[k]]; sort!(es; by=e -> e.trace); (raw=r, entries=es))
A = load(FA); B = load(FB)
const R = A.raw.replicas; const n = length(A.entries)
@assert R == B.raw.replicas && n == length(B.entries) && all(a.name == b.name for (a, b) in zip(A.entries, B.entries))
group(e) = endswith(e.name, "-WT") ? "WT" : endswith(e.name, "-EPN") ? "EPN" : "P"
groups = [group(e) for e in A.entries]
names_ = [e.name for e in A.entries]

rules = [rule_named("E (original)"), rule_named("U (equal)"), rule_named(MAIN), rule_named("M(eps=0.47, a=1.0)"), rule_named("W(delta=6)"), rule_named("W(delta=12)"), rule_named("W(delta=20)")]
est(S, rule) = [estimate(rule, e, 1:R) for e in S.entries]
EA = Dict(rule.name => est(A, rule) for rule in rules); EB = Dict(rule.name => est(B, rule) for rule in rules)

println("================ agreement between two independent 48-copy runs, per recording: |log ratio| of the posterior medians (0.10 = 10 %) ================")
@printf("%-8s %-22s | %7s %7s %7s %7s\n", "quantity", "rule", "median", "90th", "max", "n>0.15")
for q in QS, rule in rules
    qi = getfield(QI, q)
    d = [abs(log(EA[rule.name][j][qi][1] / EB[rule.name][j][qi][1])) for j in 1:n]
    @printf("%-8s %-22s | %7.3f %7.3f %7.3f %7d\n", q, rule.name, median(d), quantile(d, 0.9), maximum(d), count(>(0.15), d))
end

println("\n================ the recordings that disagree most (available conductance): median (5 % - 95 %) in run A / run B ================")
hard = ["VLT097-AP5-atratus-P", "CRF3106-AP1-atratus-EPN", "CRF3112-AP9-atratus-EPN", "CRF3110-AP6-atratus-EPN", "CRF3609-AP3-atratus-WT",
        "CRF3619-AP2-atratus-WT", "CRF3620-AP3-atratus-WT", "MTJH1703-AP1-atratus-P", "CRF2942-AP2-atratus-EPN"]
shown = ["E (original)", MAIN, "W(delta=12)"]
@printf("%-26s", "recording"); for rn in shown; @printf(" | %-40s", rn); end; println()
for nm in hard
    j = findfirst(==(nm), names_); j === nothing && continue
    @printf("%-26s", nm)
    for rn in shown
        a = EA[rn][j][QI.g_avail]; b = EB[rn][j][QI.g_avail]
        @printf(" | %6.1f (%5.1f-%6.1f) / %6.1f (%5.1f-%6.1f)", a[1], a[2], a[3], b[1], b[2], b[3])
    end
    println()
end
# every recording where any of the three disagrees by more than 15 %
println("\nall recordings where run A and run B differ by more than 15 % in available conductance under at least one of E, M, W12:")
for j in 1:n
    d = [abs(log(EA[rn][j][QI.g_avail][1] / EB[rn][j][QI.g_avail][1])) for rn in shown]
    any(>(0.15), d) && @printf("  %-26s  E %5.2f   M %5.2f   W12 %5.2f   (medians A/B: E %.1f/%.1f, W12 %.1f/%.1f)\n", names_[j], d[1], d[2], d[3],
                               EA[shown[1]][j][QI.g_avail][1], EB[shown[1]][j][QI.g_avail][1], EA[shown[3]][j][QI.g_avail][1], EB[shown[3]][j][QI.g_avail][1])
end

function perm_p(y, g, a, b; nperm=50_000, rng=Xoshiro(1))
    m = (g .== a) .| (g .== b); x = y[m]; lab = g[m]
    obs = abs(mean(x[lab .== b]) - mean(x[lab .== a])); s = copy(lab); k = 0
    for _ in 1:nperm; shuffle!(rng, s); k += abs(mean(x[s .== b]) - mean(x[s .== a])) >= obs - 1e-12; end
    k / nperm
end
function ratio_p(meds, b)
    y = log.(max.(meds, 1e-9)); exp(mean(y[groups .== b]) - mean(y[groups .== "WT"])), perm_p(y, groups, "WT", b)
end
println("\n================ genotype ratios of the available conductance in the two runs (48 copies each): ratio (permutation p) ================")
@printf("%-12s | %-34s | %-34s\n", "comparison", "run A:  E / M / W12", "run B:  E / M / W12")
for b in ("P", "EPN")
    cellsA = [ratio_p([EA[rn][j][QI.g_avail][1] for j in 1:n], b) for rn in shown]
    cellsB = [ratio_p([EB[rn][j][QI.g_avail][1] for j in 1:n], b) for rn in shown]
    @printf("%-12s | %s | %s\n", b * "/WT", join((@sprintf("%.2f (%.3f)", c...) for c in cellsA), "  "), join((@sprintf("%.2f (%.3f)", c...) for c in cellsB), "  "))
end

println("\n================ width of the raw 90 % interval (log of hi/lo, median over recordings) at 48 copies, available conductance ================")
for rn in shown
    wa = [log(EA[rn][j][QI.g_avail][3] / EA[rn][j][QI.g_avail][2]) for j in 1:n]
    wb = [log(EB[rn][j][QI.g_avail][3] / EB[rn][j][QI.g_avail][2]) for j in 1:n]
    @printf("%-22s median %.2f / %.2f   90th percentile %.2f / %.2f   widest %.2f / %.2f\n", rn, median(wa), median(wb), quantile(wa, 0.9), quantile(wb, 0.9), maximum(wa), maximum(wb))
end
