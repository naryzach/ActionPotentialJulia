# analysis/conducted_combine_real.jl
#
# The comparison of the rules for combining the posterior copies, on the 30 real recordings (sampling step:
# analysis/conducted_combine_run.jl real thorough). There is no truth here, so the questions are: how much
# do the answers move between disjoint sets of copies (independent runs), and does anything about the
# genotype comparison change?
#
#   julia --project=. analysis/conducted_combine_real.jl [file] [per_trace.csv of an earlier --effort thorough run]
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
include(joinpath(_ROOT, "conducted.jl")); using .ConductedAP; const CA = ConductedAP
using Statistics, Printf, Serialization, Random, CSV, DataFrames
include(joinpath(@__DIR__, "conducted_combine_common.jl"))

const FILE = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "conducted_combine_real_thorough_51.jls")
const PREV = length(ARGS) >= 2 ? ARGS[2] : joinpath(@__DIR__, "conducted_thorough_seed1_per_trace.csv")

raw = deserialize(FILE)
entries = [e for k in sort(collect(keys(raw.done))) for e in raw.done[k]]
sort!(entries; by=e -> e.trace)
const R = raw.replicas
const n = length(entries)
group(e) = endswith(e.name, "-WT") ? "WT" : endswith(e.name, "-EPN") ? "EPN" : "P"
groups = [group(e) for e in entries]
@printf("%s: %d recordings, %d copies each\n", basename(FILE), n, R)
check_against_production(entries[1], R)

rules = [rule_named("E (original)"), rule_named("U (equal)"), rule_named(MAIN), rule_named("M(eps=0.47, a=1.0)"), rule_named("M(eps=0.25, a=0.0)"), rule_named("M(eps=0.80, a=0.0)"),
rule_named("W(delta=6)"), rule_named("W(delta=12)"), rule_named("W(delta=20)")]
est = Dict((rule.name, r) => [[estimate(rule, e, collect(bl)) for bl in blocks_of(r, R)] for e in entries] for rule in rules for r in (4, 12, 24, 48))

# ------------------------------------------------------------------ 1. how much do the answers move between disjoint sets of copies?
println("\n================ largest disagreement between disjoint sets of copies, per recording (|log ratio| of the posterior median; 0.10 = 10 %) ================")
@printf("%-8s %-7s %-22s | %7s %7s %7s %7s\n", "quantity", "copies", "rule", "median", "90th", "max", "n>0.15")
for q in QS, r in (4, 12, 24), rule in rules
    sets = est[(rule.name, r)]; qi = getfield(QI, q)
    d = [maximum(abs(log(a[qi][1] / b[qi][1])) for a in s for b in s) for s in sets]
    @printf("%-8s %-7d %-22s | %7.3f %7.3f %7.3f %7d\n", q, r, rule.name, median(d), quantile(d, 0.9), maximum(d), count(>(0.15), d))
end

# ------------------------------------------------------------------ 2. the 48-copy answers
println("\n================ the 48-copy answers: evidence rule (E) and mode-aware rule (M, eps 0.47) ================")
@printf("%-4s %-26s | %-20s | %-24s | %-24s | %5s %6s\n", "", "", "peak I_Na", "open g_Na", "available g_Na h", "modes", "w(top)")
@printf("%-4s %-26s | %9s %9s | %11s %11s | %11s %11s | %5s %6s\n", "", "", "E", "M", "E", "M", "E", "M", "", "")
flag = String[]
for (j, e) in enumerate(entries)
    E = est[("E (original)", 48)][j][1]; M = est[(MAIN, 48)][j][1]
    lab = CA.copy_modes(feats(e, 1:R), 0.47); w = weights_of(rule_named(MAIN), e, 1:R)
    wtop = maximum(sum(w[lab .== k]) for k in 1:maximum(lab))
    @printf("%-4s %-26s | %9.0f %9.0f | %11.1f %11.1f | %11.1f %11.1f | %5d %6.2f\n", groups[j], e.name, E[1][1], M[1][1], E[2][1], M[2][1], E[3][1], M[3][1], maximum(lab), wtop)
    for q in QS
        qi = getfield(QI, q)
        abs(log(M[qi][1] / E[qi][1])) > 0.15 && push!(flag, @sprintf("%s %s: E %.3g, M %.3g", e.name, q, E[qi][1], M[qi][1]))
    end
end
println("\nrecordings where the two rules differ by more than 15 % at 48 copies:\n  ", isempty(flag) ? "none" : join(flag, "\n  "))

# ------------------------------------------------------------------ 3. agreement with the earlier thorough run (another seed, evidence rule)
if isfile(PREV)
    prev = CSV.read(PREV, DataFrame)
    println("\n================ against the earlier --effort thorough run (seed 1, evidence rule): |log ratio| of the medians ================")
    @printf("%-8s %-22s | %7s %7s %7s %7s\n", "quantity", "this run, rule", "median", "90th", "max", "n>0.15")
    for q in QS, rn in ("E (original)", MAIN, "W(delta=12)", "U (equal)")
        qi = getfield(QI, q)
        d = [abs(log(est[(rn, 48)][j][1][qi][1] / prev[prev.name .== entries[j].name, q][1])) for j in 1:n]
        @printf("%-8s %-22s | %7.3f %7.3f %7.3f %7d\n", q, rn, median(d), quantile(d, 0.9), maximum(d), count(>(0.15), d))
    end
end

# ------------------------------------------------------------------ 4. the genotype comparison
function perm_p(y, g, a, b; nperm=50_000, rng=Xoshiro(1))
    m = (g .== a) .| (g .== b); x = y[m]; lab = g[m]
    obs = abs(mean(x[lab .== b]) - mean(x[lab .== a])); s = copy(lab); k = 0
    for _ in 1:nperm; shuffle!(rng, s); k += abs(mean(x[s .== b]) - mean(x[s .== a])) >= obs - 1e-12; end
    k / nperm
end
function ratio_p(meds, b)
    y = log.(max.(meds, 1e-9))
    exp(mean(y[groups .== b]) - mean(y[groups .== "WT"])), perm_p(y, groups, "WT", b)
end
println("\n================ genotype ratios (geometric mean of the posterior medians; permutation p) ================")
@printf("%-8s %-10s | %-20s | %-20s | %-20s | %s\n", "quantity", "comparison", "E, 48 copies", "M, 48 copies", "W12, 48 copies", "E / M / W12 over the twelve 4-copy sets: ratio range (p range)")
for q in QS, b in ("P", "EPN")
    qi = getfield(QI, q)
    cells = String[]
    for rn in ("E (original)", MAIN, "W(delta=12)")
        ra, p = ratio_p([est[(rn, 48)][j][1][qi][1] for j in 1:n], b); push!(cells, @sprintf("%5.2f  (p = %.3f)", ra, p))
    end
    rng_cells = String[]
    for rn in ("E (original)", MAIN, "W(delta=12)")
        rp = [ratio_p([est[(rn, 4)][j][k][qi][1] for j in 1:n], b) for k in 1:(R ÷ 4)]
        push!(rng_cells, @sprintf("%.2f-%.2f (%.3f-%.3f)", minimum(first, rp), maximum(first, rp), minimum(last, rp), maximum(last, rp)))
    end
    @printf("%-8s %-10s | %-20s | %-20s | %-20s | E %s   M %s   W12 %s\n", q, b * "/WT", cells[1], cells[2], cells[3], rng_cells[1], rng_cells[2], rng_cells[3])
end

# ------------------------------------------------------------------ 5. available conductance of the recordings with several modes or a spread of copies, under every rule
println("\n================ available conductance (48 copies) under each rule: median (5 % - 95 %) ================")
hard = ["VLT097-AP5-atratus-P", "CRF3106-AP1-atratus-EPN", "CRF3112-AP9-atratus-EPN", "CRF3110-AP6-atratus-EPN", "CRF3609-AP3-atratus-WT",
        "CRF3619-AP2-atratus-WT", "CRF3620-AP3-atratus-WT", "MTJH1703-AP1-atratus-P", "CRF2942-AP2-atratus-EPN"]
@printf("%-26s", "recording"); for rule in rules; @printf(" | %-20s", first(rule.name, 20)); end; println()
for nm in hard
    j = findfirst(e -> e.name == nm, entries); j === nothing && continue
    @printf("%-26s", nm)
    for rule in rules
        g = est[(rule.name, 48)][j][1][QI.g_avail]
        @printf(" | %5.1f (%4.1f-%5.1f)  ", g[1], g[2], g[3])
    end
    println()
end
println("\ncopies of each hard recording within 6 / 12 / 20 log units of the best copy's evidence:")
for nm in hard
    j = findfirst(e -> e.name == nm, entries); j === nothing && continue
    lz = [c.logz for c in entries[j].summary]
    @printf("  %-26s %2d / %2d / %2d of %d\n", nm, count(>=(maximum(lz) - 6), lz), count(>=(maximum(lz) - 12), lz), count(>=(maximum(lz) - 20), lz), length(lz))
end
