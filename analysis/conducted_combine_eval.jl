# analysis/conducted_combine_eval.jl
#
# Evaluation of ways of combining the posterior copies of one recording, on simulated fibers with known
# truth (sampling step: analysis/conducted_combine_run.jl sim ...; rules: analysis/conducted_combine_common.jl).
# Disjoint subsets of the copies (12 x 4, 4 x 12, 2 x 24, 1 x 48) stand in for independent runs at four efforts.
#
#   julia --project=. analysis/conducted_combine_eval.jl [file]
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
include(joinpath(_ROOT, "conducted.jl")); using .ConductedAP; const CA = ConductedAP
using Statistics, Printf, Serialization, Random, CSV, DataFrames
include(joinpath(@__DIR__, "conducted_combine_common.jl"))

const FILE = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "conducted_combine_sim_thorough_41.jls")
const CURRENT_FLOOR = CA.FLOOR

# ------------------------------------------------------------------ data
raw = deserialize(FILE)
entries = [e for k in sort(collect(keys(raw.done))) for e in raw.done[k]]
sort!(entries; by=e -> e.trace)
cases = deserialize(joinpath(@__DIR__, raw.data == "sim" ? "calib_cases_120.jls" : "robust_$(raw.data)_60.jls"))
function truth(e)
    c = cases[e.trace]
    if raw.data == "sim"
        h = AM.infty_h(c.rest, c.p)
        (I_Na=c.I_Na_true, g_open=c.g_open_true, g_avail=c.g.g_Na * h, g_Na=c.g.g_Na, h_rest=h)
    else                                                   # the robustness cases carry their truth directly
        (I_Na=c.I_Na, g_open=c.g_open, g_avail=c.g_avail, g_Na=c.g_Na, h_rest=NaN)
    end
end
const R = raw.replicas
const DESIGNS_USED = [d for d in DESIGNS if d.r <= R]
@printf("%s: %d simulated fibers, %d copies each, %d draws per copy\n", basename(FILE), length(entries), R, raw.keep)
check_against_production(entries[1], R)

# ------------------------------------------------------------------ estimates for every (rule, design, fiber, subset)
# results[(rule, r)][fiber][subset] = (median, 5 %, 95 %) of every quantity
results = Dict{Tuple{String,Int},Vector{Vector{Any}}}()
for d in DESIGNS_USED, rule in RULES
    results[(rule.name, d.r)] = [[estimate(rule, e, collect(bl)) for bl in blocks_of(d.r, R)] for e in entries]
end

function solve_floor(err, s)               # smallest extra SD(log) giving 90 % coverage of |err| <= 1.645 sqrt(s^2 + f^2)
    cov(f) = mean(abs.(err) .<= 1.645 .* sqrt.(s .^ 2 .+ f^2))
    cov(0.0) >= 0.9 && return 0.0
    lo, hi = 0.0, 3.0
    for _ in 1:60; mid = (lo + hi) / 2; cov(mid) < 0.9 ? (lo = mid) : (hi = mid); end
    hi
end

# fibers: indices to use (default all)
function metrics(rule, r, q; fibers=eachindex(entries), floor_from=nothing)
    qi = getfield(QI, q); res = results[(rule, r)]
    err = Float64[]; s = Float64[]; pair = Float64[]
    for k in fibers
        e = entries[k]; subsets = res[k]; t = getfield(truth(e), q)
        for sub in subsets
            md, lo, hi = sub[qi]
            push!(err, log(max(md, 1e-9) / t)); push!(s, log(max(hi, 1e-9) / max(lo, 1e-9)) / 3.29)
        end
        for a in 1:length(subsets), b in a+1:length(subsets)
            push!(pair, abs(log(subsets[a][qi][1] / subsets[b][qi][1])))
        end
    end
    f = floor_from === nothing ? solve_floor(err, s) : floor_from
    cur = haskey(CURRENT_FLOOR, q) ? mean(abs.(err) .<= 1.645 .* sqrt.(s .^ 2 .+ getfield(CURRENT_FLOOR, q)^2)) : NaN
    (med_err=median(abs.(err)), p90_err=quantile(abs.(err), 0.9), bias=median(err), rep_med=isempty(pair) ? NaN : median(pair),
     rep_p90=isempty(pair) ? NaN : quantile(pair, 0.9), rep_gt15=isempty(pair) ? NaN : mean(pair .> 0.15), floor=f,
     halfwidth=median(1.645 .* sqrt.(s .^ 2 .+ f^2)), cov_now=cur, cov_floor=mean(abs.(err) .<= 1.645 .* sqrt.(s .^ 2 .+ f^2)), sd_raw=median(s), n=length(err))
end

rows = DataFrame()
println("\nColumns: median and 90th percentile of |log(estimate/truth)| (0.10 = 10 %); bias = median log error; spread between disjoint subsets of copies (median, 90th pct, share above 15 %);",
        "\n         floor = extra SD(log) needed for 90 % coverage; half-w = median half-width (log) of the calibrated 90 % interval (smaller = sharper at the same coverage);",
        "\n         cover = coverage of the interval with the CURRENT floor ", CURRENT_FLOOR)
for q in (QS..., :g_Na)
    println("\n================ ", q, " ================")
    for d in DESIGNS_USED
        @printf("\n%s\n%-22s | %6s %6s %6s | %7s %7s %5s | %6s %6s %5s\n", d.label, "rule", "med", "p90", "bias", "rep.med", "rep.p90", ">15%", "floor", "half-w", "cover")
        for rule in RULES
            m = metrics(rule.name, d.r, q)
            push!(rows, (quantity=String(q), copies=d.r, rule=rule.name, m...))
            @printf("%-22s | %6.3f %6.3f %+6.3f | %7.3f %7.3f %4.0f%% | %6.3f %6.3f %5s\n", rule.name, m.med_err, m.p90_err, m.bias, m.rep_med, m.rep_p90, 100m.rep_gt15,
                    m.floor, m.halfwidth, isnan(m.cov_now) ? "  -" : @sprintf("%4.0f%%", 100m.cov_now))
        end
    end
end
CSV.write(joinpath(@__DIR__, "conducted_combine_eval_$(raw.data).csv"), rows)

# ------------------------------------------------------------------ honest check of the calibrated floor: calibrate on odd fibers, test on even ones
println("\n================ floor calibrated on odd-numbered fibers, coverage on even-numbered ones (and the reverse) ================")
odd = filter(isodd, eachindex(entries)); even = filter(iseven, eachindex(entries))
@printf("%-8s %-7s %-22s | floor(odd) floor(even) | coverage on even / on odd with the other half's floor (want 90%%)\n", "quantity", "copies", "rule")
for q in QS, r in unique([4, 12, R]), rn in ("E (original)", MAIN)
    fo = metrics(rn, r, q; fibers=odd).floor; fe = metrics(rn, r, q; fibers=even).floor
    ce = metrics(rn, r, q; fibers=even, floor_from=fo).cov_floor; co = metrics(rn, r, q; fibers=odd, floor_from=fe).cov_floor
    @printf("%-8s %-7d %-22s | %7.3f %7.3f      | %5.0f%% / %5.0f%%\n", q, r, rn, fo, fe, 100ce, 100co)
end

# ------------------------------------------------------------------ mode structure of the 48-copy sets
println("\n================ modes found among the 48 copies (eps = 0.47) ================")
nmodes = [maximum(CA.copy_modes(feats(e, 1:R), 0.47)) for e in entries]
@printf("fibers with 1 / 2 / 3 / more modes: %d / %d / %d / %d\n", count(==(1), nmodes), count(==(2), nmodes), count(==(3), nmodes), count(>(3), nmodes))
for (e, nm) in zip(entries, nmodes)
    nm == 1 && continue
    ids = 1:R; lab = CA.copy_modes(feats(e, ids), 0.47); logz = Float64[e.summary[i].logz for i in ids]
    ga = Float64[e.summary[i].g_avail for i in ids]; t = truth(e)
    @printf("\n%s  truth g_avail %.1f  I_Na %.0f\n  mode copies  g_avail(median)  log-evidence(mean-exp, relative)  best-nll(min, relative)\n", e.name, t.g_avail, t.I_Na)
    lz = [CA.logmeanexp(logz[lab .== k]) for k in 1:nm]; bn = [minimum(e.summary[i].best_nll for i in findall(==(k), lab)) for k in 1:nm]
    for k in sortperm(lz, rev=true)
        @printf("  %4d %6d  %12.1f  %12.1f  %12.1f\n", k, count(==(k), lab), median(ga[lab .== k]), lz[k] - maximum(lz), bn[k] - minimum(bn))
    end
    est(rule) = estimate(rule, e, collect(ids))[QI.g_avail][1]
    @printf("  g_avail estimate:  E %.1f   U %.1f   M(0.47, a=0) %.1f\n", est(RULES[1]), est(RULES[2]), est(rule_named(MAIN)))
end

# ------------------------------------------------------------------ is the evidence of a copy informative inside one mode?
println("\n================ within-mode information in a copy's evidence ================")
spearman(x, y) = cor(invperm(sortperm(x)), invperm(sortperm(y)))
cors = Float64[]; sdz = Float64[]
for (e, nm) in zip(entries, nmodes)
    nm == 1 || continue
    logz = Float64[e.summary[i].logz for i in 1:R]
    err = [abs(log(e.summary[i].g_avail / truth(e).g_avail)) for i in 1:R]
    push!(cors, spearman(logz, err)); push!(sdz, std(logz))
end
@printf("single-mode fibers: %d;  mean Spearman correlation between a copy's log evidence and its |log error| of g_avail: %+.3f  (SE %.3f)   [negative = higher evidence is more accurate]\n",
        length(cors), mean(cors), std(cors) / sqrt(length(cors)))
@printf("sd of log evidence between the copies of a single-mode fiber: median %.2f (10-90%%: %.2f - %.2f)\n", median(sdz), quantile(sdz, 0.1), quantile(sdz, 0.9))
