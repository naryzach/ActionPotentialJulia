# analysis/identifiable_combinations.jl
#
# g_Na alone is not identifiable from the AP waveform — but SOME combination of the fitted
# parameters might be. The group workflow fits every trace 25 times (different nuisance
# draws); among those fits that are about equally good, the spread of any quantity is a
# direct measure of how well the data pin it down (a profile-likelihood-like ensemble).
#
#   1. "Sloppy / stiff" directions: eigen-decomposition of the pooled within-trace covariance
#      of the near-optimal fits' parameters (normalised to the search box). Small eigenvalues =
#      combinations the data constrain tightly.
#   2. Mechanistic derived quantities computed from each fit by simulation — peak Na current,
#      peak K current, Na charge, the m-gate midpoint and slope — and their within-trace spread
#      (SD of the log) compared with that of g_Na itself.
#   3. Genotype tests (permutation) on the quantities that ARE well determined.
#
# Run from the project root:  julia --project=. analysis/identifiable_combinations.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Random, Printf, LinearAlgebra
Random.seed!(20261206)
const KEEP = 1.25                      # keep fits within 25% of that trace's best score
const NPERM = 50_000

G = CSV.read(joinpath(_ROOT, "Parameter_Files", "Group_Trace", "latest", "All_sim_data.csv"), DataFrame)
H = CSV.read(joinpath(@__DIR__, "harmonized_features.csv"), DataFrame)
grp_order = Dict("WT" => 0, "P" => 9, "EPN" => 20); ntr = Dict("WT" => 9, "P" => 11, "EPN" => 10)
G.trace = [grp_order[g] + i for (g, i) in zip(G.group, G.indiv)]
free = [:N_7, :N_6, :M_6, :M_7, :M_1, :M_2, :g_Na, :g_K]
lb = [par_bounds[k][1] for k in free]; ub = [par_bounds[k][2] for k in free]
isg = [k in (:g_Na, :g_K) for k in free]
norm01(x, j) = isg[j] ? (log(x) - log(lb[j])) / (log(ub[j]) - log(lb[j])) : (x - lb[j]) / (ub[j] - lb[j])

# near-optimal ensembles per trace
ens = Dict{Int,DataFrame}()
for t in 1:30
    d = G[G.trace .== t, :]; best = minimum(d.score)
    ens[t] = d[d.score .<= KEEP * best, :]
end
@printf("near-optimal ensemble size per trace (of 25): median %d, min %d, max %d\n",
        median(nrow.(values(ens))), minimum(nrow.(values(ens))), maximum(nrow.(values(ens))))

# ---- 1. stiff / sloppy directions ----
C = let acc = zeros(8, 8), dof = 0
    for t in 1:30
        d = ens[t]; nrow(d) < 4 && continue
        U = [norm01(d[i, free[j]], j) for i in 1:nrow(d), j in 1:8]
        acc .+= cov(U) .* (nrow(d) - 1); dof += nrow(d) - 1
    end
    acc ./ dof
end
E = eigen(Symmetric(C)); ord = sortperm(E.values)
println("\n=== 1. pooled within-trace covariance of near-optimal fits (search-box-normalised): eigen-directions ===")
println("   (sd along a direction, as a fraction of the full search range; small = tightly determined)")
for k in ord
    v = E.vectors[:, k]; top = sortperm(abs.(v), rev=true)[1:3]
    @printf("   sd %.3f  loadings: %s\n", sqrt(max(E.values[k], 0)), join([@sprintf("%+.2f·%s", v[j], free[j]) for j in top], "  "))
end

# ---- 2. derived quantities from each fit ----
const E_Na = AM.nernst(1, 145, 9.6); const E_K = AM.nernst(1, 5.4, 143)
function load_ap(t)
    grp = t <= 9 ? "WT" : t <= 20 ? "P" : "EPN"; idx = t <= 9 ? t : t <= 20 ? t - 9 : t - 20
    path = joinpath(data_folder, "Atratus_$(grp).csv"); nc = length(split(readlines(path)[4], ','))
    df = CSV.read(path, DataFrame; header=4, types=[Float64 for _ in 1:nc], missingstring="")
    ap = AM.ActionPotential(par_0, collect(skipmissing(df[:, 2idx])), collect(skipmissing(df[:, 2idx-1])), name="t$t")
    redirect_stdout(devnull) do; AM.find_foot!(ap); end
    ap
end
function bisect(f, lo, hi); for _ in 1:60; mid = (lo + hi) / 2; f(mid) > 0 ? (hi = mid) : (lo = mid); end; (lo + hi) / 2; end
function derived(ap, row)
    p = merge(ap.params, (; (k => Float64(row[k]) for k in keys(par_0))...))
    ap.params = p
    d = try AM.get_full_trace_details(ap) catch; return nothing end
    i0 = round(Int, ap.tot_wait / ap.dt) + 1; i1 = min(i0 + round(Int, 6.0 / ap.dt), length(d.t))
    rng = i0:i1
    INa = -d.INas[rng]; IK = d.IKs[rng]
    ma(V) = AM.alpha_m(V, p) - AM.beta_m(V, p); Vh = bisect(ma, -150.0, 80.0)
    minf(V) = AM.infty_m(V, p); slope = (minf(Vh + 0.5) - minf(Vh - 0.5))
    nb(V) = AM.alpha_n(V, p) - AM.beta_n(V, p); Vn = try bisect(nb, -150.0, 80.0) catch; NaN end
    (INa_peak = maximum(INa), IK_peak = maximum(IK), Q_Na = sum(max.(INa, 0)) * ap.dt, Q_K = sum(max.(IK, 0)) * ap.dt,
     INa_over_IK = maximum(INa) / max(maximum(IK), 1e-9), mV_half = Vh, m_slope = slope, nV_half = Vn,
     V_at_INa_peak = d.V[rng][argmax(INa)])
end
aps = [load_ap(t) for t in 1:30]
rows = DataFrame()
for t in 1:30, i in 1:nrow(ens[t])
    r = derived(aps[t], ens[t][i, :]); r === nothing && continue
    push!(rows, merge((trace=t, g_Na=ens[t][i, :g_Na], g_K=ens[t][i, :g_K]), r); cols=:union)
end
qs = [:g_Na, :g_K, :INa_peak, :IK_peak, :Q_Na, :Q_K, :INa_over_IK, :mV_half, :m_slope, :V_at_INa_peak]
println("\n=== 2. within-trace spread across near-optimal fits (median over traces of SD of log, or of raw SD for voltages) ===")
spread = Dict{Symbol,Float64}()
for q in qs
    vals = Float64[]
    for t in 1:30
        x = Float64.(rows[rows.trace .== t, q]); x = x[isfinite.(x)]; length(x) < 4 && continue
        push!(vals, q in (:mV_half, :V_at_INa_peak) ? std(x) : std(log.(max.(abs.(x), 1e-12))))
    end
    spread[q] = median(vals)
    @printf("   %-14s %s %.3f\n", q, q in (:mV_half, :V_at_INa_peak) ? "SD (mV)  " : "SD of log ", spread[q])
end

# ---- 3. genotype tests on per-trace means ----
println("\n=== 3. genotype tests on per-trace medians of each quantity (permutation, $NPERM shuffles) ===")
gl = String.(H.group); gnum = [Dict("WT"=>0.0, "P"=>1.0, "EPN"=>2.0)[x] for x in gl]; fine = H.dt_orig .< 0.01
ranks(x) = (p = sortperm(x); r = zeros(length(x)); i = 1; while i <= length(x); j = i; while j < length(x) && x[p[j+1]] == x[p[i]]; j += 1; end; r[p[i:j]] .= mean(i:j); i = j + 1; end; r)
spr(a, b) = cor(ranks(a), ranks(b))
function trend_p(x, gn)
    obs = spr(gn, x); s = copy(gn); c = 0
    for _ in 1:NPERM; shuffle!(s); c += abs(spr(s, x)) >= abs(obs) - 1e-12; end
    obs, c / NPERM
end
res = DataFrame(quantity=Symbol[], spread=Float64[], WT=Float64[], P=Float64[], EPN=Float64[], rho=Float64[], p=Float64[], p_fine_only=Float64[])
for q in qs
    x = [median(filter(isfinite, Float64.(rows[rows.trace .== t, q]))) for t in 1:30]
    q in (:g_Na, :g_K, :INa_peak, :IK_peak, :Q_Na, :Q_K, :INa_over_IK, :m_slope) && (x = log.(abs.(x)))
    rho, p = trend_p(x, gnum)
    m = fine; pf = (count(m) >= 6) ? trend_p(x[m], gnum[m])[2] : NaN
    push!(res, (q, spread[q], mean(x[gl .== "WT"]), mean(x[gl .== "P"]), mean(x[gl .== "EPN"]), rho, p, pf))
end
m = nrow(res); srt = sortperm(res.p); hol = similar(res.p)
for (rank, i) in enumerate(srt); hol[i] = min(1.0, (m - rank + 1) * res.p[i]); end
for k in 2:m; hol[srt[k]] = max(hol[srt[k]], hol[srt[k-1]]); end
res.p_holm = hol
show(stdout, MIME("text/plain"), res); println()
CSV.write(joinpath(@__DIR__, "identifiable_combinations.csv"), res)

# ---- 4. what size of Na-current difference do the data allow? (bootstrap over traces within genotype) ----
println("\n=== 4. group ratios of the well-determined quantities, bootstrap 95% CI (10 000 resamples within genotype) ===")
println("   literature (Del Carlo et al.): EPN unitary conductance ≈ 30% below WT  (ratio ≈ 0.70)")
rngb = Xoshiro(11)
function ratio_ci(x, a, b)   # x on log scale; ratio of group-b geometric mean to group-a
    xa = x[gl .== a]; xb = x[gl .== b]
    est = exp(mean(xb) - mean(xa))
    bs = [exp(mean(rand(rngb, xb, length(xb))) - mean(rand(rngb, xa, length(xa)))) for _ in 1:10_000]
    (est, quantile(bs, 0.025), quantile(bs, 0.975))
end
for q in (:INa_peak, :Q_Na, :IK_peak, :INa_over_IK)
    x = log.([median(filter(isfinite, Float64.(rows[rows.trace .== t, q]))) for t in 1:30])
    sdw = sqrt(mean([var(x[gl .== k]) for k in ("WT", "P", "EPN")]))
    e1 = ratio_ci(x, "WT", "EPN"); e2 = ratio_ci(x, "WT", "P")
    @printf("   %-12s between-trace SD(log) %.2f | EPN/WT %.2f [%.2f, %.2f] | P/WT %.2f [%.2f, %.2f]\n", q, sdw, e1..., e2...)
end
