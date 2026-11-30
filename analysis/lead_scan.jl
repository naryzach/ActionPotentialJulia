# analysis/lead_scan.jl
#
# Follow-up to harmonized_features.jl: stress-tests the one harmonised feature that
# separated the genotypes (V_at_maxdvdt, the voltage at the steepest point of the
# upstroke) and asks the questions left open in the report:
#   A. dose-response TREND (WT < P < EPN is the pre-specified severity ordering of
#      the substitutions) — one rank-trend test per feature, Holm-adjusted across
#      the full family of harmonised features;
#   B. robustness of V_at_maxdvdt to (i) the acquisition batch (sampling rate), by
#      testing only within the fine-sampled traces, (ii) resting potential (RMP-
#      adjusted, Freedman-Lane permutation), (iii) outliers (rank-based);
#   C. multivariate classification: leave-one-out nearest-centroid accuracy on the
#      standardised harmonised feature vector, against a label-permutation null;
#   D. waveform-level: PERMANOVA on foot-aligned, harmonised voltage waveforms, and a
#      pointwise permutation scan (max-statistic family-wise correction) showing WHERE
#      in the AP the genotypes differ.
#
# Every p-value here is an exact/Monte-Carlo permutation p-value; the number of tests
# in each family is printed so multiplicity is visible. All of this is EXPLORATORY.
#
# Run from the project root:  julia --project=. analysis/lead_scan.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl"))
include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Random, Printf, LinearAlgebra

Random.seed!(20260930)
const NPERM = 50_000
rows = CSV.read(joinpath(@__DIR__, "harmonized_features.csv"), DataFrame)
g   = String.(rows.group)
ord = Dict("WT" => 0.0, "P" => 1.0, "EPN" => 2.0)
gnum = [ord[x] for x in g]

ranks(x) = (r = zeros(length(x)); r[sortperm(x)] = 1:length(x); r)   # no ties expected (continuous)
function ranks_ties(x)
    p = sortperm(x); r = zeros(length(x)); i = 1
    while i <= length(x)
        j = i; while j < length(x) && x[p[j+1]] == x[p[i]]; j += 1; end
        r[p[i:j]] .= mean(i:j); i = j + 1
    end
    r
end
spearman(a, b) = cor(ranks_ties(a), ranks_ties(b))

function perm_trend(x, gn; n=NPERM)
    obs = spearman(gn, x); s = copy(gn); c = 0
    for _ in 1:n; shuffle!(s); c += abs(spearman(s, x)) >= abs(obs) - 1e-12; end
    return obs, c / n
end

# ---- A. dose-response trend over the harmonised feature family ----
fam = [:max_dvdt, :max_dvdt_norm, :min_dvdt, :repol_ratio, :V_at_maxdvdt, :V_thr10, :t_maxdvdt,
       :t_thr10, :t_peak, :APD50, :amplitude, :V_peak, :RMP, :AHP]
println("=== A. Monotone dose-response trend (Spearman rho of feature vs WT<P<EPN), $(length(fam)) features ===")
tr = DataFrame(feature=Symbol[], rho=Float64[], p=Float64[])
for f in fam
    ok = isfinite.(rows[!, f]); x = Float64.(rows[ok, f])
    rho, p = perm_trend(x, gnum[ok]); push!(tr, (f, rho, p))
end
sort!(tr, :p)
m = nrow(tr); tr.p_holm = [min(1.0, (m - i + 1) * tr.p[i]) for i in 1:m]
for i in 2:m; tr.p_holm[i] = max(tr.p_holm[i], tr.p_holm[i-1]); end
show(stdout, MIME("text/plain"), tr); println()

# ---- B. robustness of V_at_maxdvdt ----
f = :V_at_maxdvdt
x = Float64.(rows[!, f]); fine = rows.dt_orig .< 0.01
println("\n=== B. V_at_maxdvdt robustness ===")
for (lab, m_) in (("all 30", trues(30)), ("fine-sampled only (WT 9, P 6, EPN 3)", fine), ("coarse-sampled only (P 5, EPN 7)", .!fine))
    gs = unique(g[m_])
    means = [mean(x[m_ .& (g .== k)]) for k in gs]
    if length(gs) == 3
        rho, p = perm_trend(x[m_], gnum[m_]); @printf("  %-42s means %s | trend rho=%.2f p=%.4f\n", lab, join([@sprintf("%s %.1f(n=%d)", k, mu, count(m_ .& (g .== k))) for (k, mu) in zip(gs, means)], ", "), rho, p)
    else
        xa = x[m_ .& (g .== "P")]; xb = x[m_ .& (g .== "EPN")]
        obs = mean(xb) - mean(xa); lab_g = vcat(fill("P", length(xa)), fill("EPN", length(xb))); xx = vcat(xa, xb); s = copy(lab_g); c = 0
        for _ in 1:NPERM; shuffle!(s); c += abs(mean(xx[s .== "EPN"]) - mean(xx[s .== "P"])) >= abs(obs) - 1e-12; end
        @printf("  %-42s P %.1f vs EPN %.1f  diff %+.1f  perm p=%.4f\n", lab, mean(xa), mean(xb), obs, c / NPERM)
    end
end
# EPN/P vs WT in the fine stratum, pairwise
for gg in ("P", "EPN")
    m_ = fine .& ((g .== "WT") .| (g .== gg)); xx = x[m_]; lab = g[m_]
    obs = mean(xx[lab .== gg]) - mean(xx[lab .== "WT"]); s = copy(lab); c = 0
    for _ in 1:NPERM; shuffle!(s); c += abs(mean(xx[s .== gg]) - mean(xx[s .== "WT"])) >= abs(obs) - 1e-12; end
    @printf("  fine-only %-3s vs WT: diff %+.2f mV, perm p=%.4f  (n=%d vs %d)\n", gg, obs, c / NPERM, count(lab .== gg), count(lab .== "WT"))
end
# RMP-adjusted (Freedman-Lane): regress out RMP, permute residuals, test genotype contrast via trend
X0 = hcat(ones(30), rows.RMP); beta = X0 \ x; res = x .- X0 * beta
rho_adj, p_adj = perm_trend(res, gnum)
@printf("  RMP-adjusted (residuals of V_at_maxdvdt ~ RMP) trend rho=%.2f p=%.4f\n", rho_adj, p_adj)
X1 = hcat(ones(30), rows.RMP, Float64.(fine)); res1 = x .- X1 * (X1 \ x)
rho_adj1, p_adj1 = perm_trend(res1, gnum)
@printf("  RMP + acquisition-batch adjusted        trend rho=%.2f p=%.4f\n", rho_adj1, p_adj1)
# leave-one-out influence
infl = [perm_trend(x[setdiff(1:30, i)], gnum[setdiff(1:30, i)]; n=5000)[2] for i in 1:30]
@printf("  leave-one-out trend p range: %.4f – %.4f (max at dropping %s)\n", minimum(infl), maximum(infl), rows.name[argmax(infl)])

# ---- C. multivariate classification ----
function loo_nc(F, labels)             # F: n x d standardised, nearest centroid, returns accuracy
    n = size(F, 1); correct = 0
    for i in 1:n
        tr_i = setdiff(1:n, i); cls = unique(labels[tr_i])
        cents = [vec(mean(F[tr_i[labels[tr_i] .== c], :], dims=1)) for c in cls]
        d = [norm(F[i, :] .- ce) for ce in cents]
        correct += cls[argmin(d)] == labels[i]
    end
    correct / n
end
function zs(F); (F .- mean(F, dims=1)) ./ std(F, dims=1); end
println("\n=== C. Leave-one-out nearest-centroid classification (chance ≈ 0.36 for majority class; permutation null below) ===")
sets = Dict(
  "V_at_maxdvdt alone"                   => [:V_at_maxdvdt],
  "upstroke set (max_dvdt,V_at_max,min_dvdt,t_maxdvdt)" => [:max_dvdt, :V_at_maxdvdt, :min_dvdt, :t_maxdvdt],
  "all 9 harmonised shape features"      => [:max_dvdt, :V_at_maxdvdt, :min_dvdt, :t_maxdvdt, :t_peak, :APD50, :amplitude, :V_peak, :AHP])
for (nm, cols) in sets
    ok = all(isfinite.(Matrix(rows[:, cols])), dims=2)[:]
    F = zs(Matrix{Float64}(rows[ok, cols])); lab = g[ok]
    acc = loo_nc(F, lab); null = [loo_nc(F, shuffle(lab)) for _ in 1:2000]
    @printf("  %-55s acc %.3f  (null mean %.3f, 95th pct %.3f)  perm p=%.4f\n", nm, acc, mean(null), quantile(null, 0.95), mean(null .>= acc - 1e-12))
end

# ---- D. waveform level ----
println("\n=== D. Foot-aligned, harmonised waveforms (V - RMP) over [-0.1, 6] ms re. fitted foot onset ===")
const DT = 0.02
function harm(t, v)
    dt = round(t[2] - t[1], digits=3); k = round(Int, DT / dt); k == 1 && return t, v
    n = (length(v) ÷ k) * k
    return [mean(@view t[(i-1)*k+1:i*k]) for i in 1:(n÷k)], [mean(@view v[(i-1)*k+1:i*k]) for i in 1:(n÷k)]
end
W = Vector{Vector{Float64}}(); tgrid = collect(-0.1:DT:6.0)
for (grp, file) in (("WT","Atratus_WT.csv"),("P","Atratus_P.csv"),("EPN","Atratus_EPN.csv"))
    path = joinpath(data_folder, file); nc = length(split(readlines(path)[4], ','))
    df = CSV.read(path, DataFrame; header=4, types=[Float64 for _ in 1:nc], missingstring="")
    for i in 1:(ncol(df) ÷ 2)
        t = collect(skipmissing(df[:, 2i-1])); v = collect(skipmissing(df[:, 2i]))
        th, vh = harm(t, v)
        ap = AM.ActionPotential(par_0, vh, th, name="w"); redirect_stdout(devnull) do; AM.find_foot!(ap); end
        i0 = round(Int, ap.tot_wait / ap.dt) + 1
        idx = i0 .+ round.(Int, tgrid ./ ap.dt)
        wv = [(1 <= j <= length(ap.AP_val) && j <= ap.stabil_time/ap.dt + length(vh) + 1) ? ap.AP_val[j] - ap.params.RMP : NaN for j in idx]
        push!(W, wv)
    end
end
Wm = reduce(hcat, W)'                         # 30 x T
good = [all(isfinite, Wm[:, j]) for j in 1:size(Wm, 2)]
Wm = Wm[:, good]; tg = tgrid[good]
@printf("  %d traces x %d time points (all traces observed from %.2f to %.2f ms)\n", size(Wm, 1), size(Wm, 2), first(tg), last(tg))
Dm = [norm(Wm[i, :] .- Wm[j, :]) for i in 1:30, j in 1:30]
function pseudoF(D, lab)
    n = length(lab); gs = unique(lab); SST = sum(D .^ 2) / (2n)
    SSW = sum(sum(D[lab .== k, lab .== k] .^ 2) / (2 * count(==(k), lab)) for k in gs)
    ((SST - SSW) / (length(gs) - 1)) / (SSW / (n - length(gs)))
end
obsF = pseudoF(Dm, g)
pF = let s = copy(g), cnt = 0
    for _ in 1:20000; shuffle!(s); cnt += pseudoF(Dm, s) >= obsF - 1e-12; end
    cnt / 20000
end
@printf("  PERMANOVA (Euclidean on waveform, V-RMP): pseudo-F=%.3f  p=%.4f\n", obsF, pF)
# pointwise one-way F with max-statistic correction
function colF(M, lab)
    gs = unique(lab); gm = vec(mean(M, dims=1)); n = size(M, 1)
    ssb = sum(count(==(k), lab) .* (vec(mean(M[lab .== k, :], dims=1)) .- gm) .^ 2 for k in gs)
    ssw = sum(vec(sum((M[lab .== k, :] .- mean(M[lab .== k, :], dims=1)) .^ 2, dims=1)) for k in gs)
    (ssb ./ (length(gs) - 1)) ./ max.(ssw ./ (n - length(gs)), eps())
end
Fobs = colF(Wm, g)
maxnull = let s = copy(g), out = Float64[]
    for _ in 1:5000; shuffle!(s); push!(out, maximum(colF(Wm, s))); end
    out
end
crit = quantile(maxnull, 0.95)
sig = findall(>(crit), Fobs)
@printf("  pointwise F max = %.2f at t=%.2f ms; FWER 5%% critical F = %.2f; significant time points: %d\n",
        maximum(Fobs), tg[argmax(Fobs)], crit, length(sig))
isempty(sig) || @printf("  significant window(s): %.2f – %.2f ms\n", tg[first(sig)], tg[last(sig)])
@printf("  family-wise p for the strongest time point: %.4f\n", mean(maxnull .>= maximum(Fobs)))
for gg in ("WT", "P", "EPN")
    mu = vec(mean(Wm[g .== gg, :], dims=1)); k = argmin(abs.(tg .- 1.0))
    @printf("  mean (V-RMP) at +1.0 ms: %-3s %6.1f mV   at peak window max: %6.1f mV\n", gg, mu[k], maximum(mu))
end
CSV.write(joinpath(@__DIR__, "lead_scan_trend.csv"), tr)
