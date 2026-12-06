# analysis/lead_stimulus_confound.jl
#
# Is the one lead (voltage at the steepest point of the upstroke, V_at_maxdvdt: WT < P < EPN) a
# readout of the CHANNELS, or of the stimulus/foot that drives these recordings?
#
# The AP is evoked by an (unrecorded) injected stimulus, which the pipeline models as a
# constant-charge foot whose onset t_0, duration d and shape `dim` are fitted per trace. Where
# the steepest rise falls depends on how fast the stimulus ramps the membrane toward threshold,
# so any genotype difference in the stimulus shape (or in pre-foot baseline length) could
# masquerade as a channel effect. Tests:
#   1. Do the fitted foot parameters differ by genotype?
#   2. Does V_at_maxdvdt correlate with them (and with RMP)?
#   3. Does the genotype trend in V_at_maxdvdt survive adjusting for them (Freedman-Lane)?
#
# Run from the project root:  julia --project=. analysis/lead_stimulus_confound.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Random, Printf, LinearAlgebra
Random.seed!(20261206); const NPERM = 50_000

H = CSV.read(joinpath(@__DIR__, "harmonized_features.csv"), DataFrame)
g = String.(H.group); gnum = [Dict("WT"=>0.0, "P"=>1.0, "EPN"=>2.0)[x] for x in g]

function harm(t, v)
    dt = round(t[2] - t[1], digits=3); k = round(Int, 0.02 / dt); k == 1 && return t, v
    n = (length(v) ÷ k) * k
    [mean(@view t[(i-1)*k+1:i*k]) for i in 1:(n÷k)], [mean(@view v[(i-1)*k+1:i*k]) for i in 1:(n÷k)]
end
rows = DataFrame(t0=Float64[], stim_d=Float64[], stim_dim=Float64[], stim_h=Float64[], pre_ms=Float64[], trace_ms=Float64[])
for (grp, file) in (("WT","Atratus_WT.csv"),("P","Atratus_P.csv"),("EPN","Atratus_EPN.csv"))
    path = joinpath(data_folder, file); nc = length(split(readlines(path)[4], ','))
    df = CSV.read(path, DataFrame; header=4, types=[Float64 for _ in 1:nc], missingstring="")
    for i in 1:(ncol(df) ÷ 2)
        t = collect(skipmissing(df[:, 2i-1])); v = collect(skipmissing(df[:, 2i])); th, vh = harm(t, v)
        ap = AM.ActionPotential(par_0, vh, th, name="s"); redirect_stdout(devnull) do; AM.find_foot!(ap); end
        push!(rows, (ap.tot_wait - ap.stabil_time, ap.stim_d, ap.stim_dim, ap.stim_h, ap.tot_wait - ap.stabil_time, t[end] - t[1]))
    end
end
rows.RMP = H.RMP; rows.V = H.V_at_maxdvdt; rows.fine = Float64.(H.dt_orig .< 0.01)

ranks(x) = (p = sortperm(x); r = zeros(length(x)); i = 1; while i <= length(x); j = i; while j < length(x) && x[p[j+1]] == x[p[i]]; j += 1; end; r[p[i:j]] .= mean(i:j); i = j + 1; end; r)
sp(a, b) = cor(ranks(a), ranks(b))
function trend_p(x, gn; n=NPERM)
    obs = sp(gn, x); s = copy(gn); c = 0
    for _ in 1:n; shuffle!(s); c += abs(sp(s, x)) >= abs(obs) - 1e-12; end
    obs, c / n
end
function anova_p(x, gg; n=NPERM)
    F(xv, gv) = (gm = mean(xv); ks = unique(gv); ssb = sum(count(==(k), gv) * (mean(xv[gv .== k]) - gm)^2 for k in ks);
                 ssw = sum(sum((xv[gv .== k] .- mean(xv[gv .== k])).^2) for k in ks); (ssb / (length(ks)-1)) / max(ssw / (length(xv)-length(ks)), eps()))
    obs = F(x, gg); s = copy(gg); c = 0
    for _ in 1:n; shuffle!(s); c += F(x, s) >= obs - 1e-12; end
    c / n
end

println("=== 1. Do the fitted stimulus/foot parameters differ by genotype? (omnibus permutation p) ===")
for c in (:t0, :stim_d, :stim_dim, :stim_h, :trace_ms, :RMP)
    x = Float64.(rows[!, c])
    @printf("  %-9s WT %7.3f  P %7.3f  EPN %7.3f   omnibus p=%.3f   trend rho=%+.2f\n", c,
            mean(x[g .== "WT"]), mean(x[g .== "P"]), mean(x[g .== "EPN"]), anova_p(x, g), sp(gnum, x))
end
println("\n=== 2. Does V_at_maxdvdt track the stimulus / baseline? (Spearman rho, n=30) ===")
for c in (:t0, :stim_d, :stim_dim, :stim_h, :trace_ms, :RMP, :fine)
    @printf("  V_at_maxdvdt vs %-9s rho=%+.2f\n", c, sp(Float64.(rows[!, c]), rows.V))
end
println("\n=== 3. Genotype trend in V_at_maxdvdt after adjusting for covariates (Freedman-Lane residual permutation) ===")
function adj_trend(covs)
    X = hcat(ones(30), [Float64.(rows[!, c]) for c in covs]...); res = rows.V .- X * (X \ rows.V)
    trend_p(res, gnum)
end
for covs in ([], [:RMP], [:stim_d, :stim_dim], [:stim_d, :stim_dim, :t0], [:stim_d, :stim_dim, :t0, :RMP], [:stim_d, :stim_dim, :t0, :RMP, :fine])
    rho, p = adj_trend(covs); @printf("  adjust for %-38s rho=%+.2f  p=%.4f\n", isempty(covs) ? "(nothing)" : join(covs, ", "), rho, p)
end
CSV.write(joinpath(@__DIR__, "lead_stimulus_params.csv"), hcat(select(H, :group, :name), rows))
