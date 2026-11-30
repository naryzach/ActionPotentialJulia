# analysis/harmonized_features.jl
#
# Sampling-rate-harmonised model-free features, and a test of how much the
# original (raw single-sample-derivative) features were confounded by
# acquisition differences.
#
# DISCOVERED CONFOUND (see report.jmd, "Acquisition confound"): the recordings are
# NOT all sampled at the same rate —
#     dt = 0.005 ms (200 kHz):  WT 9/9,   P 6/11,   EPN 3/10
#     dt = 0.020 ms ( 50 kHz):  WT 0/9,   P 5/11,   EPN 7/10
# and the voltage is quantised at 0.305 mV (so one ADC count = 61 mV/ms of
# single-sample dV/dt at 0.005 ms, 15 mV/ms at 0.02 ms). The pipeline's
# feat_max_dvdt is max(diff(V)/dt): a maximum over raw single-sample slopes, whose
# noise/quantisation-driven upward bias grows with sampling rate (more samples
# on the steep part, and each difference is noisier). Sampling rate is therefore
# confounded with genotype (all WT fine, EPN mostly coarse) and can mimic a
# genotype effect on every derivative-based feature.
#
# Fix: put every trace on ONE grid (0.02 ms, by non-overlapping 4-sample block
# averaging of the fine traces = an anti-alias boxcar filter), then compute the
# derivative with the same fixed-bandwidth filter (5-point linear-regression
# slope, 0.08 ms) for every trace, searching only the RISING phase. Timing is
# still relative to the per-trace fitted foot onset (find_foot!), as before.
#
# Run from the project root:  julia --project=. analysis/harmonized_features.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl"))
include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Random, Printf

const DT_COMMON = 0.02

# non-overlapping block mean (anti-alias), factor = round(DT_COMMON/dt)
function harmonise(t::Vector{Float64}, v::Vector{Float64})
    dt = round(t[2] - t[1], digits=3)
    k  = round(Int, DT_COMMON / dt)
    k == 1 && return t, v, dt
    n  = (length(v) ÷ k) * k
    vh = [mean(@view v[(i-1)*k+1:i*k]) for i in 1:(n÷k)]
    th = [mean(@view t[(i-1)*k+1:i*k]) for i in 1:(n÷k)]
    return th, vh, dt
end

# 5-point linear-regression slope (mV/ms) — fixed 0.08 ms bandwidth
function slope5(v::AbstractVector, dt)
    n = length(v); s = fill(NaN, n)
    for i in 3:n-2
        s[i] = (-2v[i-2] - v[i-1] + v[i+1] + 2v[i+2]) / (10dt)
    end
    return s
end

# The estimator the pipeline used BEFORE the fix, kept here only to document the
# artefact: single-sample differences, argmax over the WHOLE segment after the foot.
function legacy_features(ap)
    V = ap.AP_val; dt = ap.dt
    i0   = round(Int, ap.tot_wait / dt) + 1
    iend = min(round(Int, (ap.stabil_time + length(ap.trace_data) * dt) / dt) + 1, length(V))
    Vs = V[i0:iend]; ipk = argmax(Vs)
    dV = diff(Vs) ./ dt; imx = argmax(dV)
    full = AM.extract_ap_features(ap; use_experimental=true)        # t_peak / APD50 definitions unchanged
    return (max_dvdt=dV[imx], t_threshold_ms=(imx - 1) * dt, V_threshold=Vs[imx],
            t_peak_ms=full.t_peak_ms, APD50=full.APD50)
end

function harmonised_features(ap)
    V   = ap.AP_val; dt = ap.dt
    i0  = round(Int, ap.tot_wait / dt) + 1
    iend = min(round(Int, (ap.stabil_time + length(ap.trace_data) * dt) / dt) + 1, length(V))
    Vs  = V[i0:iend]; rmp = ap.params.RMP
    ipk = argmax(Vs); Vpk = Vs[ipk]; amp = Vpk - rmp
    amp <= 0 && return nothing
    sl  = slope5(Vs, dt)
    rise = 3:max(3, ipk)                              # rising phase only
    imx = rise[argmax(sl[rise])]
    maxd = sl[imx]
    fall = ipk:(length(Vs)-2)
    imn  = fall[argmin(sl[fall])]
    # threshold: first rising crossing of 10% of max slope
    ithr = findfirst(i -> sl[i] >= 0.1 * maxd, rise); ithr = isnothing(ithr) ? imx : rise[ithr]
    half = rmp + amp / 2
    ir   = findfirst(>=(half), Vs); ifl = findfirst(<=(half), @view Vs[ipk:end])
    apd50 = (isnothing(ir) || isnothing(ifl)) ? NaN : (ipk + ifl - 1 - ir) * dt
    ahp  = ipk < length(Vs) ? minimum(Vs[ipk:end]) - rmp : NaN
    return (RMP=rmp, V_peak=Vpk, amplitude=amp, t_peak=(ipk-1)*dt,
            max_dvdt=maxd, t_maxdvdt=(imx-1)*dt, V_at_maxdvdt=Vs[imx],
            V_thr10=Vs[ithr], t_thr10=(ithr-1)*dt,
            min_dvdt=sl[imn], APD50=apd50, AHP=ahp,
            max_dvdt_norm=maxd/amp, repol_ratio=-sl[imn]/maxd)
end

# ---------------------------------------------------------------------------
files = [("WT","Atratus_WT.csv"),("P","Atratus_P.csv"),("EPN","Atratus_EPN.csv")]
rows = DataFrame()
for (g, f) in files
    path = joinpath(data_folder, f)
    ncols = length(split(readlines(path)[4], ','))
    df = CSV.read(path, DataFrame; header=4, types=[Float64 for _ in 1:ncols], missingstring="")
    for i in 1:(ncol(df) ÷ 2)
        t = collect(skipmissing(df[:, 2i-1])); v = collect(skipmissing(df[:, 2i]))
        name = strip(names(df)[2i])
        # legacy (raw-grid) features, exactly as the pipeline computed them
        ap_raw = AM.ActionPotential(par_0, v, t, name=name); redirect_stdout(devnull) do; AM.find_foot!(ap_raw); end
        fl = legacy_features(ap_raw)
        # harmonised
        th, vh, dt0 = harmonise(t, v)
        ap = AM.ActionPotential(par_0, vh, th, name=name); redirect_stdout(devnull) do; AM.find_foot!(ap); end
        fh = harmonised_features(ap)
        isnothing(fh) && (@warn "no AP in $name"; continue)
        push!(rows, merge((group=g, name=name, dt_orig=dt0),
                          fh, (raw_max_dvdt=fl.max_dvdt, raw_t_threshold=fl.t_threshold_ms, raw_V_threshold=fl.V_threshold,
                               raw_t_peak=fl.t_peak_ms, raw_APD50=fl.APD50)); cols=:union)
    end
end
CSV.write(joinpath(@__DIR__, "harmonized_features.csv"), rows)
show(stdout, MIME("text/plain"), select(rows, :group, :name, :dt_orig, :RMP, :raw_max_dvdt, :max_dvdt, :raw_t_threshold, :t_maxdvdt)); println()

# ---------------------------------------------------------------------------
# Tests
Random.seed!(20260930)
const NPERM = 100_000
function anovaF(x, g)
    gs = unique(g); gm = mean(x)
    ssb = sum(count(==(k), g) * (mean(x[g .== k]) - gm)^2 for k in gs)
    ssw = sum(sum((x[g .== k] .- mean(x[g .== k])).^2) for k in gs)
    return (ssb / (length(gs)-1)) / max(ssw / (length(x)-length(gs)), eps())
end
function perm_p(stat, x, g; n=NPERM)
    obs = stat(x, g); s = copy(g); c = 0
    for _ in 1:n; shuffle!(s); c += stat(x, s) >= obs - 1e-12; end
    return obs, c / n
end
function pair_test(x, g, g1, g2; n=NPERM)
    m = (g .== g1) .| (g .== g2); xx, gg = x[m], g[m]
    obs = mean(xx[gg .== g2]) - mean(xx[gg .== g1]); s = copy(gg); c = 0
    for _ in 1:n; shuffle!(s); c += abs(mean(xx[s .== g2]) - mean(xx[s .== g1])) >= abs(obs) - 1e-12; end
    return obs, c / n
end

println("\n=== 1. Is sampling rate itself associated with the feature, WITHIN a genotype? ===")
for feat in (:raw_max_dvdt, :max_dvdt)
    for gname in ("P", "EPN")
        sub = rows[rows.group .== gname, :]
        x = Float64.(sub[!, feat]); fine = sub.dt_orig .< 0.01
        gl = [f ? "fine" : "coarse" for f in fine]
        d, p = pair_test(x, gl, "fine", "coarse")
        @printf("%-13s %-3s fine(n=%d) mean %7.1f  vs coarse(n=%d) mean %7.1f   diff(coarse-fine) %+8.1f  perm p=%.3f\n",
                feat, gname, sum(fine), mean(x[fine]), sum(.!fine), mean(x[.!fine]), d, p)
    end
end

println("\n=== 2. Genotype tests: legacy (raw_*) vs harmonised features (exact permutation, 100k) ===")
feats = [:raw_max_dvdt, :max_dvdt, :max_dvdt_norm, :min_dvdt, :repol_ratio, :V_at_maxdvdt, :V_thr10,
         :t_maxdvdt, :t_peak, :APD50, :raw_APD50, :amplitude, :V_peak, :RMP, :AHP]
res = DataFrame(feature=Symbol[], mean_WT=Float64[], mean_P=Float64[], mean_EPN=Float64[],
                p_omnibus=Float64[], d_P=Float64[], p_P=Float64[], d_EPN=Float64[], p_EPN=Float64[])
for f in feats
    ok = isfinite.(rows[!, f]); x = Float64.(rows[ok, f]); g = String.(rows.group[ok])
    _, po = perm_p(anovaF, x, g); dP, pP = pair_test(x, g, "WT", "P"); dE, pE = pair_test(x, g, "WT", "EPN")
    push!(res, (f, mean(x[g .== "WT"]), mean(x[g .== "P"]), mean(x[g .== "EPN"]), po, dP, pP, dE, pE))
    @printf("%-14s WT %9.2f  P %9.2f  EPN %9.2f | omnibus p=%.4f | P-WT %+9.2f p=%.4f | EPN-WT %+9.2f p=%.4f\n",
            f, res.mean_WT[end], res.mean_P[end], res.mean_EPN[end], po, dP, pP, dE, pE)
end
CSV.write(joinpath(@__DIR__, "harmonized_feature_tests.csv"), res)
