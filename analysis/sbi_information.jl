# analysis/sbi_information.jl
#
# How much can model-free AP features say about g_Na — as a function of how well the OTHER
# parameters are known? Simulation-based, on the GPU.
#
# For each of the 30 real traces' stimulus/rest conditions (foot onset, duration, shape,
# resting potential, on the common 0.02 ms grid) we simulate millions of Hodgkin-Huxley APs:
#   * the six kinetic parameters (N_7,N_6,M_6,M_7,M_1,M_2) are drawn around that trace's
#     fitted values with log-normal spread kappa (kappa small = kinetics known well);
#   * g_Na ~ log-uniform(10, 600) mS/cm^2, always unknown;
#   * g_K either unknown (log-uniform 1-200) or known to 10%.
# Measurement noise (0.3 mV) and ADC quantisation (0.305 mV) are added, the same features as the
# real analysis are extracted, implausible APs are rejected, and a degree-2 ridge regression
# (80/20 held-out split) asks how well the features predict log g_Na — versus log PEAK Na current,
# which analysis/identifiable_combinations.jl found to be tightly determined by real fits.
# Also: how far does a 30% g_Na reduction move V_at_maxdvdt (the lead's observed +10 mV)?
#
# Run from the project root:  julia -t 8 --project=. analysis/sbi_information.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Random, Printf, LinearAlgebra, CUDA

const M_PER   = 20_000                  # candidates per trace per scenario
const NOISE   = 0.3                     # mV
const QSTEP   = 0.30518                 # mV (one ADC count)
const WIN_MS  = 8.0
free = (:N_7, :N_6, :M_6, :M_7, :M_1, :M_2, :g_Na, :g_K)
kin  = (:N_7, :N_6, :M_6, :M_7, :M_1, :M_2)

# ---------------------------------------------------------------- traces & baselines
H = CSV.read(joinpath(@__DIR__, "harmonized_features.csv"), DataFrame)
Pfit = vcat([CSV.read(joinpath(_ROOT, "Parameter_Files", "Trace", "latest", "Atratus_$(g)_trace_parameters.csv"), DataFrame) for g in ("WT", "P", "EPN")]...)
Pfit.name = strip.(String.(Pfit.name))
function harm(t, v)
    dt = round(t[2] - t[1], digits=3); k = round(Int, 0.02 / dt); k == 1 && return t, v
    n = (length(v) ÷ k) * k
    [mean(@view t[(i-1)*k+1:i*k]) for i in 1:(n÷k)], [mean(@view v[(i-1)*k+1:i*k]) for i in 1:(n÷k)]
end
aps = AM.ActionPotential[]; kbase = Vector{Vector{Float64}}(); gKbase = Float64[]
for (grp, file) in (("WT","Atratus_WT.csv"),("P","Atratus_P.csv"),("EPN","Atratus_EPN.csv"))
    path = joinpath(data_folder, file); nc = length(split(readlines(path)[4], ','))
    df = CSV.read(path, DataFrame; header=4, types=[Float64 for _ in 1:nc], missingstring="")
    for i in 1:(ncol(df) ÷ 2)
        t = collect(skipmissing(df[:, 2i-1])); v = collect(skipmissing(df[:, 2i])); th, vh = harm(t, v)
        name = strip(names(df)[2i]); ap = AM.ActionPotential(par_0, vh, th, name=name)
        redirect_stdout(devnull) do; AM.find_foot!(ap); end
        push!(aps, ap); r = Pfit[findfirst(==(name), Pfit.name), :]
        push!(kbase, [Float64(r[k]) for k in kin]); push!(gKbase, Float64(r.g_K))
    end
end
@assert length(aps) == 30 && all(ap -> ap.dt == 0.02, aps)

# ---------------------------------------------------------------- features (mirror of harmonized_features.jl)
function slope5(v, dt, i); (-2v[i-2] - v[i-1] + v[i+1] + 2v[i+2]) / (10dt); end
# returns (ok, features...) for one simulated trace column; buf = scratch (length nseg)
function sim_features!(buf, Vcol, rng, i0, dt, noisy::Bool, noise::Float64=NOISE)
    nseg = length(buf)
    @inbounds for k in 1:nseg
        v = Float64(Vcol[i0 - 1 + k]); noisy && (v += noise * randn(rng); v = round(v / QSTEP) * QSTEP); buf[k] = v
    end
    rmp = 0.0
    @inbounds for k in 1:15
        v = Float64(Vcol[i0 - 16 + k]); noisy && (v += noise * randn(rng); v = round(v / QSTEP) * QSTEP); rmp += v
    end
    rmp /= 15
    ipk = 1; vpk = buf[1]; @inbounds for k in 2:nseg; buf[k] > vpk && (vpk = buf[k]; ipk = k); end
    amp = vpk - rmp
    (isfinite(amp) && 55 < amp < 130 && -5 < vpk < 70 && ipk > 5 && ipk < nseg - 6) || return (false, ntuple(_ -> NaN, 9))
    imx = 3; smx = -Inf
    @inbounds for k in 3:ipk; s = slope5(buf, dt, k); s > smx && (smx = s; imx = k); end
    smn = Inf; @inbounds for k in ipk:(nseg-2); s = slope5(buf, dt, k); s < smn && (smn = s); end
    half = rmp + amp / 2; ir = 1; while ir < nseg && buf[ir] < half; ir += 1; end
    ifl = ipk; while ifl < nseg && buf[ifl] > half; ifl += 1; end
    apd = (ifl - ir) * dt
    ahp = minimum(@view buf[ipk:nseg]) - rmp
    ok = (60 < smx < 900) && (0.3 < apd < 4.0) && (buf[nseg] < rmp + 30)
    return (ok, (vpk, amp, smx, buf[imx], (imx - 1) * dt, smn, (ipk - 1) * dt, apd, rmp))
end

# validate against the real harmonised features (no noise, real traces)
let
    maxd = 0.0; maxv = 0.0
    for t in 1:30
        ap = aps[t]; i0 = round(Int, ap.tot_wait / ap.dt) + 1; nseg = round(Int, WIN_MS / ap.dt)
        buf = zeros(nseg); _, f = sim_features!(buf, ap.AP_val, Xoshiro(1), i0, ap.dt, false)
        isfinite(f[3]) || continue
        maxd = max(maxd, abs(f[3] - H.max_dvdt[t]) / H.max_dvdt[t]); maxv = max(maxv, abs(f[4] - H.V_at_maxdvdt[t]))
    end
    @printf("feature-code check vs analysis/harmonized_features.csv: max relative |Δ max_dvdt| = %.2e, max |Δ V_at_maxdvdt| = %.3f mV\n", maxd, maxv)
end

# ---------------------------------------------------------------- simulate one scenario
function polyfeat(F)
    n, d = size(F); cols = [ones(n)]
    for j in 1:d; push!(cols, F[:, j]); end
    for j in 1:d, k in j:d; push!(cols, F[:, j] .* F[:, k]); end
    reduce(hcat, cols)
end
function fit_eval(F, y; seed=3)
    n = length(y); rng = Xoshiro(seed); perm = randperm(rng, n); ntr = round(Int, 0.8n)
    tr = perm[1:ntr]; te = perm[ntr+1:end]
    mu = vec(mean(F[tr, :], dims=1)); sd = vec(std(F[tr, :], dims=1)); Z = (F .- mu') ./ sd'
    X = polyfeat(Z); A = X[tr, :]' * X[tr, :] + 1e-3 * I; β = A \ (X[tr, :]' * y[tr])
    res = y[te] .- X[te, :] * β; r2 = 1 - sum(abs2, res) / sum(abs2, y[te] .- mean(y[te]))
    (r2, std(res), β, mu, sd)
end

const HNAMES = (:H_1, :H_3, :H_4, :H_5, :H_6)
function scenario(κ, gKmode; seed=1, sigh=0.0, noise=NOISE, m_per=M_PER)
    rng = Xoshiro(seed + (isinf(κ) ? 99_999 : round(Int, 1000κ)) + (gKmode == :free ? 7 : 0) + round(Int, 1000sigh) + round(Int, 100noise))
    feats = Vector{Vector{Float64}}(); pars = Vector{Vector{Float64}}(); extra = Vector{Vector{Float64}}()
    nsim = 0
    freeX = sigh > 0 ? (free..., HNAMES...) : free
    for t in 1:30
        M_PER = m_per
        ap = aps[t]; ctx = AM.gpu_context(ap; nsub=4, capacity=M_PER)
        Pbuf = AM.gpu_basematrix(ap.params, M_PER, Float32)
        X = Matrix{Float64}(undef, length(freeX), M_PER)
        for c in 1:M_PER
            if sigh > 0
                for (j, k) in enumerate(HNAMES)
                    lo, hi = par_bounds[k]
                    X[8 + j, c] = clamp(par_0[k] * exp(sigh * randn(rng)), lo, hi)
                end
            end
            for (j, k) in enumerate(kin)
                lo, hi = par_bounds[k]
                X[j, c] = isinf(κ) ? lo + (hi - lo) * rand(rng) : clamp(kbase[t][j] * exp(κ * randn(rng)), lo, hi)   # κ=Inf: whole physiological box
            end
            X[7, c] = exp(log(10) + (log(600) - log(10)) * rand(rng))
            X[8, c] = gKmode == :free ? exp(log(1) + (log(200) - log(1)) * rand(rng)) : clamp(gKbase[t] * exp(0.1 * randn(rng)), 1.0, 200.0)
        end
        AM.gpu_setfree!(Pbuf, freeX, X)
        _, V = AM.gpu_eval!(ctx, Pbuf; store=true); pk = AM.gpu_peaks(ctx, M_PER)
        i0 = round(Int, ap.tot_wait / ap.dt) + 1; nseg = round(Int, WIN_MS / ap.dt)
        okf = Vector{Bool}(undef, M_PER); F = Matrix{Float64}(undef, 9, M_PER)
        Threads.@threads for c in 1:M_PER
            r = Xoshiro(hash((seed, κ, t, c))); buf = Vector{Float64}(undef, nseg)
            ok, f = sim_features!(buf, view(V, :, c), r, i0, ap.dt, true, noise)
            # pre-foot quiescence (no spontaneous firing) on the noiseless trace
            q = maximum(@view V[1:i0-20, c]) - ap.params.RMP < 5
            okf[c] = ok && q && isfinite(pk[1, c]) && pk[1, c] > 0; F[:, c] = collect(f)
        end
        nsim += M_PER
        for c in 1:M_PER
            okf[c] || continue
            push!(feats, F[:, c]); push!(pars, copy(X[:, c])); push!(extra, [Float64(pk[1, c]), Float64(pk[2, c])])
        end
    end
    n = length(feats); Fm = reduce(hcat, feats)'; Pm = reduce(hcat, pars)'; Em = reduce(hcat, extra)'
    out = (κ=κ, gK=gKmode, nsim=nsim, nacc=n)
    n < 2000 && return merge(out, (r2_gNa=NaN, sd_gNa=NaN, r2_INa=NaN, sd_INa=NaN, r2_gK=NaN, sd_gK=NaN, dV_30=NaN, dV_30_sd=NaN,
                                   eff_gK30=NaN, eff_M2_p5=NaN, eff_M7_p5=NaN, eff_M6_p5=NaN, eff_M1_x14=NaN, eff_N7_p5=NaN))
    # subsample for regression
    idx = n > 150_000 ? randperm(rng, n)[1:150_000] : collect(1:n); F2 = Fm[idx, :]
    r2g, sdg = fit_eval(F2, log.(Pm[idx, 7])); r2n, sdn = fit_eval(F2, log.(Em[idx, 1])); r2k, sdk = fit_eval(F2, log.(Pm[idx, 8]))
    # partial effect of log g_Na on V_at_maxdvdt (feature 4): linear regression on all parameters
    Xr = hcat(ones(length(idx)), [j in (7, 8) ? log.(Pm[idx, j]) : Pm[idx, j] ./ std(Pm[idx, j]) for j in 1:8]..., F2[:, 9])
    β = (Xr' * Xr + 1e-6 * I) \ (Xr' * F2[:, 4]); res = F2[:, 4] .- Xr * β
    sdk_ = [std(Pm[idx, j]) for j in 1:8]
    # partial effects on V_at_maxdvdt (mV), all other parameters held fixed: columns of Xr are 1=intercept, 1+j = parameter j
    eff(j, delta) = β[1 + j] / (j in (7, 8) ? 1.0 : sdk_[j]) * delta
    merge(out, (r2_gNa=r2g, sd_gNa=sdg, r2_INa=r2n, sd_INa=sdn, r2_gK=r2k, sd_gK=sdk, dV_30=β[8] * log(0.7), dV_30_sd=std(res),
                eff_gK30=eff(8, log(0.7)), eff_M2_p5=eff(6, 5.0), eff_M7_p5=eff(4, 5.0), eff_M6_p5=eff(3, 5.0),
                eff_M1_x14=eff(5, 0.4 * mean(Pm[idx, 5])), eff_N7_p5=eff(1, 5.0)))
end

mode = length(ARGS) >= 1 ? ARGS[1] : "base"
# (κ, g_K mode, h-gate spread σ_h, noise mV, candidates/trace)
scen = mode == "wide" ? [(κ, :free, 0.0, NOISE, M_PER) for κ in (0.4, 0.8, 1.6)] :
       mode == "nuisance" ? [(κ, :free, sh, nz, κ == Inf ? 100_000 : M_PER) for κ in (0.4, Inf) for sh in (0.0, 0.25, 0.5) for nz in (0.3, 2.0)] :
       [(κ, g, 0.0, NOISE, M_PER) for g in (:known, :free) for κ in (0.02, 0.05, 0.10, 0.20, 0.40)]
println("\nscenario                                       accepted      R2 gNa  err×/÷   R2 INaPeak err×/÷   R2 gK   | ΔV@maxslope (mV): g_Na-30%  g_K-30%  M_2+5mV  M_7+5mV  M_6+5mV  M_1+40%  N_7+5mV")
results = []
for (κ, gKm, sh, nz, mp) in scen
    t0 = time(); r = scenario(κ, gKm; sigh=sh, noise=nz, m_per=mp); push!(results, merge(r, (sigh=sh, noise=nz)))
    @printf("κ=%-4s gK %-5s σh=%.2f noise=%.1f  %8d/%d (%.2f%%)  %6.3f  %5.2f    %6.3f  %5.2f    %6.3f   |  %+7.2f %+8.2f %+8.2f %+8.2f %+8.2f %+8.2f %+8.2f   [%.0f s]\n",
            isinf(κ) ? "box" : string(κ), gKm, sh, nz, r.nacc, r.nsim, 100r.nacc / r.nsim, r.r2_gNa, exp(r.sd_gNa), r.r2_INa, exp(r.sd_INa), r.r2_gK,
            r.dV_30, r.eff_gK30, r.eff_M2_p5, r.eff_M7_p5, r.eff_M6_p5, r.eff_M1_x14, r.eff_N7_p5, time() - t0); flush(stdout)
end
CSV.write(joinpath(@__DIR__, mode == "base" ? "sbi_information.csv" : "sbi_information_$(mode).csv"), DataFrame(results))
