# analysis/hierarchical_gna.jl
#
# Shared-gating hierarchical fit: all traces share ONE set of kinetic + h-gate parameters (11),
# each trace has its OWN g_Na and g_K. Pooling over traces with different resting potentials and
# stimuli pins the shared curves (analysis/pooled_identifiability.jl: profiles steepen >10x with
# K=9 traces), after which every trace's g_Na is determined — the thing a single-trace fit cannot do.
# The shared-gating assumption is supported for EPN vs WT by heterologous expression (Del Carlo et
# al. [6]: activation and inactivation voltage-dependence identical); it is an ASSUMPTION for P.
#
# Objective  S(theta_s) = sum_t  min_{g_Na,g_K}  score_t(theta_s, g_Na, g_K)
# (inner minimisation: 14x10 log-grid then a 7x7 refinement, all on the GPU), outer: GPU DE on theta_s.
#
#   julia -t 8 --project=. analysis/hierarchical_gna.jl synthetic   # known truth, imposed 30% EPN cut
#   julia -t 8 --project=. analysis/hierarchical_gna.jl real        # the 30 recorded traces
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Random, Printf, Sobol, CUDA

const MODE = length(ARGS) >= 1 ? ARGS[1] : "synthetic"
# "q" = ALSO give every trace its own free stimulus scale (injected charge relative to the cell's capacitance
# is not standardised in the preparation; the shared-gating fit without it left 6-17 mV residuals).
const USEQ = length(ARGS) >= 2 && ARGS[2] == "q"
const TAG  = MODE * (USEQ ? "_q" : "")
const NOISE = 0.5; const QSTEP = 0.30518
const names_s  = (:N_7, :N_6, :M_6, :M_7, :M_1, :M_2, :H_1, :H_3, :H_4, :H_5, :H_6)
const names_all = (names_s..., :g_Na, :g_K)
const kin = (:N_7, :N_6, :M_6, :M_7, :M_1, :M_2)
const NA_ = USEQ ? 10 : 14; const NK_ = USEQ ? 7 : 10          # coarser (g_Na, g_K) grid when a stimulus-scale grid multiplies the cost
const GNA1 = collect(exp.(range(log(10), log(600), length=NA_))); const GK1 = collect(exp.(range(log(1), log(200), length=NK_)))
const GRID1 = [(a, k) for a in GNA1 for k in GK1]; const NG1 = length(GRID1)
const OFF = [(i, j) for i in -3:3 for j in -3:3]; const NG2 = length(OFF)
const STEP_A = (log(600) - log(10)) / (NA_ - 1) / 3; const STEP_K = (log(200) - log(1)) / (NK_ - 1) / 3

# ------------------------------------------------------------------ real conditions
Pfit = vcat([CSV.read(joinpath(_ROOT, "Parameter_Files", "Trace", "latest", "Atratus_$(g)_trace_parameters.csv"), DataFrame) for g in ("WT", "P", "EPN")]...)
Pfit.name = strip.(String.(Pfit.name))
function harm(t, v)
    dt = round(t[2] - t[1], digits=3); k = round(Int, 0.02 / dt); k == 1 && return t, v
    n = (length(v) ÷ k) * k
    [mean(@view t[(i-1)*k+1:i*k]) for i in 1:(n÷k)], [mean(@view v[(i-1)*k+1:i*k]) for i in 1:(n÷k)]
end
aps = AM.ActionPotential[]; tnames = String[]; glabel = String[]; fitrows = DataFrameRow[]
for (grp, file) in (("WT","Atratus_WT.csv"),("P","Atratus_P.csv"),("EPN","Atratus_EPN.csv"))
    path = joinpath(data_folder, file); nc = length(split(readlines(path)[4], ','))
    df = CSV.read(path, DataFrame; header=4, types=[Float64 for _ in 1:nc], missingstring="")
    for i in 1:(ncol(df) ÷ 2)
        t = collect(skipmissing(df[:, 2i-1])); v = collect(skipmissing(df[:, 2i])); th, vh = harm(t, v)
        name = strip(names(df)[2i]); ap = AM.ActionPotential(par_0, vh, th, name=name)
        redirect_stdout(devnull) do; AM.find_foot!(ap); end
        push!(aps, ap); push!(tnames, name); push!(glabel, grp); push!(fitrows, Pfit[findfirst(==(name), Pfit.name), :])
    end
end

# ------------------------------------------------------------------ data: synthetic or real
rngd = Xoshiro(2026)
function plausible(v, ap)
    i0 = round(Int, ap.tot_wait / ap.dt) + 1; seg = v[i0:min(i0 + 400, end)]
    maximum(seg) - ap.params.RMP > 60 && maximum(seg) > 0 && v[end] < ap.params.RMP + 25
end
θs_true = nothing; gna_true = Float64[]; use_idx = Int[]; datas = Vector{Vector{Float32}}()
if MODE == "synthetic"
    t0 = findfirst(==("CRF2716-AP1-atratus-P"), tnames); r = fitrows[t0]
    θs_true = Float64[[r[k] for k in kin]..., [par_0[k] for k in (:H_1, :H_3, :H_4, :H_5, :H_6)]...]
    for t in 1:30
        ap = aps[t]; ctx = AM.gpu_context(ap; nsub=4, capacity=1); P = AM.gpu_basematrix(ap.params, 1, Float32)
        for attempt in 1:60
            gNa = 100 * exp(0.4 * randn(rngd)) * (glabel[t] == "EPN" ? 0.7 : 1.0); gK = 40 * exp(0.3 * randn(rngd))
            AM.gpu_setfree!(P, names_all, reshape([θs_true; gNa; gK], :, 1)); _, V = AM.gpu_eval!(ctx, P; store=true); v = Float64.(V[:, 1])
            if plausible(v, ap)
                push!(use_idx, t); push!(gna_true, gNa)
                push!(datas, Float32.(round.((v .+ NOISE .* randn(rngd, length(v))) ./ QSTEP) .* QSTEP)); break
            end
        end
    end
    @printf("synthetic truth: %d/30 conditions produced a plausible AP (EPN true g_Na imposed ×0.7)\n", length(use_idx))
else
    use_idx = collect(1:30); datas = [Float32.(aps[t].AP_val) for t in use_idx]
end
T = length(use_idx); lab = glabel[use_idx]

# ------------------------------------------------------------------ objective
const NPS = (MODE == "real" && !USEQ) ? 400 : 300
ctxs = [begin ap = aps[t]; c = AM.gpu_context(ap; nsub=4, capacity=NPS * NG1); c.E = CuArray(datas[k]); c end for (k, t) in enumerate(use_idx)]
pbuf = [AM.gpu_basematrix(aps[t].params, NPS * NG1, Float32) for t in use_idx]
function trace_min(k, Xs)               # per-trace inner minimisation for every candidate theta_s (columns of Xs); returns scores, argmin (g_Na, g_K)
    n = size(Xs, 2); ctx = ctxs[k]; P = pbuf[k]
    X1 = vcat(repeat(Xs, inner=(1, NG1)), repeat(reduce(hcat, [[a, kk] for (a, kk) in GRID1]), outer=(1, n)))
    AM.gpu_setfree!(P, names_all, X1); s1 = AM.gpu_eval!(ctx, P); s1 = map(v -> isnan(v) ? Inf : v, s1)
    best1 = [argmin(@view s1[(i-1)*NG1+1:i*NG1]) for i in 1:n]
    c1 = [GRID1[b] for b in best1]
    X2 = vcat(repeat(Xs, inner=(1, NG2)), zeros(2, n * NG2))
    for i in 1:n, (q, (da, dk)) in enumerate(OFF)
        X2[12, (i-1)*NG2+q] = clamp(c1[i][1] * exp(da * STEP_A), 10.0, 600.0); X2[13, (i-1)*NG2+q] = clamp(c1[i][2] * exp(dk * STEP_K), 1.0, 200.0)
    end
    AM.gpu_setfree!(P, names_all, X2); s2 = map(v -> isnan(v) ? Inf : v, AM.gpu_eval!(ctx, P))
    sc = Vector{Float64}(undef, n); arg = Vector{NTuple{2,Float64}}(undef, n)
    for i in 1:n
        blk = @view s2[(i-1)*NG2+1:i*NG2]; q = argmin(blk); sc[i] = min(blk[q], s1[(i-1)*NG1+best1[i]])
        arg[i] = (X2[12, (i-1)*NG2+q], X2[13, (i-1)*NG2+q])
    end
    sc, arg
end

# ---- variant with a per-trace free stimulus scale q (multiplies the fitted foot amplitude, i.e. the injected charge) ----
const QGRID = (0.5, 0.7, 1.0, 1.4, 2.0); const QREF = (0.84, 1.0, 1.19)
const GRIDMAT = reduce(hcat, [[a, kk] for (a, kk) in GRID1])
h0s = [aps[t].stim_h for t in use_idx]
function trace_min_q(k, Xs)
    n = size(Xs, 2); ctx = ctxs[k]; P = pbuf[k]; h0 = h0s[k]
    AM.gpu_setfree!(P, names_all, vcat(repeat(Xs, inner=(1, NG1)), repeat(GRIDMAT, outer=(1, n))))
    bs = fill(Inf, n); ba = zeros(n); bk = zeros(n); bq = zeros(n)
    for q in QGRID                                           # stage 1: (g_Na, g_K) grid at each stimulus scale
        ctx.stim_h = Float32(h0 * q); s = AM.gpu_eval!(ctx, P)
        for i in 1:n
            blk = @view s[(i-1)*NG1+1:i*NG1]; m = argmin(blk); v = isnan(blk[m]) ? Inf : blk[m]
            if v < bs[i]; bs[i] = v; (ba[i], bk[i]) = GRID1[m]; bq[i] = q; end
        end
    end
    best = copy(bs); arg = [(ba[i], bk[i], bq[i]) for i in 1:n]
    for q in QGRID                                           # stage 2: 7x7 refinement x 3 finer stimulus scales, grouped by best q
        I = findall(==(q), bq); isempty(I) && continue; m = length(I)
        X2 = vcat(repeat(Xs[:, I], inner=(1, NG2)), zeros(2, m * NG2))
        for (ii, i) in enumerate(I), (qq, (da, dk)) in enumerate(OFF)
            X2[12, (ii-1)*NG2+qq] = clamp(ba[i] * exp(da * STEP_A), 10.0, 600.0); X2[13, (ii-1)*NG2+qq] = clamp(bk[i] * exp(dk * STEP_K), 1.0, 200.0)
        end
        AM.gpu_setfree!(P, names_all, X2)
        for qm in QREF
            ctx.stim_h = Float32(h0 * q * qm); s = AM.gpu_eval!(ctx, P)
            for ii in 1:m
                blk = @view s[(ii-1)*NG2+1:ii*NG2]; mm = argmin(blk); v = isnan(blk[mm]) ? Inf : blk[mm]; i = I[ii]
                if v < best[i]; best[i] = v; arg[i] = (X2[12, (ii-1)*NG2+mm], X2[13, (ii-1)*NG2+mm], q * qm); end
            end
        end
    end
    best, arg
end
trace_fn(k, Xs) = USEQ ? trace_min_q(k, Xs) : trace_min(k, Xs)
hier_scores(Xs) = sum(trace_fn(k, Xs)[1] for k in 1:T)

# ------------------------------------------------------------------ outer DE over theta_s
function box()
    if MODE == "synthetic"
        lo = similar(θs_true); hi = similar(θs_true)
        for (j, k) in enumerate(names_s)
            b = par_bounds[k]; sp = k in kin ? 1.5 : 1.8; a, c = sort([θs_true[j] * sp, θs_true[j] / sp]); lo[j] = max(a, b[1]); hi[j] = min(c, b[2]); lo[j] > hi[j] && ((lo[j], hi[j]) = b)
        end
        return lo, hi
    end
    med = [median([Float64(fitrows[t][k]) for t in 1:30]) for k in kin]; lo = Float64[]; hi = Float64[]
    for (j, k) in enumerate(names_s)
        b = par_bounds[k]; c = k in kin ? med[j] : par_0[k]; sp = k in kin ? 2.0 : 2.0; a, d = sort([c * sp, c / sp]); push!(lo, max(a, b[1])); push!(hi, min(d, b[2]))
    end
    lo, hi
end
lo, hi = box(); nd = length(names_s); NP = NPS; GENS = MODE == "real" ? (USEQ ? 250 : 300) : 150
sob = SobolSeq(lo, hi); X = Matrix{Float64}(undef, nd, NP); for i in 1:NP; X[:, i] = next!(sob); end
MODE == "synthetic" && (X[:, 1] = θs_true)
# warm start: best shared parameters of the previous (no stimulus-scale) real-data fit
USEQ && MODE == "real" && (X[:, 1] = clamp.([75.89, -12.12, -10.88, 5.093, 1.074, -115.0, 0.9203, -32.36, 71.87, -2.01, 194.3], lo, hi))
t0 = time(); sc = hier_scores(X); trial = similar(X)
@printf("%s mode: %d traces, %d shared parameters, DE %d x %d gens; initial best %.5g  (%.1f s/generation)\n", MODE, T, nd, NP, GENS, minimum(sc), time() - t0); flush(stdout)
for g in 1:GENS
    order = sortperm(sc); AM._de_trials!(trial, X, order, max(2, NP ÷ 10), lo, hi, 7, g); ts = hier_scores(trial)
    for i in 1:NP; if ts[i] <= sc[i]; sc[i] = ts[i]; for d in 1:nd; X[d, i] = trial[d, i]; end; end; end
    g % 25 == 0 && (@printf("  gen %3d  best %.6g  [%.0f s]\n", g, minimum(sc), time() - t0); flush(stdout))
end
ib = argmin(sc); θbest = X[:, ib]
fin = [trace_fn(k, reshape(θbest, :, 1)) for k in 1:T]
gna_est = [f[2][1][1] for f in fin]; gk_est = [f[2][1][2] for f in fin]; tr_score = [f[1][1] for f in fin]
q_est = USEQ ? [f[2][1][3] for f in fin] : ones(T)
wsum = [sum(Array(ctxs[k].W)) for k in 1:T]; rms = sqrt.(tr_score ./ wsum)        # weighted RMS residual per trace (mV)
println("\nbest shared parameters: ", join([@sprintf("%s=%.4g", k, v) for (k, v) in zip(names_s, θbest)], "  "))
MODE == "synthetic" && println("true shared parameters: ", join([@sprintf("%s=%.4g", k, v) for (k, v) in zip(names_s, θs_true)], "  "))

# ------------------------------------------------------------------ readout
function group_effect(gl, x, a, b; B=10_000)    # geometric-mean ratio b/a with bootstrap CI
    xa = x[gl .== a]; xb = x[gl .== b]; rg = Xoshiro(3)
    est = exp(mean(xb) - mean(xa)); bs = [exp(mean(rand(rg, xb, length(xb))) - mean(rand(rg, xa, length(xa)))) for _ in 1:B]
    (est, quantile(bs, 0.025), quantile(bs, 0.975))
end
lg = log.(gna_est)
if MODE == "synthetic"
    lt = log.(gna_true); err = lg .- lt
    @printf("\nper-trace log g_Na recovery: correlation %.2f, RMS error %.2f (×/÷ %.2f), median |error| %.2f, bias %+.2f\n", cor(lg, lt), sqrt(mean(err .^ 2)), exp(sqrt(mean(err .^ 2))), median(abs.(err)), mean(err))
    println("imposed EPN/WT g_Na ratio = 0.70 ; WT and P true ratio = 1.00")
    for (a, b) in (("WT", "EPN"), ("WT", "P"))
        e, l, h = group_effect(lab, lg, a, b); et = exp(mean(lt[lab .== b]) - mean(lt[lab .== a]))
        @printf("  %s/%s: recovered %.2f  [%.2f, %.2f]   (realised truth %.2f)\n", b, a, e, l, h, et)
    end
else
    println("\nper-trace fitted g_Na under shared gating (median [range] by genotype):")
    for g in ("WT", "P", "EPN"); x = gna_est[lab .== g]; @printf("  %-3s n=%2d  median %.0f  [%.0f, %.0f]\n", g, length(x), median(x), minimum(x), maximum(x)); end
    for (a, b) in (("WT", "EPN"), ("WT", "P"))
        e, l, h = group_effect(lab, lg, a, b); @printf("  %s/%s geometric-mean g_Na ratio %.2f  [%.2f, %.2f]  (literature: EPN/WT ≈ 0.70)\n", b, a, e, l, h)
    end
    @printf("  weighted RMS residual per trace under SHARED gating: median %.2f mV, range [%.2f, %.2f]; traces with RMS > 4 mV: %d of %d\n",
            median(rms), minimum(rms), maximum(rms), count(>(4), rms), T)
    println("  per-trace: ", join([@sprintf("%s %.0f/%.1fmV", tnames[use_idx[k]][1:min(8, end)], gna_est[k], rms[k]) for k in 1:T], " | "))
    # g_Na under shared gating vs the (non-identifiable) single-trace fits
    @printf("  correlation of log g_Na (shared-gating) with log g_Na (single-trace fit): %.2f\n", cor(lg, log.([fitrows[t].g_Na for t in use_idx])))
    @printf("  g_Na SD across traces within genotype (log): %s\n", join([@sprintf("%s %.2f", g, std(lg[lab .== g])) for g in ("WT", "P", "EPN")], "  "))
    if USEQ
        @printf("  fitted stimulus scale q (×fitted foot amplitude): median %.2f, range [%.2f, %.2f]; by genotype %s\n", median(q_est), minimum(q_est), maximum(q_est),
                join([@sprintf("%s %.2f", g, median(q_est[lab .== g])) for g in ("WT", "P", "EPN")], "  "))
        @printf("  correlation of log q with fitted-RMP: %.2f   with log g_Na: %.2f\n", cor(log.(q_est), [aps[t].params.RMP for t in use_idx]), cor(log.(q_est), lg))
    end
end
CSV.write(joinpath(@__DIR__, "hierarchical_gna_$(TAG).csv"), DataFrame(trace=tnames[use_idx], group=lab, gNa_est=gna_est, gK_est=gk_est, q_scale=q_est, rms_mV=rms,
          gNa_true=(MODE == "synthetic" ? gna_true : fill(NaN, T))))
