# analysis/pooled_identifiability.jl
#
# analysis/sbi_information.jl showed that g_Na is recoverable from model-free AP features when
# the Na-inactivation (h-gate) curve is known, but not when it is uncertain by only ±25% — while
# the peak Na current is recoverable regardless. The resting potential varies a lot between traces
# (-37 to -80 mV) and sets the resting availability of Na channels — a natural "holding-potential
# sweep". HYPOTHESIS: if the traces of a genotype share one g_Na and one h-curve, FITTING THEM
# JOINTLY (sum of SSE over K traces, one shared parameter vector, per-trace RMP and stimulus)
# makes g_Na identifiable, which single-trace fits are not.
#
# Test with a KNOWN truth, as a PROFILE (a global 13-D search from scratch does not converge reliably,
# which would confound identifiability with optimiser failure — see git history):
#   truth  = the fitted parameters of one real, well-fitted trace (so the AP exists), default h-gate;
#   data   = K virtual traces from that truth under K real traces' RMP / stimulus conditions,
#            + 0.5 mV noise + ADC quantisation;
#   profile: fix g_Na at truth x {0.5, 0.7, 1, 1.4, 2}; re-fit the OTHER 12 parameters (6 kinetic,
#            g_K, 5 h-gate) pooled over K traces, starting in a neighbourhood of the truth (GPU DE).
# If pooling identifies g_Na, the minimum score rises steeply as g_Na moves away from truth with
# K=9 but stays flat with K=1. Read: score(g)/score(truth), and (score(g)-score(truth))/sigma^2.
#
# Run from the project root:  julia -t 8 --project=. analysis/pooled_identifiability.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Random, Printf, Sobol, CUDA

const NOISE = 0.5; const QSTEP = 0.30518; const SIG2 = NOISE^2 + QSTEP^2 / 12
const names12 = (:N_7, :N_6, :M_6, :M_7, :M_1, :M_2, :g_K, :H_1, :H_3, :H_4, :H_5, :H_6)
const names13 = (:N_7, :N_6, :M_6, :M_7, :M_1, :M_2, :g_Na, :g_K, :H_1, :H_3, :H_4, :H_5, :H_6)
const kin = (:N_7, :N_6, :M_6, :M_7, :M_1, :M_2)

Pfit = vcat([CSV.read(joinpath(_ROOT, "Parameter_Files", "Trace", "latest", "Atratus_$(g)_trace_parameters.csv"), DataFrame) for g in ("WT", "P", "EPN")]...)
Pfit.name = strip.(String.(Pfit.name))
function harm(t, v)
    dt = round(t[2] - t[1], digits=3); k = round(Int, 0.02 / dt); k == 1 && return t, v
    n = (length(v) ÷ k) * k
    [mean(@view t[(i-1)*k+1:i*k]) for i in 1:(n÷k)], [mean(@view v[(i-1)*k+1:i*k]) for i in 1:(n÷k)]
end
aps = AM.ActionPotential[]; fitrow = DataFrameRow[]; tnames = String[]
for (grp, file) in (("WT","Atratus_WT.csv"),("P","Atratus_P.csv"),("EPN","Atratus_EPN.csv"))
    path = joinpath(data_folder, file); nc = length(split(readlines(path)[4], ','))
    df = CSV.read(path, DataFrame; header=4, types=[Float64 for _ in 1:nc], missingstring="")
    for i in 1:(ncol(df) ÷ 2)
        t = collect(skipmissing(df[:, 2i-1])); v = collect(skipmissing(df[:, 2i])); th, vh = harm(t, v)
        name = strip(names(df)[2i]); ap = AM.ActionPotential(par_0, vh, th, name=name)
        redirect_stdout(devnull) do; AM.find_foot!(ap); end
        push!(aps, ap); push!(fitrow, Pfit[findfirst(==(name), Pfit.name), :]); push!(tnames, name)
    end
end

mutable struct Pool; ctxs::Vector{Any}; Pbufs::Vector{Matrix{Float32}}; end
function make_pool(idx, data, NP, gNa)
    ctxs = Any[]; Pb = Matrix{Float32}[]
    for (k, t) in enumerate(idx)
        ap = aps[t]; ctx = AM.gpu_context(ap; nsub=4, capacity=NP); ctx.E = CuArray(Float32.(data[k])); push!(ctxs, ctx)
        P = AM.gpu_basematrix(ap.params, NP, Float32); P[15, :] .= Float32(gNa); push!(Pb, P)     # row 15 = g_Na
    end
    Pool(ctxs, Pb)
end
function pooled_scores(pool::Pool, X)
    tot = zeros(size(X, 2))
    for k in eachindex(pool.ctxs)
        AM.gpu_setfree!(pool.Pbufs[k], names12, X); s = AM.gpu_eval!(pool.ctxs[k], pool.Pbufs[k]); tot .+= map(v -> isnan(v) ? Inf : v, s)
    end
    tot
end
# neighbourhood of the truth: kinetics ±(log-normal 0.3), g_K ×/÷3, h-gate parameters ×/÷1.6 (clamped to the physiological box)
function local_box(θ12)
    lo = similar(θ12); hi = similar(θ12)
    for (j, k) in enumerate(names12)
        b = par_bounds[k]; spread = k === :g_K ? 3.0 : k in kin ? 1.35 : 1.6
        a, c = sort([θ12[j] * spread, θ12[j] / spread]); lo[j] = max(a, b[1]); hi[j] = min(c, b[2])
        lo[j] > hi[j] && ((lo[j], hi[j]) = b)
    end
    lo, hi
end
function de_fit(pool, θ12, NP, gens; seed=5)
    lo, hi = local_box(θ12); nd = 12; sob = SobolSeq(lo, hi); X = Matrix{Float64}(undef, nd, NP)
    for i in 1:NP; X[:, i] = next!(sob); end; X[:, 1] = clamp.(θ12, lo, hi)
    sc = pooled_scores(pool, X); trial = similar(X)
    for g in 1:gens
        order = sortperm(sc); AM._de_trials!(trial, X, order, max(2, NP ÷ 10), lo, hi, seed, g)
        ts = pooled_scores(pool, trial)
        for i in 1:NP; if ts[i] <= sc[i]; sc[i] = ts[i]; for d in 1:nd; X[d, i] = trial[d, i]; end; end; end
    end
    minimum(sc)
end
function virtual_traces(θ13, K, t_self, rng)
    cand = vcat(t_self, shuffle(rng, setdiff(1:30, t_self))); idx = Int[]; data = Vector{Vector{Float32}}()
    for t in cand
        ap = aps[t]; ctx = AM.gpu_context(ap; nsub=4, capacity=1)
        P = AM.gpu_basematrix(ap.params, 1, Float32); AM.gpu_setfree!(P, names13, reshape(θ13, :, 1))
        _, V = AM.gpu_eval!(ctx, P; store=true); v = Float64.(V[:, 1])
        i0 = round(Int, ap.tot_wait / ap.dt) + 1; seg = v[i0:min(i0 + 400, end)]
        (maximum(seg) - ap.params.RMP > 60 && maximum(seg) > 0 && v[end] < ap.params.RMP + 25) || continue
        push!(idx, t); push!(data, Float32.(round.((v .+ NOISE .* randn(rng, length(v))) ./ QSTEP) .* QSTEP))
        length(idx) == K && break
    end
    idx, data
end

NP = 10_000; GENS = 120; ratios = (0.5, 0.7, 1.0, 1.4, 2.0)
truths = [t for t in 1:30 if fitrow[t].score < 5500 && fitrow[t].g_Na > 15 && fitrow[t].g_Na < 500]
truths = truths[round.(Int, range(1, length(truths), length=min(6, length(truths))))]
println("truth traces: ", [tnames[t] for t in truths])
println("\ntruth trace               K   g_Na ratio:  ", join([@sprintf("%5.1f", r) for r in ratios], "  "), "   <- minimum pooled score relative to its value at the truth (>1 = g_Na change is detectable)")
rows = DataFrame(trace=String[], K=Int[], ratio=Float64[], score=Float64[], score_rel=Float64[], dz=Float64[])
for t0 in truths
    r = fitrow[t0]; θ13 = Float64[r[k] for k in names13]; θ13[9:13] .= [par_0[k] for k in names13[9:13]]   # truth uses the default h-gate
    rng = Xoshiro(900 + t0); idx9, data9 = virtual_traces(θ13, 9, t0, rng)
    for K in (1, 3, 9)
        K > length(idx9) && continue
        sc = Float64[]
        for ρ in ratios
            pool = make_pool(idx9[1:K], data9[1:K], NP, θ13[7] * ρ); push!(sc, de_fit(pool, θ13[[1:6; 8:13]], NP, GENS))
        end
        base = sc[findfirst(==(1.0), ratios)]
        for (ρ, s) in zip(ratios, sc); push!(rows, (tnames[t0], K, ρ, s, s / base, (s - base) / SIG2)); end
        @printf("%-26s %2d              %s   (K traces fire: %d)\n", tnames[t0], K, join([@sprintf("%5.2f", s / base) for s in sc], "  "), length(idx9)); flush(stdout)
    end
end
CSV.write(joinpath(@__DIR__, "pooled_identifiability.csv"), rows)
println("\nmedian over truths of score(g)/score(truth), by K and g_Na ratio:")
for K in (1, 3, 9)
    sub = rows[rows.K .== K, :]; isempty(sub) && continue
    println(@sprintf("  K=%d: ", K), join([@sprintf("×%.1f → %.2f", ρ, median(sub.score_rel[sub.ratio .== ρ])) for ρ in ratios], "   "))
end
