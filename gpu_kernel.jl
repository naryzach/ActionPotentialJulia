# gpu_kernel.jl  (included from inside module ActionPotentialModel)
#
# Custom CUDA kernel + batched differential-evolution global search.
#
# WHY this replaces the DiffEqGPU ensemble grid search (see report.jmd, "GPU
# acceleration"): the old path was ~40x SLOWER than the CPU, because
#   * EnsembleGPUKernel stores a dense (6001 x 4 x Float64) solution per trajectory,
#   * a lock-step adaptive batch runs at the speed of its stiffest member,
#   * Float64 on a consumer GPU runs at 1/64 of Float32 throughput,
#   * a static Sobol grid is far less sample-efficient than differential evolution.
#
# This file instead:
#   * integrates the SAME Hodgkin-Huxley model (same rate functions, same
#     Nernst potentials, same stimulus, same scoring weights) with a fixed-step,
#     staggered exponential (Rush-Larsen) scheme — unconditionally stable for the
#     gating variables and for V, so no parameter draw can blow the integrator up;
#   * accumulates the SSE score INSIDE the kernel (no trajectory is stored or
#     copied back — only one Float64 score per candidate);
#   * runs one thread per candidate in Float32 (Float64 selectable for checks);
#   * drives it from a host-side differential-evolution loop whose whole
#     population is scored in one kernel launch per generation.
#
# The GPU stage is a GLOBAL SEARCH only. Its result is handed to the existing
# CPU Nelder-Mead refinement (exact Rosenbrock23 objective), so final fits are
# computed by the same objective as before — the GPU just finds the basin.

const _GPU_PARAMS = (:RMP, :M_1, :M_2, :M_6, :M_7, :H_1, :H_3, :H_4, :H_5, :H_6,
                     :N_1, :N_2, :N_6, :N_7, :g_Na, :g_K, :g_Leak)
const _GPU_NPAR = length(_GPU_PARAMS)

# Hardware ex2-based exponential on the GPU (~2 ulp, several times lower latency than
# the libdevice expf). Used instead of a blanket @fastmath so NaN/Inf semantics —
# which the kernel relies on to flag diverged candidates — are left intact.
@inline _gexp(x) = Base.FastMath.exp_fast(x)

@inline _gsoftplus(x::T) where {T} = (v = T(20) * x;
    v > 0 ? (v + log1p(_gexp(-v))) / T(20) : log1p(_gexp(v)) / T(20))

# cumulative stimulus charge ∫ I_stim up to absolute time Tt
@inline function _gqint(Tt::T, t0s::T, d::T, h::T, dim::T, Qtot::T) where {T}
    Tt <= t0s && return zero(T)
    Tt >= t0s + d && return Qtot
    return h * d / (dim + one(T)) * ((Tt - t0s) / d)^(dim + one(T))
end

# One Rush-Larsen gate update:  x' = x_inf + (x - x_inf) exp(-h (a+b))
@inline function _ggate(x::T, a::T, b::T, hs::T) where {T}
    s = a + b
    return s > T(1e-20) ? (a / s) + (x - a / s) * _gexp(-hs * s) : x
end

function _hh_kernel!(scores, Vout, extra, P, E, W, N::Int32, nsave::Int32, nsub::Int32, dt::T,
                     tot_wait::T, stim_d::T, stim_h::T, stim_dim::T,
                     E_K::T, E_Na::T, store::Bool) where {T}
    i = Int32((blockIdx().x - 1) * blockDim().x + threadIdx().x)
    if i <= N
        @inbounds begin
            RMP = P[1, i]; M1 = P[2, i]; M2 = P[3, i]; M6 = P[4, i]; M7 = P[5, i]
            H1 = P[6, i]; H3 = P[7, i]; H4 = P[8, i]; H5 = P[9, i]; H6 = P[10, i]
            N1 = P[11, i]; N2 = P[12, i]; N6 = P[13, i]; N7 = P[14, i]
            gNa = P[15, i]; gK = P[16, i]; gL = P[17, i]

            hs   = dt / T(nsub)
            Qtot = stim_h * stim_d / (stim_dim + one(T))

            V = RMP
            # steady-state gates at the resting potential (same u0 as the CPU path)
            an = N1 * _gsoftplus(V - N2); bn = _gexp((V + N7) / N6)
            am = M1 * _gsoftplus(V - M2); bm = _gexp((V + M7) / M6)
            ah = H1 * _gexp((V + H6) / H3); bh = one(T) / (one(T) + _gexp((V + H4) / H5))
            n = an / (an + bn); m = am / (am + bm); h = ah / (ah + bh)

            acc = 0.0
            pkNa = zero(T); pkK = zero(T)        # peak |I_Na| and I_K over the run (model units, uA/cm^2)
            for j in Int32(1):nsave
                w = W[j]
                if w != zero(T)
                    dv  = Float64(V - E[j])
                    acc += Float64(w) * dv * dv
                end
                if store
                    Vout[j, i] = V
                end
                j == nsave && break
                tbase = T(j - Int32(1)) * dt
                for k in Int32(1):nsub
                    ta = tbase + T(k - Int32(1)) * hs
                    an = N1 * _gsoftplus(V - N2); bn = _gexp((V + N7) / N6)
                    am = M1 * _gsoftplus(V - M2); bm = _gexp((V + M7) / M6)
                    ah = H1 * _gexp((V + H6) / H3); bh = one(T) / (one(T) + _gexp((V + H4) / H5))
                    n = _ggate(n, an, bn, hs)
                    m = _ggate(m, am, bm, hs)
                    h = _ggate(h, ah, bh, hs)

                    n2  = n * n
                    gKn = gK * n2 * n2
                    gNn = gNa * m * m * m * h
                    G   = gKn + gNn + gL
                    pkNa = max(pkNa, gNn * (E_Na - V)); pkK = max(pkK, gKn * (V - E_K))

                    Iavg = zero(T)
                    if ta + hs > tot_wait && ta < tot_wait + stim_d
                        Iavg = (_gqint(ta + hs, tot_wait, stim_d, stim_h, stim_dim, Qtot) -
                                _gqint(ta,      tot_wait, stim_d, stim_h, stim_dim, Qtot)) / hs
                    end
                    S    = gKn * E_K + gNn * E_Na + gL * RMP + Iavg
                    Vinf = S / G
                    V    = Vinf + (V - Vinf) * _gexp(-G * hs)
                end
            end
            scores[i] = isfinite(acc) ? acc : Inf
            extra[1, i] = pkNa; extra[2, i] = pkK
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Host-side context: experimental trace, scoring weights, device buffers
# ---------------------------------------------------------------------------
mutable struct GPUContext{T}
    E::CuVector{T}; W::CuVector{T}
    nsave::Int; nsub::Int
    dt::T; tot_wait::T; stim_d::T; stim_h::T; stim_dim::T; E_K::T; E_Na::T
    cap::Int
    Pdev::CuMatrix{T}; sdev::CuVector{Float64}; extra::CuMatrix{T}
end

# `stride` > 1 simulates and scores on every stride-th sample only (time step stride*dt). The
# kernel's cost is proportional to the number of time steps, so this is for the SEARCH on finely
# sampled (200 kHz) recordings; final scores are always recomputed by the CPU on every sample.
function gpu_context(ap::ActionPotential; T::Type=Float32, nsub::Int=4, capacity::Int=1024, stride::Int=1)
    idx = 1:stride:length(ap.time_points)
    time_points = ap.time_points[idx]; dt = ap.dt * stride
    masks = _score_masks(ap.tot_wait, time_points, dt, ap.stabil_time, cld(length(ap.trace_data), stride))
    w = zeros(T, length(idx))
    w[masks.idx_quiet] .= one(T); w[masks.idx_peak] .= T(5); w[masks.idx_post_peak] .= one(T)
    GPUContext{T}(CuArray(T.(ap.AP_val[idx])), CuArray(w), length(idx), nsub,
                  T(dt), T(ap.tot_wait), T(ap.stim_d), T(ap.stim_h), T(ap.stim_dim),
                  T(nernst(1, 5.4, 143)), T(nernst(1, 145, 9.6)),
                  capacity, CUDA.zeros(T, _GPU_NPAR, capacity), CUDA.zeros(Float64, capacity),
                  CUDA.zeros(T, 2, capacity))
end

# Build the (17 x N) per-candidate parameter matrix: base values with the
# optimised subset (rows `names`) replaced by the candidate columns of X.
function gpu_fullparams(base::NamedTuple, names::Tuple, X::AbstractMatrix, T::Type=Float32)
    N = size(X, 2)
    P = Matrix{T}(undef, _GPU_NPAR, N)
    for (r, k) in enumerate(_GPU_PARAMS)
        P[r, :] .= T(base[k])
    end
    for (c, k) in enumerate(names)
        r = findfirst(==(k), _GPU_PARAMS)
        r === nothing && error("parameter $k is not supported by the GPU kernel")
        P[r, :] .= T.(@view X[c, :])
    end
    return P
end

# Persistent-buffer variant of gpu_fullparams: the base (non-optimised) rows are
# written once, and each generation only the nd optimised rows are overwritten —
# rebuilding all 17 rows every generation cost more than the kernel itself.
function gpu_basematrix(base::NamedTuple, N::Int, T::Type=Float32)
    P = Matrix{T}(undef, _GPU_NPAR, N)
    for (r, k) in enumerate(_GPU_PARAMS)
        P[r, :] .= T(base[k])
    end
    return P
end

function gpu_setfree!(P::Matrix{T}, names::Tuple, X::AbstractMatrix) where {T}
    N = size(X, 2)
    for (c, k) in enumerate(names)
        r = findfirst(==(k), _GPU_PARAMS)
        r === nothing && error("parameter $k is not supported by the GPU kernel")
        @inbounds for i in 1:N
            P[r, i] = T(X[c, i])
        end
    end
    return P
end

# DE mutation + binomial crossover for the whole population, threaded over fixed
# chunks of individuals. Each chunk has its own RNG seeded from (seed, generation,
# chunk), so the result is identical for any thread count.
function _de_trials!(trial, X, order, npb, lb, ub, seed, g)
    nd, NP = size(X)
    nchunk = 48; csz = cld(NP, nchunk)
    Threads.@threads for c in 1:nchunk
        rng = Random.Xoshiro(hash((seed, g, c)))
        for i in ((c - 1) * csz + 1):min(c * csz, NP)
            r1 = rand(rng, 1:NP); while r1 == i; r1 = rand(rng, 1:NP); end
            r2 = rand(rng, 1:NP); while r2 == i || r2 == r1; r2 = rand(rng, 1:NP); end
            r3 = rand(rng, 1:NP); while r3 == i || r3 == r1 || r3 == r2; r3 = rand(rng, 1:NP); end
            F  = 0.4 + 0.5 * rand(rng); CR = 0.5 + 0.5 * rand(rng)
            jr = rand(rng, 1:nd)
            pb = order[rand(rng, 1:npb)]
            usepb = rand(rng) < 0.5
            for d in 1:nd
                xi = X[d, i]
                if rand(rng) < CR || d == jr
                    u = usepb ? xi + F * (X[d, pb] - xi) + F * (X[d, r1] - X[d, r2]) :
                                X[d, r1] + F * (X[d, r2] - X[d, r3])
                    u < lb[d] && (u = lb[d] + rand(rng) * (xi - lb[d]))
                    u > ub[d] && (u = ub[d] - rand(rng) * (ub[d] - xi))
                    trial[d, i] = u
                else
                    trial[d, i] = xi
                end
            end
        end
    end
    return trial
end

# ---------------------------------------------------------------------------
# Differential evolution driven from the host, whole population scored per launch
#
# Mixes two standard DE strategies per individual (50/50): rand/1 (explores)
# and current-to-pbest/1 (exploits, JADE-style), with dithered F and CR. With
# one kernel launch per generation costing ~30 ms for up to ~16k candidates, a
# large population is effectively free, which is what lets a plain DE reliably
# cross the "no AP fires" plateau that traps small populations.
# ---------------------------------------------------------------------------
function gpu_de_search!(ap::ActionPotential, opt_param_names::Tuple;
                        popsize::Int = 0, generations::Int = 300, patience::Int = 40,
                        tol::Float64 = 1e-6, bounds::Union{NamedTuple,Nothing} = nothing,
                        range::Float64 = 0.9, nsub::Int = 4, seed::Int = 20260930,
                        topk::Int = 16, verbose::Bool = true, T::Type = Float32, stride::Int = 1)
    nd = length(opt_param_names)
    NP = popsize > 0 ? popsize : max(4096, 1000 * nd)
    base = ap.params
    rng  = MersenneTwister(seed)

    lb = Float64[]; ub = Float64[]
    for k in opt_param_names
        if !isnothing(bounds) && haskey(bounds, k)
            push!(lb, bounds[k][1]); push!(ub, bounds[k][2])
        else
            val = base[k]
            lo = val > 0 ? val * (1 - range) : val * (1 + range)
            hi = val > 0 ? val * (1 + range) : val * (1 - range)
            lo > hi && ((lo, hi) = (hi, lo)); push!(lb, lo); push!(ub, hi)
        end
    end

    ctx  = gpu_context(ap; T=T, nsub=nsub, capacity=NP, stride=stride)
    Pbuf = gpu_basematrix(base, NP, T)
    evalpop(X) = (gpu_setfree!(Pbuf, opt_param_names, X); s = gpu_eval!(ctx, Pbuf);
                  map!(v -> isnan(v) ? Inf : v, s, s); s)

    sob = SobolSeq(lb, ub)
    X   = Matrix{Float64}(undef, nd, NP)
    for i in 1:NP; X[:, i] = next!(sob); end
    X[:, 1] = clamp.([Float64(base[k]) for k in opt_param_names], lb, ub)   # incumbent
    sc  = evalpop(X)

    trial = similar(X)
    best_hist = Float64[minimum(sc)]
    stall = 0; gens_run = 0
    verbose && @printf("GPU DE: %d candidates x up to %d generations (%d dims, Float%d, %d sub-steps/sample)\n",
                       NP, generations, nd, 8 * sizeof(T), nsub)
    for g in 1:generations
        gens_run = g
        order = sortperm(sc); npb = max(2, round(Int, 0.1 * NP))
        _de_trials!(trial, X, order, npb, lb, ub, seed, g)
        ts = evalpop(trial)
        for i in 1:NP
            if ts[i] <= sc[i]
                sc[i] = ts[i]
                @inbounds for d in 1:nd; X[d, i] = trial[d, i]; end
            end
        end
        b = minimum(sc); push!(best_hist, b)
        improved = isfinite(best_hist[end-1]) ? (best_hist[end-1] - b) > tol * max(abs(b), 1.0) : isfinite(b)
        stall = improved ? 0 : stall + 1
        verbose && (g % 25 == 0 || g == 1) && @printf("  gen %3d  best %.6g   median %.4g\n", g, b, median(filter(isfinite, sc)))
        stall >= patience && break
    end

    order = sortperm(sc)
    cands = Vector{Vector{Float64}}(); cscores = Float64[]
    span  = ub .- lb
    for idx in order
        isfinite(sc[idx]) || break
        x = X[:, idx]
        if all(c -> maximum(abs.((x .- c) ./ span)) > 1e-3, cands)
            push!(cands, x); push!(cscores, sc[idx])
        end
        length(cands) >= topk && break
    end
    isempty(cands) && (push!(cands, X[:, order[1]]); push!(cscores, sc[order[1]]))
    mk(x) = merge(base, (; zip(opt_param_names, x)...))
    verbose && @printf("GPU DE complete: best score %.6g after %d generations (%d evaluations)\n",
                       cscores[1], gens_run, NP * (gens_run + 1))
    return Dict("par" => mk(cands[1]), "value" => cscores[1],
                "candidates" => [mk(x) for x in cands], "gpu_scores" => cscores,
                "evals" => NP * (gens_run + 1), "generations" => gens_run)
end

# ---------------------------------------------------------------------------
# CMA-ES local refinement (GPU-scored). Differential evolution is excellent at
# crossing the "no AP fires" plateau but converges slowly along the narrow,
# curved g_Na/g_K compensation ridge that these fits live on; CMA-ES learns the
# ridge's covariance and follows it in far fewer generations. Starts from the
# DE winner in box-normalised coordinates with a small step size.
# ---------------------------------------------------------------------------
using LinearAlgebra

function gpu_cmaes_refine!(ap::ActionPotential, opt_param_names::Tuple, x0::NamedTuple;
                           lambda::Int = 2000, generations::Int = 300, sigma0::Float64 = 0.03,
                           bounds::Union{NamedTuple,Nothing} = nothing, range::Float64 = 0.9,
                           nsub::Int = 4, seed::Int = 20260930, verbose::Bool = true, T::Type = Float32,
                           ctx::Union{Nothing,GPUContext} = nothing, stride::Int = 1)
    n    = length(opt_param_names)
    base = ap.params
    rng  = MersenneTwister(seed + 1)
    lb = Float64[]; ub = Float64[]
    for k in opt_param_names
        if !isnothing(bounds) && haskey(bounds, k)
            push!(lb, bounds[k][1]); push!(ub, bounds[k][2])
        else
            val = base[k]
            lo = val > 0 ? val * (1 - range) : val * (1 + range)
            hi = val > 0 ? val * (1 + range) : val * (1 - range)
            lo > hi && ((lo, hi) = (hi, lo)); push!(lb, lo); push!(ub, hi)
        end
    end
    span  = ub .- lb
    toX(u) = lb .+ span .* u                       # u in [0,1]^n  ->  parameter space
    ctx === nothing && (ctx = gpu_context(ap; T=T, nsub=nsub, capacity=lambda, stride=stride))
    Pbuf = gpu_basematrix(base, max(lambda, 1), T)
    evalU(U) = (gpu_setfree!(Pbuf, opt_param_names, lb .+ span .* U);
                s = gpu_eval!(ctx, size(U, 2) == size(Pbuf, 2) ? Pbuf : Pbuf[:, 1:size(U, 2)]);
                map!(v -> isnan(v) ? Inf : v, s, s); s)

    m   = clamp.((Float64[x0[k] for k in opt_param_names] .- lb) ./ span, 0.0, 1.0)
    σ   = sigma0
    μ   = lambda ÷ 2
    w   = log(μ + 0.5) .- log.(1:μ); w ./= sum(w)
    μef = 1 / sum(abs2, w)
    cσ  = (μef + 2) / (n + μef + 5)
    dσ  = 1 + 2 * max(0.0, sqrt((μef - 1) / (n + 1)) - 1) + cσ
    cc  = (4 + μef / n) / (n + 4 + 2μef / n)
    c1  = 2 / ((n + 1.3)^2 + μef)
    cμ  = min(1 - c1, 2 * (μef - 2 + 1 / μef) / ((n + 2)^2 + μef))
    chiN = sqrt(n) * (1 - 1 / (4n) + 1 / (21n^2))
    pc = zeros(n); ps = zeros(n); C = Matrix{Float64}(I, n, n)
    B  = Matrix{Float64}(I, n, n); D = ones(n)

    f_m = evalU(reshape(m, n, 1))[1]
    best_f = f_m; best_u = copy(m); stall = 0; gens_run = 0
    verbose && @printf("GPU CMA-ES refine: λ=%d, σ0=%.3g, start score %.6g\n", lambda, σ, f_m)
    for g in 1:generations
        gens_run = g
        Z = randn(rng, n, lambda)
        U = clamp.(m .+ σ .* ((B * Diagonal(D)) * Z), 0.0, 1.0)
        Y = (U .- m) ./ σ                      # repaired step actually taken
        f = evalU(U)
        idx = sortperm(f)
        fb = f[idx[1]]
        if fb < best_f
            rel = (best_f - fb) / max(abs(best_f), 1.0)
            best_f = fb; best_u = U[:, idx[1]]
            stall = rel > 1e-6 ? 0 : stall + 1     # sub-1e-6 gains are below the solver's own noise floor
        else
            stall += 1
        end
        yw = Y[:, idx[1:μ]] * w
        m  = clamp.(m .+ σ .* yw, 0.0, 1.0)
        Cinvsqrt = B * Diagonal(1 ./ D) * B'
        ps = (1 - cσ) .* ps .+ sqrt(cσ * (2 - cσ) * μef) .* (Cinvsqrt * yw)
        hσ = norm(ps) / sqrt(1 - (1 - cσ)^(2 * (g + 1))) / chiN < 1.4 + 2 / (n + 1) ? 1.0 : 0.0
        pc = (1 - cc) .* pc .+ hσ * sqrt(cc * (2 - cc) * μef) .* yw
        Ysel = Y[:, idx[1:μ]]
        rank_mu = Ysel * Diagonal(w) * Ysel'
        C = (1 - c1 - cμ) .* C .+ c1 .* (pc * pc' .+ (1 - hσ) * cc * (2 - cc) .* C) .+ cμ .* rank_mu
        C = (C .+ C') ./ 2
        σ *= exp((cσ / dσ) * (norm(ps) / chiN - 1))
        E = eigen(Symmetric(C))
        D = sqrt.(max.(E.values, 1e-20)); B = E.vectors
        verbose && (g % 25 == 0) && @printf("  gen %3d  best %.8g   σ=%.3g\n", g, best_f, σ)
        (σ * maximum(D) < 1e-7 || stall >= 15) && break
    end
    xbest = toX(best_u)
    verbose && @printf("GPU CMA-ES complete: %.8g -> %.8g in %d generations (%d evaluations)\n",
                       f_m, best_f, gens_run, lambda * (gens_run + 1))
    return Dict("par" => merge(base, (; zip(opt_param_names, xbest)...)), "value" => best_f,
                "evals" => lambda * (gens_run + 1))
end

# Score N candidates; returns Vector{Float64} (and the traces if store=true).
function gpu_eval!(ctx::GPUContext{T}, P::Matrix{T}; store::Bool=false) where {T}
    N = size(P, 2)
    if N > ctx.cap
        ctx.cap  = N
        ctx.Pdev = CUDA.zeros(T, _GPU_NPAR, N)
        ctx.sdev = CUDA.zeros(Float64, N)
        ctx.extra = CUDA.zeros(T, 2, N)
    end
    copyto!(ctx.Pdev, 1, P, 1, length(P))
    Vout = store ? CUDA.zeros(T, ctx.nsave, N) : CUDA.zeros(T, 1, 1)
    threads = 128
    blocks  = cld(N, threads)
    CUDA.@sync @cuda threads=threads blocks=blocks _hh_kernel!(
        ctx.sdev, Vout, ctx.extra, ctx.Pdev, ctx.E, ctx.W, Int32(N), Int32(ctx.nsave), Int32(ctx.nsub), ctx.dt,
        ctx.tot_wait, ctx.stim_d, ctx.stim_h, ctx.stim_dim, ctx.E_K, ctx.E_Na, store)
    scores = Vector{Float64}(undef, N)
    copyto!(scores, 1, ctx.sdev, 1, N)
    return store ? (scores, Array(Vout)) : scores
end

# Peak |I_Na| and I_K (uA/cm^2) of the most recent gpu_eval! call, as a 2 x N host matrix.
function gpu_peaks(ctx::GPUContext{T}, N::Int) where {T}
    h = Matrix{T}(undef, 2, N); copyto!(h, 1, ctx.extra, 1, 2N); return h
end
