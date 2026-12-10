# analysis/gpu_de_native.jl — differential evolution that runs ENTIRELY on the GPU.
#
# The host-driven DE (gpu_kernel.jl) spends as long mutating the population on the CPU and copying it
# back and forth as the GPU spends simulating. Here one kernel launch per generation builds each
# trial (rand/1 or current-to-pbest/1, "pbest" by tournament, dithered F and CR), evaluates it and
# keeps the better of parent and trial (double-buffered, so the whole population updates together).
# Many independent searches ("groups", e.g. one per trace) share the same launch: group g owns
# individuals (g-1)*NP+1 : g*NP and never exchanges information with the others.
#
# `ev(i, x::NTuple{ND,Float32}) -> Float32` is any isbits-adaptable functor (lower is better).
using CUDA

@inline function _mix64(z::UInt64)
    z += 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    z ⊻ (z >> 31)
end
# k-th uniform draw in [0,1) for individual i of generation gen
@inline _u(seed::UInt64, gen::Int32, i::Int32, k::Int32) =
    Float32(_mix64(seed ⊻ (UInt64(gen % UInt32) << 40) ⊻ (UInt64(i % UInt32) << 8) ⊻ UInt64(k % UInt32)) >> 40) * Float32(2.0^-24)
@inline _ri(seed, gen, i, k, n::Int32) = unsafe_trunc(Int32, _u(seed, gen, i, k) * Float32(n)) + Int32(1)

@inline function _pick3(seed, gen, i, li, NP::Int32)
    r1 = _ri(seed, gen, i, Int32(1), NP); r1 == li && (r1 = r1 % NP + Int32(1))
    r2 = _ri(seed, gen, i, Int32(2), NP)
    while r2 == li || r2 == r1; r2 = r2 % NP + Int32(1); end
    r3 = _ri(seed, gen, i, Int32(3), NP)
    while r3 == li || r3 == r1 || r3 == r2; r3 = r3 % NP + Int32(1); end
    (r1, r2, r3)
end
# tournament of `k` random members: the winner is distributed like a top-(1/k) draw
@inline function _pbest(f, seed, gen, i, g0::Int32, NP::Int32, k::Int32)
    best = _ri(seed, gen, i, Int32(10), NP)
    for t in Int32(2):k
        c = _ri(seed, gen, i, Int32(10) + t, NP)
        @inbounds f[g0 + c] < f[g0 + best] && (best = c)
    end
    best
end
@inline function _trial_d(X, d, i, g0, r1, r2, r3, pb, F, CR, jr, usepb, lb, ub, seed, gen)
    @inbounds xi = X[d, i]
    u = _u(seed, gen, i, Int32(100) + Int32(d))
    (u < CR || d == jr) || return xi
    @inbounds v = usepb ? xi + F * (X[d, g0+pb] - xi) + F * (X[d, g0+r1] - X[d, g0+r2]) :
                          X[d, g0+r1] + F * (X[d, g0+r2] - X[d, g0+r3])
    u2 = _u(seed, gen, i, Int32(200) + Int32(d))
    @inbounds lo = lb[d]
    @inbounds hi = ub[d]
    v < lo ? lo + u2 * (xi - lo) : (v > hi ? hi - u2 * (hi - xi) : v)
end

function _de_kernel!(Xn, fn, X, f, lb::NTuple{ND,Float32}, ub::NTuple{ND,Float32}, ev, N::Int32, NP::Int32,
                     gen::Int32, seed::UInt64) where {ND}
    i = Int32((blockIdx().x - 1) * blockDim().x + threadIdx().x)
    i <= N || return nothing
    li = (i - Int32(1)) % NP + Int32(1); g0 = i - li
    r1, r2, r3 = _pick3(seed, gen, i, li, NP)
    pb = _pbest(f, seed, gen, i, g0, NP, Int32(8))
    F = 0.4f0 + 0.5f0 * _u(seed, gen, i, Int32(4))
    CR = 0.5f0 + 0.5f0 * _u(seed, gen, i, Int32(5))
    jr = _ri(seed, gen, i, Int32(6), Int32(ND))
    usepb = _u(seed, gen, i, Int32(7)) < 0.5f0
    trial = ntuple(d -> _trial_d(X, Int32(d), i, g0, r1, r2, r3, pb, F, CR, jr, usepb, lb, ub, seed, gen), Val(ND))
    ft = ev(i, trial)
    ft = isfinite(ft) ? ft : Inf32
    @inbounds if ft <= f[i]
        fn[i] = ft
        for d in 1:ND; Xn[d, i] = trial[d]; end
    else
        fn[i] = f[i]
        for d in 1:ND; Xn[d, i] = X[d, i]; end
    end
    return nothing
end

function _eval0_kernel!(f, X, ev, N::Int32, ::Val{ND}) where {ND}
    i = Int32((blockIdx().x - 1) * blockDim().x + threadIdx().x)
    i <= N || return nothing
    x = ntuple(d -> (@inbounds X[d, i]), Val(ND))
    v = ev(i, x)
    @inbounds f[i] = isfinite(v) ? v : Inf32
    return nothing
end

"""
    de_native(ev, lb, ub; NP, ngroups=1, gens=200, seed=1, X0=nothing, threads=256)

Returns `(X, f)` as host arrays: `X` is ND x (NP*ngroups), `f` the fitness of each individual.
"""
function de_native(ev, lb::AbstractVector, ub::AbstractVector; NP::Int, ngroups::Int = 1, gens::Int = 200,
                   seed::Integer = 1, X0 = nothing, threads::Int = 256)
    ND = length(lb); N = NP * ngroups
    lbt = NTuple{ND,Float32}(Float32.(lb)); ubt = NTuple{ND,Float32}(Float32.(ub))
    if X0 === nothing
        rng = Xoshiro(seed)
        X0 = Float32.(lb .+ (ub .- lb) .* rand(rng, Float64, ND, N))
    end
    X = CuArray(X0); Xn = similar(X)
    f = CUDA.zeros(Float32, N); fn = similar(f)
    blocks = cld(N, threads)
    CUDA.@sync @cuda threads=threads blocks=blocks _eval0_kernel!(f, X, ev, Int32(N), Val(ND))
    s = UInt64(seed) * 0x9e3779b97f4a7c15
    for g in 1:gens
        @cuda threads=threads blocks=blocks _de_kernel!(Xn, fn, X, f, lbt, ubt, ev, Int32(N), Int32(NP), Int32(g), s)
        X, Xn = Xn, X; f, fn = fn, f
    end
    CUDA.synchronize()
    return Array(X), Array(f)
end
