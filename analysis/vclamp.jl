# analysis/vclamp.jl — voltage-driven regression ("AP clamp") for CONDUCTED action potentials, on the GPU.
#
# At the recording site of a uniform fibre a travelling wave obeys   C V' = tau C V'' - I_ion,
#   so    I_ion / C = tau V'' - V'      (tau from the exponential foot).
# For given gate kinetics, I_ion is LINEAR in (g_Na, g_K, g_L): the gates are driven by the measured
# V(t) (no feedback, so no instability and no stimulus model at all) and the three conductances are
# solved by non-negative least squares. Both sides of the equation are filtered with the same
# compactly-supported window w (weak form), so derivative estimation introduces no bias:
#   smoothed V' = sum d1_k V_{i+k},  smoothed V'' = sum d2_k V_{i+k},  smoothed phi = sum a_k phi_{i+k}.
#
# `vc_core` is ordinary Julia: the GPU kernel and the CPU check run the very same code.
# Requires AM (ActionPotentialModel), CUDA, and conduction_common.jl in scope.

const VC_NAMES = (:M_1, :M_2, :M_6, :M_7, :H_1, :H_3, :H_4, :H_5, :H_6, :N_1, :N_2, :N_6, :N_7, :tau_scale, :phi)
const VC_NP = length(VC_NAMES)
const VC_ENa = AM.nernst(1, 145, 9.6)
const VC_EK = AM.nernst(1, 5.4, 143)
const VC_K = 5                                   # window half-width in samples (0.02 ms each)

function weak_weights(K, dt)
    H = (K + 1) * dt; u = collect(-K:K) .* dt; s = u ./ H
    w = (1 .- s .^ 2) .^ 4
    d1 = 8 .* s .* (1 .- s .^ 2) .^ 3 ./ H                                   # = -w'(u)
    d2 = (-8 .* (1 .- s .^ 2) .^ 3 .+ 48 .* s .^ 2 .* (1 .- s .^ 2) .^ 2) ./ H^2
    A = sum(w); a = w ./ A; d1 ./= A; d2 ./= A
    d1 ./= sum(d1 .* u)                                                       # exact for linear V
    d2 .-= mean(d2); d2 ./= sum(d2 .* u .^ 2) / 2                             # exact for quadratic V
    (a, d1, d2)
end

# crop a (harmonised, 0.02 ms) trace around the AP and precompute the filtered derivatives.
# `vy` is the variance of the weak-form target  tau V'' - V'  due to noise, measured on the
# pre-foot baseline with the SAME filters (so coloured noise and baseline wander are included).
function vc_prep(th, vh; K=VC_K, pre=0.6, post=4.0, tau=nothing, rest=nothing)
    f = foot_fit(th, vh)
    ipk = argmax(vh)
    i0 = max(1, f.i0 - round(Int, pre / DT)); i1 = min(length(vh), ipk + round(Int, post / DT))
    v = vh[i0:i1]; n = length(v)
    a, d1w, d2w = weak_weights(K, DT)
    tau_ = something(tau, f.tau)
    D1 = zeros(n); D2 = zeros(n)
    for i in K+1:n-K
        D1[i] = dot(d1w, @view v[i-K:i+K]); D2[i] = dot(d2w, @view v[i-K:i+K])
    end
    base = vh[1:max(f.i0 - 1, 8)]; df = diff(base)
    sigma = max(1.4826 * median(abs.(df .- median(df))) / sqrt(2), 0.2)
    resid = [tau_ * dot(d2w, @view vh[i-K:i+K]) - dot(d1w, @view vh[i-K:i+K]) for i in K+1:f.i0-K-1]
    vy_white = sigma^2 * (tau_^2 * sum(abs2, d2w) + sum(abs2, d1w))
    vy = length(resid) >= 15 ? max(mean(abs2, resid), 0.5vy_white) : vy_white
    (V=v, D1=D1, D2=D2, n=n, tau=tau_, Vr=something(rest, f.rest), sigma=sigma, vy=vy, vy_white=vy_white, nbase=length(resid),
     K=K, d1w=d1w, d2w=d2w, a=a, ipk=ipk - i0 + 1)
end

@inline _vsoftplus(x::T) where {T} = (v = T(20) * x; v > 0 ? (v + log1p(Base.FastMath.exp_fast(-v))) / T(20) :
                                                      log1p(Base.FastMath.exp_fast(v)) / T(20))
@inline _vexp(x) = Base.FastMath.exp_fast(x)
@inline _vdot(a::NTuple, b::NTuple) = sum(map(*, a, b))

# Non-negative, upper-bounded least squares for 3 columns by enumerating active sets, on
# unit-normalised columns (accurate in Float32). Returns (gain, g1, g2, g3) with gain the exact
# reduction of the residual sum of squares for the returned g, so SSE = y'y - gain >= 0.
# Sets whose normalised Gram matrix is nearly singular are skipped (a subset explains as much).
@inline function _nnls3(A11::T, A12::T, A13::T, A22::T, A23::T, A33::T, b1::T, b2::T, b3::T, m1::T, m2::T, m3::T) where {T}
    z = zero(T); tiny = T(1e-12)
    s1 = A11 > tiny ? sqrt(A11) : zero(T); s2 = A22 > tiny ? sqrt(A22) : zero(T); s3 = A33 > tiny ? sqrt(A33) : zero(T)
    c1 = s1 > z ? b1 / s1 : z; c2 = s2 > z ? b2 / s2 : z; c3 = s3 > z ? b3 / s3 : z
    r12 = (s1 > z && s2 > z) ? A12 / (s1 * s2) : z
    r13 = (s1 > z && s3 > z) ? A13 / (s1 * s3) : z
    r23 = (s2 > z && s3 > z) ? A23 / (s2 * s3) : z
    u1 = m1 * s1; u2 = m2 * s2; u3 = m3 * s3                    # bounds on the normalised coefficients
    best = zero(T); x1 = z; x2 = z; x3 = z
    # singles
    if c1 > z && c1 <= u1; q = c1 * c1; q > best && ((best, x1, x2, x3) = (q, c1, z, z)); end
    if c2 > z && c2 <= u2; q = c2 * c2; q > best && ((best, x1, x2, x3) = (q, z, c2, z)); end
    if c3 > z && c3 <= u3; q = c3 * c3; q > best && ((best, x1, x2, x3) = (q, z, z, c3)); end
    # pairs
    d = one(T) - r12 * r12
    if s1 > z && s2 > z && d > T(2e-3)
        p = (c1 - r12 * c2) / d; q_ = (c2 - r12 * c1) / d
        if z <= p <= u1 && z <= q_ <= u2
            g = 2 * (p * c1 + q_ * c2) - (p * p + q_ * q_ + 2 * r12 * p * q_)
            g > best && ((best, x1, x2, x3) = (g, p, q_, z))
        end
    end
    d = one(T) - r13 * r13
    if s1 > z && s3 > z && d > T(2e-3)
        p = (c1 - r13 * c3) / d; q_ = (c3 - r13 * c1) / d
        if z <= p <= u1 && z <= q_ <= u3
            g = 2 * (p * c1 + q_ * c3) - (p * p + q_ * q_ + 2 * r13 * p * q_)
            g > best && ((best, x1, x2, x3) = (g, p, z, q_))
        end
    end
    d = one(T) - r23 * r23
    if s2 > z && s3 > z && d > T(2e-3)
        p = (c2 - r23 * c3) / d; q_ = (c3 - r23 * c2) / d
        if z <= p <= u2 && z <= q_ <= u3
            g = 2 * (p * c2 + q_ * c3) - (p * p + q_ * q_ + 2 * r23 * p * q_)
            g > best && ((best, x1, x2, x3) = (g, z, p, q_))
        end
    end
    # all three: Cholesky of the normalised Gram matrix
    if s1 > z && s2 > z && s3 > z
        l22 = one(T) - r12 * r12
        if l22 > T(2e-3)
            l22 = sqrt(l22); l32 = (r23 - r13 * r12) / l22
            l33 = one(T) - r13 * r13 - l32 * l32
            if l33 > T(2e-3)
                l33 = sqrt(l33)
                y1 = c1; y2 = (c2 - r12 * y1) / l22; y3 = (c3 - r13 * y1 - l32 * y2) / l33
                v3 = y3 / l33; v2 = (y2 - l32 * v3) / l22; v1 = y1 - r12 * v2 - r13 * v3
                if z <= v1 <= u1 && z <= v2 <= u2 && z <= v3 <= u3
                    g = 2 * (v1 * c1 + v2 * c2 + v3 * c3) -
                        (v1 * v1 + v2 * v2 + v3 * v3 + 2 * (r12 * v1 * v2 + r13 * v1 * v3 + r23 * v2 * v3))
                    g > best && ((best, x1, x2, x3) = (g, v1, v2, v3))
                end
            end
        end
    end
    return best, (s1 > z ? x1 / s1 : z), (s2 > z ? x2 / s2 : z), (s3 > z ? x3 / s3 : z)
end

const _SC_NA = 0.02; const _SC_K = 0.02; const _SC_L = 0.05      # column scaling
const _GMAX_NA = 3000.0; const _GMAX_K = 1000.0; const _GMAX_L = 50.0   # physical upper bounds (mS/cm^2)

# One candidate against one trace. p = VC_NAMES values (M_1, H_1, N_1 and phi on a LOG scale).
# Returns (sse, g_Na, g_K, g_L, g_Na*h_inf(rest), peak I_Na/C, h_inf(rest))
@inline function vc_core(p::NTuple{15,T}, V, D1, D2, n, itr, tau::T, Vr::T, a::NTuple{L,T}, nsub, dt::T) where {T,L}
    lM1, M2, M6, M7, lH1, H3, H4, H5, H6, lN1, N2, N6, N7, tsc, lphi = p
    M1 = _vexp(lM1); H1 = _vexp(lH1); N1 = _vexp(lN1); phi = _vexp(lphi)
    ENa = T(VC_ENa); EK = T(VC_EK)
    K = (L - 1) >> 1
    tau_e = tau * tsc
    an = N1 * _vsoftplus(Vr - N2); bn = _vexp((Vr + N7) / N6)
    am = M1 * _vsoftplus(Vr - M2); bm = _vexp((Vr + M7) / M6)
    ah = H1 * _vexp((Vr + H6) / H3); bh = one(T) / (one(T) + _vexp((Vr + H4) / H5))
    ng = an / (an + bn); mg = am / (am + bm); hg = ah / (ah + bh)
    h0 = hg
    bNa = mg * mg * mg * hg * (Vr - ENa); bK = ng * ng * ng * ng * (Vr - EK)
    bufNa = ntuple(_ -> zero(T), Val(L)); bufK = ntuple(_ -> zero(T), Val(L)); bufL = ntuple(_ -> zero(T), Val(L))
    A11 = zero(T); A12 = zero(T); A13 = zero(T); A22 = zero(T); A23 = zero(T); A33 = zero(T)
    b1 = zero(T); b2 = zero(T); b3 = zero(T); yy = zero(T)
    minNa = zero(T)
    Vprev = Vr
    hs = dt * phi / T(nsub); inv_nsub = one(T) / T(nsub)
    @inbounds for t in 1:n
        Vt = V[t, itr]
        for k in 1:nsub
            vm = Vprev + (Vt - Vprev) * ((T(k) - T(0.5)) * inv_nsub)
            an = N1 * _vsoftplus(vm - N2); bn = _vexp((vm + N7) / N6)
            am = M1 * _vsoftplus(vm - M2); bm = _vexp((vm + M7) / M6)
            ah = H1 * _vexp((vm + H6) / H3); bh = one(T) / (one(T) + _vexp((vm + H4) / H5))
            s = an + bn; s > T(1e-20) && (ng = an / s + (ng - an / s) * _vexp(-hs * s))
            s = am + bm; s > T(1e-20) && (mg = am / s + (mg - am / s) * _vexp(-hs * s))
            s = ah + bh; s > T(1e-20) && (hg = ah / s + (hg - ah / s) * _vexp(-hs * s))
        end
        Vprev = Vt
        m3h = mg * mg * mg * hg
        n2 = ng * ng
        jNa = m3h * (Vt - ENa)
        minNa = min(minNa, jNa)
        bufNa = (T(_SC_NA) * (jNa - bNa), Base.front(bufNa)...)
        bufK = (T(_SC_K) * (n2 * n2 * (Vt - EK) - bK), Base.front(bufK)...)
        bufL = (T(_SC_L) * (Vt - Vr), Base.front(bufL)...)
        if t >= L
            c = t - K
            x1 = _vdot(a, bufNa); x2 = _vdot(a, bufK); x3 = _vdot(a, bufL)
            y = tau_e * D2[c, itr] - D1[c, itr]
            A11 += x1 * x1; A12 += x1 * x2; A13 += x1 * x3; A22 += x2 * x2; A23 += x2 * x3; A33 += x3 * x3
            b1 += x1 * y; b2 += x2 * y; b3 += x3 * y; yy += y * y
        end
    end
    gain, g1, g2, g3 = _nnls3(A11, A12, A13, A22, A23, A33, b1, b2, b3,
                              T(_GMAX_NA / _SC_NA), T(_GMAX_K / _SC_K), T(_GMAX_L / _SC_L))
    gNa = g1 * T(_SC_NA); gK = g2 * T(_SC_K); gL = g3 * T(_SC_L)
    return (max(yy - gain, zero(T)), gNa, gK, gL, gNa * h0, -gNa * minNa, h0)
end

function _vc_kernel!(out, P, tridx, pidx, V, D1, D2, lens, taus, Vrs, a, nsub, dt::T, N) where {T}
    i = Int32((blockIdx().x - 1) * blockDim().x + threadIdx().x)
    if i <= N
        @inbounds begin
            itr = tridx[i]; pc = pidx[i]
            p = ntuple(k -> P[k, pc], Val(15))
            r = vc_core(p, V, D1, D2, lens[itr], itr, taus[itr], Vrs[itr], a, nsub, dt)
            for k in 1:7; out[k, i] = r[k]; end
        end
    end
    return nothing
end

# A set of prepared traces on the device
struct VCData
    V::CuMatrix{Float32}; D1::CuMatrix{Float32}; D2::CuMatrix{Float32}
    lens::CuVector{Int32}; taus::CuVector{Float32}; Vrs::CuVector{Float32}
    a::NTuple{2VC_K+1,Float32}; preps::Vector{Any}
end
function VCData(preps::Vector)
    nmax = maximum(p.n for p in preps); ntr = length(preps)
    V = zeros(Float32, nmax, ntr); D1 = zeros(Float32, nmax, ntr); D2 = zeros(Float32, nmax, ntr)
    for (j, p) in enumerate(preps)
        V[1:p.n, j] .= p.V; D1[1:p.n, j] .= p.D1; D2[1:p.n, j] .= p.D2
    end
    a = NTuple{2VC_K+1,Float32}(Float32.(preps[1].a))
    VCData(CuArray(V), CuArray(D1), CuArray(D2), CuArray(Int32[p.n for p in preps]),
           CuArray(Float32[p.tau for p in preps]), CuArray(Float32[p.Vr for p in preps]), a, preps)
end

# P: 15 x np parameter matrix; tridx/pidx: per-thread trace and parameter-column index
function vc_eval(d::VCData, P::CuMatrix{Float32}, tridx::CuVector{Int32}, pidx::CuVector{Int32}; nsub=2, out=nothing)
    N = length(tridx)
    out === nothing && (out = CUDA.zeros(Float32, 7, N))
    threads = 256; blocks = cld(N, threads)
    CUDA.@sync @cuda threads=threads blocks=blocks _vc_kernel!(out, P, tridx, pidx, d.V, d.D1, d.D2, d.lens, d.taus, d.Vrs,
                                                                d.a, Int32(nsub), Float32(DT), Int32(N))
    out
end

# CPU (Float64) evaluation of one candidate on one prepared trace — same code path as the kernel
function vc_cpu(p::AbstractVector, pr; nsub=2)
    V = reshape(pr.V, :, 1); D1 = reshape(pr.D1, :, 1); D2 = reshape(pr.D2, :, 1)
    a = NTuple{2VC_K+1,Float64}(pr.a)
    vc_core(NTuple{15,Float64}(p), V, D1, D2, pr.n, 1, Float64(pr.tau), Float64(pr.Vr), a, nsub, DT)
end

# default search box = the prior: the fitting model's physiological bounds (scale parameters
# log-uniform), phi = temperature-like rate multiplier. tau comes from the foot fit and is NOT
# fitted (tau_scale fixed at 1): the regression cannot determine it, and because tau V'' dominates
# the noise in the target, a free tau is always pushed downward, on simulated data too.
const VC_TAUSD = 0.08            # width of the prior on tau_scale, if its bounds are opened
function vc_bounds()
    b = par_bounds
    lb = Float64[log(b.M_1[1]), b.M_2[1], b.M_6[1], b.M_7[1], log(b.H_1[1]), b.H_3[1], b.H_4[1], b.H_5[1], b.H_6[1],
                 log(b.N_1[1]), b.N_2[1], b.N_6[1], b.N_7[1], 1.0, log(0.1)]
    ub = Float64[log(b.M_1[2]), b.M_2[2], b.M_6[2], b.M_7[2], log(b.H_1[2]), b.H_3[2], b.H_4[2], b.H_5[2], b.H_6[2],
                 log(b.N_1[2]), b.N_2[2], b.N_6[2], b.N_7[2], 1.0, log(20.0)]
    lb, ub
end
vc_vec(p; tau_scale=1.0, phi=1.0) = Float64[log(p.M_1), p.M_2, p.M_6, p.M_7, log(p.H_1), p.H_3, p.H_4, p.H_5, p.H_6,
                                          log(p.N_1), p.N_2, p.N_6, p.N_7, tau_scale, log(phi)]
# negative log posterior of one candidate on one trace (flat prior on the kinetic box, Gaussian on tau)
@inline vc_nll(sse::T, tsc::T, vy::T, nsamp::T) where {T} =
    T(0.5) * (sse / vy) / T(VC_K) + T(0.5) * ((tsc - one(T)) / T(VC_TAUSD))^2

# Fitness functor for the all-GPU DE (gpu_de_native.jl): group g = trace g.
struct VCEval{A,AI,AF,L}
    V::A; D1::A; D2::A; lens::AI; taus::AF; Vrs::AF; vy::AF
    a::NTuple{L,Float32}; NP::Int32; nsub::Int32
end
const Adapt = Base.require(Base.PkgId(Base.UUID("79e6a3ab-5dfb-504d-930d-738a2a938a0e"), "Adapt"))   # a CUDA dependency
Adapt.adapt_structure(to, e::VCEval) = VCEval(Adapt.adapt(to, e.V), Adapt.adapt(to, e.D1), Adapt.adapt(to, e.D2),
    Adapt.adapt(to, e.lens), Adapt.adapt(to, e.taus), Adapt.adapt(to, e.Vrs), Adapt.adapt(to, e.vy), e.a, e.NP, e.nsub)

@inline function (e::VCEval)(i::Int32, p::NTuple{15,Float32})
    itr = (i - Int32(1)) ÷ e.NP + Int32(1)
    @inbounds begin
        n = e.lens[itr]
        r = vc_core(p, e.V, e.D1, e.D2, n, itr, e.taus[itr], e.Vrs[itr], e.a, e.nsub, Float32(DT))
        return vc_nll(r[1], p[14], e.vy[itr], Float32(n - Int32(2VC_K)))
    end
end

vc_functor(d::VCData; NP, nsub=2) = VCEval(d.V, d.D1, d.D2, d.lens, d.taus, d.Vrs,
    CuArray(Float32[p.vy for p in d.preps]), d.a, Int32(NP), Int32(nsub))

# all-GPU DE for every trace of `d` simultaneously; returns per-trace best fits
function vc_de_native(d::VCData; NP=4000, gens=200, nsub=2, seed=1, lb=vc_bounds()[1], ub=vc_bounds()[2], return_pop=false)
    ntr = length(d.preps)
    X, f = de_native(vc_functor(d; NP=NP, nsub=nsub), lb, ub; NP=NP, ngroups=ntr, gens=gens, seed=seed)
    best = [argmin(@view f[(j-1)*NP+1:j*NP]) + (j - 1) * NP for j in 1:ntr]
    P = CuArray(X[:, best]); idx = CuArray(Int32.(1:ntr))
    R = Array(vc_eval(d, P, idx, idx; nsub=nsub))
    res = map(1:ntr) do j
        p = d.preps[j]; th = Float64.(X[:, best[j]]); r = Float64.(R[:, j])
        nsamp = p.n - 2VC_K
        (theta=th, score=Float64(f[best[j]]), sse=r[1], g_Na=r[2], g_K=r[3], g_L=r[4], gNa_h=r[5], I_Na=r[6], h0=r[7],
         resid_ratio=r[1] / (nsamp * p.vy))
    end
    return_pop ? (res, X, f) : res
end

