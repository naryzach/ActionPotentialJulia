# conducted.jl — fitting a CONDUCTED action potential  (main.jl --model conducted, the default).
#
# The recordings have exponential feet: the AP arrives at the electrode by conduction. At the
# recording site of a uniform fiber a traveling wave obeys
#       C V' = tau C V'' - I_ion     =>     tau V'' - V' = I_ion / C
# with tau the time constant of the exponential foot. No stimulus model is needed. For given gate
# kinetics the gates are driven by the measured V(t) and I_ion is LINEAR in (g_Na, g_K, g_L); the
# wave equation, integrated BACKWARD in time (the stable direction), then gives a model voltage that
# is also linear in them,
#       V(t) = c0 + c1 exp((t - T)/tau) + sum_k g_k Psi_k(t),
# so each candidate set of kinetics needs one forward and one backward pass, and the conductances
# are solved by non-negative least squares on the VOLTAGE, where the noise is the recording noise.
#
# The earlier injected-pulse model (ActionPotential.jl, gpu_kernel.jl) is unchanged: --model injected.
#
# What is returned for each trace is a POSTERIOR (sequential Monte Carlo over the gate
# kinetics and tau, flat prior inside the physiological bounds), so every quantity comes with an
# interval that says how well this one action potential determines it.
module ConductedAP

using CUDA, Statistics, LinearAlgebra, Random
using ..ActionPotentialModel: estimate_rmp, E_Na_NERNST, E_K_NERNST

const DT = 0.02          # ms: all traces are block-averaged onto this grid
const K = 5              # half-width (samples) of the smoothing window used for figures
const DRIVE_M = 4        # Savitzky-Golay half-width (samples) of the voltage that drives the gates
const NPAR = 17          # log M1, M2, M6, M7, log H1, H3, H4, H5, H6, log N1, N2, N6, N7, log phi,
#                          log tau/tau_foot, log s_m, log s_n (sharpness of the two activation rates, mV)
const TAU_PRIOR_SD = 0.1  # log scale: how far tau may sit from the foot-fit value (the data refine it)
const NOUT = 13          # reduced Gram(6), h_inf(rest), min Na basis, m3h at peak current, g(3), SSE
const GMAX_NA = 600.0; const GMAX_K = 200.0; const GMAX_L = 5.0      # physiological upper bounds (as config.jl)

# ------------------------------------------------------------------ preprocessing
function harmonize(t, v)
    k = round(Int, DT / round(t[2] - t[1], digits=3)); k <= 1 && return collect(t), collect(v)
    n = length(v) ÷ k
    [mean(@view t[(i-1)*k+1:i*k]) for i in 1:n], [mean(@view v[(i-1)*k+1:i*k]) for i in 1:n]
end

# exponential foot  V = c + A exp(t/tau)  between RMP+lo and RMP+hi
function foot_fit(t, v; lo=1.5, hi=20.0)
    rmp = estimate_rmp(v, DT)
    ihi = findfirst(x -> x - rmp >= hi, v); ihi === nothing && error("no action potential found")
    ilo = something(findlast(x -> x - rmp <= lo, @view v[1:ihi]), 1)
    ihi - ilo < 5 && (ilo = max(1, ihi - 5))
    tw = t[ilo:ihi]; y = v[ilo:ihi]; n = length(y); sy = sum(y); syy = sum(abs2, y)
    best = (Inf, 0.1, rmp); xe = similar(y)
    for tau in exp.(range(log(0.02), log(3.0), length=300))
        @. xe = exp((tw - tw[end]) / tau)
        sx = sum(xe); sxx = sum(abs2, xe); sxy = dot(xe, y); den = n * sxx - sx^2
        den <= 0 && continue
        b = (n * sxy - sx * sy) / den; a = (sy - b * sx) / n
        b > 0 || continue
        r = (syy - 2a * sy - 2b * sxy + n * a^2 + 2a * b * sx + b^2 * sxx) / n
        r < best[1] && (best = (r, tau, a))
    end
    (tau=best[2], rest=best[3], rms=sqrt(max(best[1], 0)), onset=ilo, ihi=ihi)
end

function weak_weights()
    H = (K + 1) * DT; u = collect(-K:K) .* DT; s = u ./ H
    w = (1 .- s .^ 2) .^ 4
    d1 = 8 .* s .* (1 .- s .^ 2) .^ 3 ./ H
    d2 = (-8 .* (1 .- s .^ 2) .^ 3 .+ 48 .* s .^ 2 .* (1 .- s .^ 2) .^ 2) ./ H^2
    A = sum(w); a = w ./ A; d1 ./= A; d2 ./= A
    d1 ./= sum(d1 .* u)                                   # exact for linear V
    d2 .-= mean(d2); d2 ./= sum(d2 .* u .^ 2) / 2         # exact for quadratic V
    (a, d1, d2)
end

# cubic Savitzky-Golay smoothing (ends left as they are). The gates are driven by this smoothed
# voltage and the model is compared with the RAW one: driving them with the noisy voltage lets
# flexible kinetics fit the noise, which biased the current estimates low on simulated fibers.
function smooth(v, m=DRIVE_M)
    m <= 0 && return collect(Float64, v)
    c = pinv([Float64(k)^j for k in -m:m, j in 0:3])[1, :]
    [(i <= m || i > length(v) - m) ? Float64(v[i]) : dot(c, @view v[i-m:i+m]) for i in eachindex(v)]
end

# model-free peak inward current per capacitance, tau V'' - V' (Savitzky-Golay, half-width 5)
function peak_inward(v, tau, from, ipk; m=5)
    A = [Float64(k)^j for k in -m:m, j in 0:3]; P = pinv(A)
    d1c = P[2, :] ./ DT; d2c = 2 .* P[3, :] ./ DT^2
    minimum(tau * dot(d2c, @view v[i-m:i+m]) - dot(d1c, @view v[i-m:i+m])
            for i in max(from, m + 1):min(ipk + 5, length(v) - m)) |> x -> -x
end

"""
    prepare(t, v; name="", group="")

Everything the fit needs from one recording: harmonized and cropped voltage, filtered derivatives,
foot time constant, resting potential, noise level and data-quality flags.
"""
function prepare(t, v; name="", group="")
    dt_orig = round(t[2] - t[1], digits=3)
    th, vh = harmonize(t, v)
    f = foot_fit(th, vh)
    ipk = argmax(vh)
    i0 = max(1, f.onset - round(Int, 0.6 / DT)); i1 = min(length(vh), ipk + round(Int, 4.0 / DT))
    V = vh[i0:i1]; n = length(V)
    a, d1w, d2w = weak_weights()
    D1 = zeros(n); D2 = zeros(n)
    for i in K+1:n-K
        D1[i] = dot(d1w, @view V[i-K:i+K]); D2[i] = dot(d2w, @view V[i-K:i+K])
    end
    base = vh[1:max(f.onset - 1, 8)]; df = diff(base)
    sigma = max(1.4826 * median(abs.(df .- median(df))) / sqrt(2), 0.2)          # mV
    flags = String[]
    f.rest > -55 && push!(flags, "depolarised rest")
    (length(vh) - ipk) * DT < 2.0 && push!(flags, "short after peak")
    f.onset - i0 < 15 && push!(flags, "little baseline")
    (name=String(name), group=String(group), dt_orig=dt_orig, t=th[i0:i1], V=V, Vd=smooth(vh)[i0:i1], D1=D1, D2=D2, n=n, a=a,
     tau=f.tau, rest=f.rest, foot_rms=f.rms, sigma=sigma, amplitude=vh[ipk] - f.rest,
     peak_inward=peak_inward(vh, f.tau, f.onset, ipk), flags=join(flags, "; "))
end

# ------------------------------------------------------------------ one candidate on one trace
@inline _ex(x) = Base.FastMath.exp_fast(x)
# activation rate  x / (1 - exp(-x/s)): Hodgkin and Huxley's form. s -> 0 is the rectified line used by
# the injected-pulse model, s = 10 mV the squid-axon curve; s is fitted so both are covered.
@inline function _arate(x::T, s::T) where {T}
    u = x / s
    abs(u) < T(1e-3) && return s * (one(T) + u / 2)
    u < T(-40) && return zero(T)
    return x / (one(T) - _ex(-u))
end

# Least squares with 0 <= g <= upper bound for 3 columns: every combination of each coefficient being
# at zero, free, or at its bound is solved (on unit-normalized columns), and the best feasible one
# kept, so a coefficient that would exceed its bound is held there. Returns (reduction of y'y, g).
@inline function nnls3(A11::T, A12::T, A13::T, A22::T, A23::T, A33::T, b1::T, b2::T, b3::T) where {T}
    z = zero(T); o = one(T); tiny = T(1e-20)
    s1 = A11 > tiny ? sqrt(A11) : z; s2 = A22 > tiny ? sqrt(A22) : z; s3 = A33 > tiny ? sqrt(A33) : z
    c1 = s1 > z ? b1 / s1 : z; c2 = s2 > z ? b2 / s2 : z; c3 = s3 > z ? b3 / s3 : z
    r12 = (s1 > z && s2 > z) ? A12 / (s1 * s2) : z
    r13 = (s1 > z && s3 > z) ? A13 / (s1 * s3) : z
    r23 = (s2 > z && s3 > z) ? A23 / (s2 * s3) : z
    u1 = T(GMAX_NA) * s1; u2 = T(GMAX_K) * s2; u3 = T(GMAX_L) * s3
    best = z; x1 = z; x2 = z; x3 = z
    @inbounds for code in 0:26
        k1 = code % 3; k2 = (code ÷ 3) % 3; k3 = code ÷ 9                 # 0 zero, 1 free, 2 at bound
        ((k1 != 0 && s1 == z) || (k2 != 0 && s2 == z) || (k3 != 0 && s3 == z)) && continue
        v1 = k1 == 2 ? u1 : z; v2 = k2 == 2 ? u2 : z; v3 = k3 == 2 ? u3 : z
        h1 = c1 - r12 * v2 - r13 * v3; h2 = c2 - r12 * v1 - r23 * v3; h3 = c3 - r13 * v1 - r23 * v2
        nfree = (k1 == 1) + (k2 == 1) + (k3 == 1)
        ok = true
        if nfree == 1
            k1 == 1 && (v1 = h1); k2 == 1 && (v2 = h2); k3 == 1 && (v3 = h3)
        elseif nfree == 2
            r = k1 != 1 ? r23 : (k2 != 1 ? r13 : r12)
            d = o - r * r
            if d > T(2e-3)
                ha = k1 == 1 ? h1 : h2; hb = k3 == 1 ? h3 : h2
                pa = (ha - r * hb) / d; pb = (hb - r * ha) / d
                if k1 != 1
                    v2 = pa; v3 = pb
                elseif k2 != 1
                    v1 = pa; v3 = pb
                else
                    v1 = pa; v2 = pb
                end
            else
                ok = false
            end
        elseif nfree == 3
            l22 = o - r12 * r12
            if l22 > T(2e-3)
                l22 = sqrt(l22); l32 = (r23 - r13 * r12) / l22; l33 = o - r13 * r13 - l32 * l32
                if l33 > T(2e-3)
                    l33 = sqrt(l33)
                    y2 = (h2 - r12 * h1) / l22; y3 = (h3 - r13 * h1 - l32 * y2) / l33
                    v3 = y3 / l33; v2 = (y2 - l32 * v3) / l22; v1 = h1 - r12 * v2 - r13 * v3
                else
                    ok = false
                end
            else
                ok = false
            end
        end
        (ok && z <= v1 <= u1 && z <= v2 <= u2 && z <= v3 <= u3) || continue
        g = 2 * (v1 * c1 + v2 * c2 + v3 * c3) -
            (v1 * v1 + v2 * v2 + v3 * v3 + 2 * (r12 * v1 * v2 + r13 * v1 * v3 + r23 * v2 * v3))
        if g > best
            best = g; x1 = v1; x2 = v2; x3 = v3
        end
    end
    return best, (s1 > z ? x1 / s1 : z), (s2 > z ? x2 / s2 : z), (s3 > z ? x3 / s3 : z)
end

# One candidate on one trace.
#   forward pass: gates driven by the (smoothed) measured voltage, current basis functions;
#   then, twice: solve  tau u'' - u' - G(t) u = sum_k g_k phi_k - G(t) (Vd - Vr)   (u = V_model - Vr,
#   tridiagonal, stable) for the responses to each unit conductance and to the two boundary values,
#   and least squares against the RAW voltage for (u(0), u(T), g_Na, g_K, g_L). G(t) is the total
#   conductance of the previous solve (zero the first time). This puts the MODEL voltage, not the
#   noisy measured one, in the driving force (V - E); with the measured one, noise is multiplied by
#   the conductance and the fit prefers too little current.
# `buf` is scratch space, buf[i, 1:12, t]; `Vd` (drive) and `V` (target) are samples x traces, so the
# same code runs on the CPU and inside the GPU kernel. Returns the NOUT numbers described above.
@inline function candidate(p::NTuple{17,T}, Vd, V, buf, i, n, itr, tau0::T, Vr::T, nsub, dt::T) where {T}
    lM1, M2, M6, M7, lH1, H3, H4, H5, H6, lN1, N2, N6, N7, lphi, ltau, lsm, lsn = p
    M1 = _ex(lM1); H1 = _ex(lH1); N1 = _ex(lN1); phi = _ex(lphi); tau = tau0 * _ex(ltau); sm = _ex(lsm); sn = _ex(lsn)
    ENa = T(E_Na_NERNST); EK = T(E_K_NERNST)
    an = N1 * _arate(Vr - N2, sn); bn = _ex((Vr + N7) / N6)
    am = M1 * _arate(Vr - M2, sm); bm = _ex((Vr + M7) / M6)
    ah = H1 * _ex((Vr + H6) / H3); bh = one(T) / (one(T) + _ex((Vr + H4) / H5))
    ng = an / (an + bn); mg = am / (am + bm); hg = ah / (ah + bh)
    h0 = hg
    restNa = mg * mg * mg * hg * (Vr - ENa); restK = ng * ng * ng * ng * (Vr - EK)
    minNa = zero(T); m3h_pk = zero(T)                    # peak Na current and the m3h at that instant
    Vprev = Vr
    hs = dt * phi / T(nsub); inv_nsub = one(T) / T(nsub)
    @inbounds for t in 1:n                               # forward: gates and current basis functions
        Vt = Vd[t, itr]
        for k in 1:nsub
            vm = Vprev + (Vt - Vprev) * ((T(k) - T(0.5)) * inv_nsub)
            an = N1 * _arate(vm - N2, sn); bn = _ex((vm + N7) / N6)
            am = M1 * _arate(vm - M2, sm); bm = _ex((vm + M7) / M6)
            ah = H1 * _ex((vm + H6) / H3); bh = one(T) / (one(T) + _ex((vm + H4) / H5))
            s = an + bn; s > T(1e-20) && (ng = an / s + (ng - an / s) * _ex(-hs * s))
            s = am + bm; s > T(1e-20) && (mg = am / s + (mg - am / s) * _ex(-hs * s))
            s = ah + bh; s > T(1e-20) && (hg = ah / s + (hg - ah / s) * _ex(-hs * s))
        end
        Vprev = Vt
        m3h = mg * mg * mg * hg; n2 = ng * ng
        jNa = m3h * (Vt - ENa)
        if jNa < minNa; minNa = jNa; m3h_pk = m3h; end
        buf[i, 1, t] = jNa - restNa
        buf[i, 2, t] = n2 * n2 * (Vt - EK) - restK
        buf[i, 3, t] = Vt - Vr
        buf[i, 4, t] = m3h
        buf[i, 5, t] = n2 * n2
    end
    # Fourth-order (Numerov) discretization after u = exp(t/2tau) v removes the first derivative; the
    # simple central scheme is too coarse for the upstroke at 0.02 ms. With beta = exp(-dt/2tau) and
    # q = 1/(4 tau^2) + G/tau the neighbors get weights beta^-1 (1/dt^2 - q/12) and beta (...).
    beta = _ex(-dt / (2 * tau)); ibeta = one(T) / beta; id2 = one(T) / (dt * dt)
    q0 = one(T) / (4 * tau * tau); itau = one(T) / tau; w12 = one(T) / T(12); ft = itau * w12
    g1 = zero(T); g2 = zero(T); g3 = zero(T); ka = zero(T); kb = zero(T)
    R11 = zero(T); R12 = zero(T); R13 = zero(T); R22 = zero(T); R23 = zero(T); R33 = zero(T)
    @inbounds for iter in 1:3
        # tridiagonal forward sweep for 6 right-hand sides: fixed part, three unit conductances, the
        # two boundary values (slots 6-12 hold c', d0, d1, d2, d3, da, db)
        cp = zero(T); d0 = zero(T); d1 = zero(T); d2 = zero(T); d3 = zero(T); da = zero(T); db = zero(T)
        Gm = g1 * buf[i, 4, 1] + g2 * buf[i, 5, 1] + g3; Gc = g1 * buf[i, 4, 2] + g2 * buf[i, 5, 2] + g3
        fm = -Gm * (Vd[1, itr] - Vr); fc = -Gc * (Vd[2, itr] - Vr)
        for t in 2:n-1
            Gp = g1 * buf[i, 4, t+1] + g2 * buf[i, 5, t+1] + g3
            fp = -Gp * (Vd[t+1, itr] - Vr)
            lo = ibeta * (id2 - (q0 + Gm * itau) * w12); up = beta * (id2 - (q0 + Gp * itau) * w12)
            mid = -2 * id2 - 10 * (q0 + Gc * itau) * w12
            den = one(T) / (mid - lo * cp)
            fa = t == 2 ? -lo : zero(T); fb = t == n - 1 ? -up : zero(T)
            d0 = ((ibeta * fm + 10 * fc + beta * fp) * ft - lo * d0) * den
            d1 = ((ibeta * buf[i, 1, t-1] + 10 * buf[i, 1, t] + beta * buf[i, 1, t+1]) * ft - lo * d1) * den
            d2 = ((ibeta * buf[i, 2, t-1] + 10 * buf[i, 2, t] + beta * buf[i, 2, t+1]) * ft - lo * d2) * den
            d3 = ((ibeta * buf[i, 3, t-1] + 10 * buf[i, 3, t] + beta * buf[i, 3, t+1]) * ft - lo * d3) * den
            da = (fa - lo * da) * den; db = (fb - lo * db) * den
            cp = up * den
            # the last equation already holds the far boundary in its right-hand side, so no c' there
            buf[i, 6, t] = t == n - 1 ? zero(T) : cp; buf[i, 7, t] = d0; buf[i, 8, t] = d1; buf[i, 9, t] = d2; buf[i, 10, t] = d3
            buf[i, 11, t] = da; buf[i, 12, t] = db
            Gm = Gc; Gc = Gp; fm = fc; fc = fp
        end
        # back substitution (responses vanish at both ends, except the boundary solutions) and least squares
        u0 = zero(T); u1 = zero(T); u2 = zero(T); u3 = zero(T); ua = zero(T); ub = one(T)
        S11 = zero(T); S12 = zero(T); S22 = zero(T); y1 = zero(T); y2 = zero(T)
        c11 = zero(T); c12 = zero(T); c13 = zero(T); e1 = zero(T); e2 = zero(T); e3 = zero(T)
        A11 = zero(T); A12 = zero(T); A13 = zero(T); A22 = zero(T); A23 = zero(T); A33 = zero(T)
        b1 = zero(T); b2 = zero(T); b3 = zero(T)
        for t in n:-1:1
            if t == 1
                u0 = zero(T); u1 = zero(T); u2 = zero(T); u3 = zero(T); ua = one(T); ub = zero(T)
            elseif t < n
                c = buf[i, 6, t]
                u0 = buf[i, 7, t] - c * u0; u1 = buf[i, 8, t] - c * u1; u2 = buf[i, 9, t] - c * u2
                u3 = buf[i, 10, t] - c * u3; ua = buf[i, 11, t] - c * ua; ub = buf[i, 12, t] - c * ub
            end
            buf[i, 7, t] = u0; buf[i, 8, t] = u1; buf[i, 9, t] = u2; buf[i, 10, t] = u3
            buf[i, 11, t] = ua; buf[i, 12, t] = ub
            y = (V[t, itr] - Vr) - u0
            S11 += ua * ua; S12 += ua * ub; S22 += ub * ub; y1 += ua * y; y2 += ub * y
            c11 += u1 * ua; c12 += u2 * ua; c13 += u3 * ua; e1 += u1 * ub; e2 += u2 * ub; e3 += u3 * ub
            A11 += u1 * u1; A12 += u1 * u2; A13 += u1 * u3; A22 += u2 * u2; A23 += u2 * u3; A33 += u3 * u3
            b1 += u1 * y; b2 += u2 * y; b3 += u3 * y
        end
        # eliminate the two boundary values (Schur complement), then non-negative least squares for g
        det = S11 * S22 - S12 * S12
        i11 = S22 / det; i12 = -S12 / det; i22 = S11 / det
        p1 = i11 * c11 + i12 * e1; q1 = i12 * c11 + i22 * e1
        p2 = i11 * c12 + i12 * e2; q2 = i12 * c12 + i22 * e2
        p3 = i11 * c13 + i12 * e3; q3 = i12 * c13 + i22 * e3
        R11 = A11 - (p1 * c11 + q1 * e1); R12 = A12 - (p1 * c12 + q1 * e2); R13 = A13 - (p1 * c13 + q1 * e3)
        R22 = A22 - (p2 * c12 + q2 * e2); R23 = A23 - (p2 * c13 + q2 * e3); R33 = A33 - (p3 * c13 + q3 * e3)
        r1 = b1 - (p1 * y1 + q1 * y2); r2 = b2 - (p2 * y1 + q2 * y2); r3 = b3 - (p3 * y1 + q3 * y2)
        _, g1, g2, g3 = nnls3(R11, R12, R13, R22, R23, R33, r1, r2, r3)
        ra = y1 - (g1 * c11 + g2 * c12 + g3 * c13); rb = y2 - (g1 * e1 + g2 * e2 + g3 * e3)
        ka = i11 * ra + i12 * rb; kb = i12 * ra + i22 * rb
    end
    sse = zero(T)
    @inbounds for t in 1:n                               # residual of the fitted voltage (last solve)
        d = (V[t, itr] - Vr) - (buf[i, 7, t] + g1 * buf[i, 8, t] + g2 * buf[i, 9, t] + g3 * buf[i, 10, t] +
                                ka * buf[i, 11, t] + kb * buf[i, 12, t])
        sse += d * d
    end
    return (R11, R12, R13, R22, R23, R33, h0, minNa, m3h_pk, g1, g2, g3, sse)
end

# ------------------------------------------------------------------ evaluators (GPU or CPU)
function _kernel!(out, P, trace_of, Vd, V, buf, lens, taus, rests, nsub, dt, N)
    i = Int32((blockIdx().x - 1) * blockDim().x + threadIdx().x)
    if i <= N
        @inbounds begin
            itr = trace_of[i]
            p = ntuple(k -> P[k, i], Val(17))
            r = candidate(p, Vd, V, buf, i, lens[itr], itr, taus[itr], rests[itr], nsub, dt)
            for k in 1:13; out[k, i] = r[k]; end
        end
    end
    return nothing
end

mutable struct Evaluator{T,M,Vi,Vf}
    Vd::M; V::M; lens::Vi; taus::Vf; rests::Vf; nsub::Int; gpu::Bool
    buf::Any                                             # device scratch space, grown on demand
end

"""
    Evaluator(preps; gpu=CUDA.functional(), nsub=2)

`e(P, trace_of)` scores the parameter columns of `P` (17 x N), column `i` on trace `trace_of[i]`,
and returns the `NOUT x N` matrix of results.
"""
function Evaluator(preps; gpu::Bool=CUDA.functional(), nsub::Int=2)
    T = gpu ? Float32 : Float64
    nmax = maximum(p.n for p in preps); m = length(preps)
    V = zeros(T, nmax, m); Vs = zeros(T, nmax, m)
    for (j, p) in enumerate(preps); V[1:p.n, j] .= p.V; Vs[1:p.n, j] .= p.Vd; end
    to = gpu ? CuArray : identity
    Vd = to(Vs); Vraw = to(V); lens = to(Int32[p.n for p in preps]); taus = to(T[p.tau for p in preps]); rests = to(T[p.rest for p in preps])
    Evaluator{T,typeof(Vd),typeof(lens),typeof(taus)}(Vd, Vraw, lens, taus, rests, nsub, gpu, nothing)
end

function (e::Evaluator{T})(P::AbstractMatrix, trace_of::AbstractVector{Int32}) where {T}
    N = size(P, 2); nmax = size(e.V, 1)
    if e.gpu
        (e.buf === nothing || size(e.buf, 1) < N) && (e.buf = CuArray{T}(undef, N, 12, nmax))
        out = CUDA.zeros(T, NOUT, N); Pd = CuArray(T.(P)); td = CuArray(trace_of)
        _launch!(e, e.buf, out, Pd, td, N)
        return Array(out)
    end
    out = Matrix{T}(undef, NOUT, N)
    scratch = [Array{T}(undef, 1, 12, nmax) for _ in 1:Threads.maxthreadid()]
    Threads.@threads :static for i in 1:N
        itr = trace_of[i]
        p = ntuple(k -> T(P[k, i]), Val(17))
        r = candidate(p, e.Vd, e.V, scratch[Threads.threadid()], 1, e.lens[itr], itr, e.taus[itr], e.rests[itr], e.nsub, T(DT))
        @inbounds for k in 1:NOUT; out[k, i] = r[k]; end
    end
    return out
end
# function barrier: `buf` is untyped in the struct
function _launch!(e::Evaluator{T}, buf, out, Pd, td, N) where {T}
    CUDA.@sync @cuda threads=256 blocks=cld(N, 256) _kernel!(out, Pd, td, e.Vd, e.V, buf, e.lens, e.taus, e.rests,
                                                             Int32(e.nsub), T(DT), Int32(N))
end

# ------------------------------------------------------------------ search and posterior
# prior box from the model's physiological bounds (scale constants and phi are log-uniform).
# H_1 is held at 1: alpha_h = H_1 exp((V + H_6)/H_3) depends only on log H_1 + H_6/H_3, so sampling
# both would add an exactly flat direction; H_6 gets the correspondingly wider range. The potassium
# parameters N_2, N_6, N_7 also get wider ranges than config.jl's, which exclude squid-axon-like
# potassium kinetics (N_6 = -80, N_7 = 230); on such fibers that biased the SODIUM estimates.
function prior_box(b)
    lb = Float64[log(b.M_1[1]), b.M_2[1], b.M_6[1], b.M_7[1], 0.0, b.H_3[1], b.H_4[1], b.H_5[1], -50.0,
                 log(b.N_1[1]), b.N_2[1], -100.0, b.N_7[1], log(0.1), log(0.7), log(0.05), log(0.05)]
    ub = Float64[log(b.M_1[2]), b.M_2[2], b.M_6[2], b.M_7[2], 0.0, b.H_3[2], b.H_4[2], b.H_5[2], 450.0,
                 log(b.N_1[2]), -30.0, b.N_6[2], 300.0, log(20.0), log(1.4), log(15.0), log(15.0)]
    lb, ub
end

# Delayed-rectifier prior: potassium channels activate well after sodium channels. Without it a
# second family of solutions appears, with huge sodium current canceled by potassium current that
# opens just as fast (only their difference shows in the voltage). Returns the smallest ratio of the
# two activation time constants over -20, 0 and +20 mV; the prior requires at least MIN_K_DELAY.
const MIN_K_DELAY = 3.0
function k_delay(th)
    M1 = exp(th[1]); M2 = th[2]; M6 = th[3]; M7 = th[4]; N1 = exp(th[10]); N2 = th[11]; N6 = th[12]; N7 = th[13]
    sm = exp(th[16]); sn = exp(th[17])
    r = Inf
    for v in (-20.0, 0.0, 20.0)
        tm = 1 / (M1 * _arate(v - M2, sm) + exp((v + M7) / M6)); tn = 1 / (N1 * _arate(v - N2, sn) + exp((v + N7) / N6))
        r = min(r, tn / tm)
    end
    r
end

# parameter vector of a model parameter set (for tests and priors)
theta_of(p; phi=1.0, tau_ratio=1.0, s_m=0.05, s_n=0.05) = Float64[log(p.M_1), p.M_2, p.M_6, p.M_7, 0.0, p.H_3, p.H_4, p.H_5,
                                              p.H_6 + p.H_3 * log(p.H_1),
                                              log(p.N_1), p.N_2, p.N_6, p.N_7, log(phi), log(tau_ratio), log(s_m), log(s_n)]

"""
    sample_posterior(f, lb, ub; groups, particles, moves, rejuvenate, draws, thin, seed)

Sequential Monte Carlo for `groups` independent targets side by side. `f(Θ, group_of)` returns
`(nll, info)`; `info` (one column per candidate) is kept for the stored draws. Particles start uniform
in the box; the likelihood is switched on gradually (each step chosen so that the effective sample
size is half the population), with resampling and `moves` differential-evolution Metropolis steps
(ter Braak 2006; two halves, each proposing from the other) at every step. Then `rejuvenate` more
steps at the full posterior and `draws` snapshots `thin` steps apart. Unlike independent Markov
chains this does not require any one particle to travel along the long, curved ridges of the posterior.
"""
function sample_posterior(f, lb, ub; groups::Int, particles::Int, moves::Int, rejuvenate::Int, draws::Int, thin::Int,
                          seed::Int=1, ess_target::Float64=0.5, de_gens::Int=0)
    d = length(lb); N = groups * particles; half = particles ÷ 2
    rng = Xoshiro(seed); rngs = [Xoshiro(hash((seed, c))) for c in 1:64]
    X = lb .+ (ub .- lb) .* rand(rng, d, N)
    group_of = Int32[g for g in 1:groups for _ in 1:particles]
    cols(g) = (g-1)*particles+1:g*particles
    nll, info = f(X, group_of); nll = copy(nll); info = copy(info)
    best = fill(Inf, groups); bestx = zeros(d, groups); besti = zeros(eltype(info), size(info, 1), groups)
    function track!(v, P, inf2, who)
        for (m, i) in enumerate(who)
            g = group_of[i]
            if v[m] < best[g]; best[g] = v[m]; bestx[:, g] .= @view P[:, m]; besti[:, g] .= @view inf2[:, m]; end
        end
    end
    track!(nll, X, info, 1:N)
    if de_gens > 0
        # a greedy differential-evolution search first (it finds narrow best-fit regions far more
        # reliably); every other particle then starts from its result, the rest stay uniform
        Y = copy(X); yv = copy(nll); yi = copy(info); Z = similar(X)
        for gen in 1:de_gens
            Threads.@threads for c in 1:64
                r = rngs[c]
                for i in c:64:N
                    o = ((i - 1) ÷ particles) * particles
                    r1, r2, r3 = o + rand(r, 1:particles), o + rand(r, 1:particles), o + rand(r, 1:particles)
                    pb = o + rand(r, 1:particles)
                    for _ in 1:7; q = o + rand(r, 1:particles); yv[q] < yv[pb] && (pb = q); end
                    F = 0.4 + 0.5rand(r); CR = 0.5 + 0.5rand(r); jr = rand(r, 1:d); usepb = rand(r) < 0.5
                    for k in 1:d
                        x = Y[k, i]
                        if rand(r) < CR || k == jr
                            y = usepb ? x + F * (Y[k, pb] - x) + F * (Y[k, r1] - Y[k, r2]) : Y[k, r1] + F * (Y[k, r2] - Y[k, r3])
                            y < lb[k] && (y = lb[k] + rand(r) * (x - lb[k])); y > ub[k] && (y = ub[k] - rand(r) * (ub[k] - x))
                            Z[k, i] = y
                        else
                            Z[k, i] = x
                        end
                    end
                end
            end
            v, inf2 = f(Z, group_of)
            track!(v, Z, inf2, 1:N)
            for i in 1:N
                if v[i] <= yv[i]; yv[i] = v[i]; @views Y[:, i] .= Z[:, i]; @views yi[:, i] .= inf2[:, i]; end
            end
        end
        for i in 1:2:N
            X[:, i] .= @view Y[:, i]; nll[i] = yv[i]; info[:, i] .= @view yi[:, i]
        end
    end
    beta = zeros(groups); gamma = fill(2.38 / sqrt(2d), groups); span = ub .- lb
    logz = zeros(groups)                     # estimate of each group's marginal likelihood (up to a constant)
    idx = [Int[(g - 1) * particles + (h - 1) * half + j for g in 1:groups for j in 1:half] for h in 1:2]
    acc = zeros(Int, groups); tries = zeros(Int, groups); step = Ref(0)
    function move!()
        step[] += 1; jump = step[] % 10 == 0
        for h in 1:2
            set = idx[h]; other = h == 1 ? half : 0
            P = Matrix{Float64}(undef, d, length(set)); ok = fill(true, length(set))
            Threads.@threads for c in 1:64
                r = rngs[c]
                for m in c:64:length(set)
                    i = set[m]; g = (i - 1) ÷ particles; o = g * particles + other
                    gm = jump ? 1.0 : gamma[g+1] * (0.5 + rand(r))
                    r1 = o + rand(r, 1:half); r2 = o + rand(r, 1:half)
                    while r2 == r1; r2 = o + rand(r, 1:half); end
                    for k in 1:d
                        y = X[k, i] + gm * (X[k, r1] - X[k, r2]) + 1e-4 * span[k] * randn(r)
                        (y < lb[k] || y > ub[k]) && (ok[m] = false; y = X[k, i])
                        P[k, m] = y
                    end
                end
            end
            v, inf2 = f(P, group_of[set])
            track!(v, P, inf2, set)
            for (m, i) in enumerate(set)
                g = group_of[i]; jump || (tries[g] += 1)
                if ok[m] && log(rand(rng)) < beta[g] * (nll[i] - v[m])
                    nll[i] = v[m]; @views X[:, i] .= P[:, m]; @views info[:, i] .= inf2[:, m]; jump || (acc[g] += 1)
                end
            end
        end
    end
    function adapt!()
        for g in 1:groups
            tries[g] > 0 && (gamma[g] = clamp(gamma[g] * exp(2 * (acc[g] / tries[g] - 0.2)), 0.02, 1.5))
        end
        fill!(acc, 0); fill!(tries, 0)
    end
    stages = 0
    while any(beta .< 1) && stages < 400
        stages += 1
        for g in 1:groups
            beta[g] >= 1 && continue
            r = cols(g); v = nll[r]; v0 = v .- minimum(v)
            ess(db) = (w = exp.(-db .* v0); sum(w)^2 / sum(abs2, w))
            db = 1 - beta[g]
            if !(ess(db) >= particles * ess_target)
                lo = 0.0; hi = db
                for _ in 1:50; mid = (lo + hi) / 2; ess(mid) >= particles * ess_target ? (lo = mid) : (hi = mid); end
                db = max(lo, 1e-9)
            end
            logz[g] += log(mean(exp.(-db .* v0))) - db * minimum(v)
            w = exp.(-db .* v0); w ./= sum(w); cw = cumsum(w); u = rand(rng) / particles
            pick = [r[min(searchsortedfirst(cw, u + (k - 1) / particles), particles)] for k in 1:particles]
            X[:, r] = X[:, pick]; nll[r] = nll[pick]; info[:, r] = info[:, pick]
            beta[g] = min(beta[g] + db, 1.0)
        end
        for _ in 1:moves; move!(); end
        adapt!()
    end
    S = Array{Float32}(undef, size(info, 1), N, draws); Th = Array{Float32}(undef, d, N, draws)
    for it in 1:rejuvenate+draws*thin
        move!()
        it % 20 == 0 && it <= rejuvenate && adapt!()
        if it > rejuvenate && (it - rejuvenate) % thin == 0
            k = (it - rejuvenate) ÷ thin; @views S[:, :, k] .= info; @views Th[:, :, k] .= X
        end
    end
    (info=S, theta=Th, group_of=group_of, chains=particles, stages=stages, acceptance=acc ./ max.(tries, 1),
     mode=(theta=bestx, info=besti, nll=best), logz=logz)
end

# ------------------------------------------------------------------ fitting recordings
const SETTINGS_GPU = (particles=768, moves=10, rejuvenate=200, draws=10, thin=30, de_gens=150)
const SETTINGS_CPU = (particles=192, moves=8, rejuvenate=60, draws=8, thin=8, de_gens=60)
const REPLICAS = 4
# `--effort heavy`: three times the replicas and 2.7 times the particles (about 10 minutes for the 30
# recordings instead of one). Peak current and open conductance repeat to a few percent already at the
# default effort (rarely a missed mode costs a factor of 2-3 on one recording); available conductance
# is steadier with more effort (analysis/conducted_converge.jl), but on the two or three recordings whose
# posterior has several modes only about one copy in ten finds the dominant one, so those need
# `--effort thorough`: 48 copies (about 22 minutes on an RTX 5070 Ti; analysis/conducted_modes.jl).
const SETTINGS_HEAVY = (particles=2048, moves=10, rejuvenate=200, draws=10, thin=30, de_gens=300)
const REPLICAS_HEAVY = 12
const SETTINGS_THOROUGH = (particles=1536, moves=10, rejuvenate=200, draws=10, thin=30, de_gens=300)
const REPLICAS_THOROUGH = 48

# derived quantities from one result column + a draw of the conductances around their least-squares value
# (noise variance s2 = SSE/n, times the noise correlation length kappa)
function _derived(r::AbstractVector, n, kappa, rng)
    g = Float64[r[10], r[11], r[12]]
    s2 = Float64(r[13]) / n * kappa
    free = findall(>(0), g)
    if !isempty(free)
        A = Float64[r[1] r[2] r[3]; r[2] r[4] r[5]; r[3] r[5] r[6]]
        Af = Symmetric(A[free, free])
        d = sqrt.(max.(diag(Af), 1e-30)); R = Symmetric(Af ./ (d * d'))
        E = eigen(R); L = E.vectors * Diagonal(1 ./ sqrt.(max.(E.values, 1e-6)))
        z = (L * randn(rng, length(free))) ./ d .* sqrt(s2)
        for (j, k) in enumerate(free); g[k] = max(g[k] + z[j], 0.0); end
    end
    h0 = Float64(r[7]); minNa = Float64(r[8]); m3h = Float64(r[9])
    (I_Na=-g[1] * minNa, g_open=g[1] * m3h, g_Na=g[1], g_avail=g[1] * h0, h_rest=h0, g_K=g[2], g_L=g[3])
end

const QUANTITIES = (:I_Na, :g_open, :g_avail, :g_Na, :h_rest, :g_K, :g_L)
# Extra uncertainty (SD of log) added to the posterior for the three quantities an action potential
# determines, so that the 90 % intervals contain the truth about 90 % of the time on simulated fibers
# whose equations match (analysis/conducted_calibration.jl). With squid-type channel equations the
# coverage is nearer 80 % (analysis/conducted_robustness.jl). The other quantities are not determined;
# their raw posterior intervals are reported.
const FLOOR = (I_Na = 0.068, g_open = 0.118, g_avail = 0.202)
# The same calibration repeated for the other two ways of combining the posterior copies, on the same 120
# simulated fibers sampled with 48 copies of 1536 particles (analysis/conducted_combine_eval.jl, the four-copy
# subsets). Repeated for the original rule it gives (0.076, 0.120, 0.216): the three rules need the same floor,
# and the numbers above are within the sampling error of the calibration (about 0.02).
const FLOOR_MODE = (I_Na = 0.076, g_open = 0.119, g_avail = 0.215)
const FLOOR_WINDOW = FLOOR_MODE
floors_for(combine::Symbol) = combine === :mode ? FLOOR_MODE : combine === :window ? FLOOR_WINDOW : FLOOR

# ------------------------------------------------------------------ combining the posterior copies
# `fit` runs several independent copies of the sampler on every recording. Three ways to combine them:
#   :evidence  the original rule: copy i gets the weight Z_i, its estimated marginal likelihood.
#   :mode      copies whose medians of (I_Na, g_open, g_avail) lie within a factor exp(MODE_EPS) of each other
#              (chained: single linkage) found the same posterior mode. A mode's evidence is the mean of its
#              copies' Z_i (an unbiased estimate of the evidence of that mode), the modes are weighted by it,
#              and the copies of one mode are weighted equally.
#   :window    the copies whose log evidence is within WINDOW_DELTA of the best copy's count equally, the
#              others not at all.
# Why: the Z_i of one sampler run scatter by several log units even when every copy has found the same
# mode (SMC noise; SD 0.5 to 6 on the real recordings), so the original rule leans on one or two copies and the
# answer wanders with the seed. Real differences between modes (a much worse fit) are many log units.
# `:mode` removes that scatter inside a mode, but a single copy that sits a little apart from the others
# forms a mode of its own that counts as much as a mode of 47 copies (analysis/conducted_combine_real.jl).
# `:window` needs no clustering: evidence differences smaller than the copy-to-copy scatter are ignored.
# `:window` is the default (from 2026-12-19). On simulated fibers the three rules are equally accurate and calibrated; on
# the 30 recordings two independent 48-copy runs differ by more than 15 % in available conductance for 3 recordings
# under `:window`, 2 under `:mode` and 7 under `:evidence`. Analyses that quote numbers from the original rule pass
# `combine=:evidence`. Result sets written before `--combine` existed were made with `:evidence`.
const COMBINE_RULES = (:evidence, :mode, :window)
const DEFAULT_COMBINE = :window
const MODE_EPS = 0.47
const WINDOW_DELTA = 12.0

# mode label (1, 2, ...) of each copy: single linkage on the rows of `feats` (max-norm distance <= eps)
function copy_modes(feats::AbstractMatrix, eps::Real)
    R = size(feats, 1); lab = zeros(Int, R); nm = 0
    for i in 1:R
        lab[i] == 0 || continue
        nm += 1; lab[i] = nm; todo = [i]
        while !isempty(todo)
            a = pop!(todo)
            for b in 1:R
                lab[b] == 0 && maximum(abs, view(feats, a, :) .- view(feats, b, :)) <= eps && (lab[b] = nm; push!(todo, b))
            end
        end
    end
    lab
end

logmeanexp(x) = (mx = maximum(x); isfinite(mx) ? mx + log(sum(exp.(x .- mx)) / length(x)) : mx)

"""
    copy_weights(logz, feats; rule=DEFAULT_COMBINE, eps=MODE_EPS, delta=WINDOW_DELTA) -> (weights, mode label of each copy)

Weights (summing to 1) of the posterior copies of one recording; `logz[i]` is the log evidence estimate of
copy i, `feats[i, :]` its summary (log of the medians of I_Na, g_open, g_avail).
"""
function copy_weights(logz::AbstractVector, feats::AbstractMatrix; rule::Symbol=DEFAULT_COMBINE, eps::Real=MODE_EPS, delta::Real=WINDOW_DELTA)
    rule in COMBINE_RULES || error("combine must be one of $(COMBINE_RULES)")
    logz = Float64[isfinite(x) ? x : -Inf for x in logz]            # a copy whose evidence failed gets no weight
    all(==(-Inf), logz) && (logz = zeros(length(logz)))             # (all failed: nothing to go on, equal weights)
    lab = copy_modes(feats, eps)
    if rule === :evidence
        w = exp.(logz .- maximum(logz)); w ./= sum(w)
        return w, lab
    elseif rule === :window
        w = Float64.(logz .>= maximum(logz) - delta); w ./= sum(w)
        return w, lab
    end
    nm = maximum(lab)
    lz = [logmeanexp(logz[lab .== k]) for k in 1:nm]
    wm = exp.(lz .- maximum(lz)); wm ./= sum(wm)
    n = [count(==(k), lab) for k in 1:nm]
    [wm[lab[i]] / n[lab[i]] for i in eachindex(lab)], lab
end

"""
    fit(preps, bounds; gpu=CUDA.functional(), seed=1, prior=nothing, settings=nothing, combine=DEFAULT_COMBINE)

Posterior for every recording. `prior(theta_column, group)` may add a negative log prior (used by
the experiment-design analyses). `combine` (one of `COMBINE_RULES`) is the rule that weights the independent
posterior copies of a recording (see above); `keep_draws > 0` also returns every copy's own draws.
Returns one NamedTuple per trace with, for every quantity in `QUANTITIES`, the posterior median and 5/95 %
points, plus the best fit.

    I_Na    peak Na current per capacitance (uA/uF)
    g_open  peak OPEN Na conductance per capacitance reached in this AP, max(g_Na m^3 h)
    g_avail g_Na h_inf(rest);   g_Na  maximal conductance;   h_rest  h_inf at rest
"""
function fit(preps, bounds; gpu::Bool=CUDA.functional(), seed::Int=1, prior=nothing, settings=nothing, box=nothing,
             kappa=ones(length(preps)), replicas::Int=gpu ? REPLICAS : 2,
             combine::Symbol=DEFAULT_COMBINE, mode_eps::Real=MODE_EPS, window_delta::Real=WINDOW_DELTA, keep_draws::Int=0)
    s = something(settings, gpu ? SETTINGS_GPU : SETTINGS_CPU)
    lb, ub = box === nothing ? prior_box(bounds) : box
    # the posterior can have separate modes that a single run sometimes misses: run `replicas` copies of
    # every trace side by side (group (r-1)*m + j is copy r of trace j) and combine them by the rule `combine`
    m = length(preps); allpreps = repeat(preps, replicas)
    e = Evaluator(allpreps; gpu=gpu)
    # noise variance integrated out (Jeffreys prior): -log p = n/(2 kappa) log SSE; Gaussian prior on tau
    weight = [0.5 * p.n / kappa[j] for (j, p) in enumerate(preps)]
    weight = repeat(weight, replicas)
    function f(P, group_of)
        out = e(P, group_of)
        nll = Vector{Float64}(undef, size(P, 2))
        Threads.@threads for i in eachindex(nll)
            g = group_of[i]
            v = weight[g] * log(max(Float64(out[13, i]), 1e-12)) + 0.5 * (P[15, i] / TAU_PRIOR_SD)^2
            k_delay(view(P, :, i)) < MIN_K_DELAY && (v = Inf)
            prior === nothing || (v += prior(view(P, :, i), mod1(g, m)))
            nll[i] = isfinite(v) ? v : Inf
        end
        nll, out
    end
    r = sample_posterior(f, lb, ub; groups=m * replicas, seed=seed, s...)
    rng = Xoshiro(seed + 77); rng_diag = Xoshiro(seed + 99)         # separate stream: the diagnostics change no result
    rng_keep = Xoshiro(seed + 123)
    floors = floors_for(combine)
    map(eachindex(preps)) do j
        p = preps[j]
        reps = [(k - 1) * m + j for k in 1:replicas]
        # what each posterior copy found (for judging whether the copies agree and for combining them): its log
        # evidence, best fit and the medians of 200 of its draws
        replica_summary = map(reps) do g
            smp = [_derived(view(r.info, :, (g - 1) * r.chains + rand(rng_diag, 1:r.chains), rand(rng_diag, 1:s.draws)), p.n, kappa[j], rng_diag)
                   for _ in 1:200]
            (logz=r.logz[g], best_nll=r.mode.nll[g], I_Na=median(v.I_Na for v in smp), g_open=median(v.g_open for v in smp),
             g_avail=median(v.g_avail for v in smp), h_rest=median(v.h_rest for v in smp))
        end
        feats = Float64[log(max(getfield(c, q), 1e-9)) for c in replica_summary, q in (:I_Na, :g_open, :g_avail)]
        w, modes = copy_weights(r.logz[reps], feats; rule=combine, eps=mode_eps, delta=window_delta); cw = cumsum(w)
        npool = r.chains * s.draws
        picks = map(1:npool) do _                       # replica by evidence, then a particle and snapshot of it
            g = reps[min(searchsortedfirst(cw, rand(rng)), replicas)]
            ((g - 1) * r.chains + rand(rng, 1:r.chains), rand(rng, 1:s.draws))
        end
        samples = [_derived(view(r.info, :, i, k), p.n, kappa[j], rng) for (i, k) in picks]
        gbest = reps[argmin(r.mode.nll[reps])]
        summary = map(QUANTITIES) do q
            x = vec([getfield(v, q) for v in samples])
            md, lo, hi = median(x), quantile(x, 0.05), quantile(x, 0.95)
            if haskey(floors, q)
                half = 1.645 * sqrt((log(max(hi, 1e-9) / max(lo, 1e-9)) / 3.29)^2 + getfield(floors, q)^2)
                lo, hi = md * exp(-half), md * exp(half)
            end
            q => (median=md, lo=lo, hi=hi)
        end
        mm = view(r.mode.info, :, gbest)
        thetas = reduce(hcat, [view(r.theta, :, i, k) for (i, k) in picks])
        # every copy's own draws of all the derived quantities (for comparing ways of combining the copies offline)
        replica_draws = keep_draws > 0 ? map(reps) do g
            D = Matrix{Float32}(undef, length(QUANTITIES), keep_draws)
            for c in 1:keep_draws
                v = _derived(view(r.info, :, (g - 1) * r.chains + rand(rng_keep, 1:r.chains), rand(rng_keep, 1:s.draws)), p.n, kappa[j], rng_keep)
                D[:, c] = Float32[getfield(v, q) for q in QUANTITIES]
            end
            D
        end : nothing
        (; summary..., theta=r.mode.theta[:, gbest], best_g=(Float64(mm[10]), Float64(mm[11]), Float64(mm[12])),
         resid_ratio=sqrt(Float64(mm[13]) / p.n) / p.sigma, acceptance=mean(r.acceptance[reps]), stages=r.stages,
         replica_weights=w, replica_modes=modes, replica_summary=replica_summary, replica_draws=replica_draws,
         combine=combine,
         samples_I_Na=vec([v.I_Na for v in samples]), samples_g_open=vec([v.g_open for v in samples]),
         samples_g_avail=vec([v.g_avail for v in samples]),
         samples_theta=thetas,
         tau_ratio=(t_ = exp.(thetas[15, :]); (median=median(t_), lo=quantile(t_, 0.05), hi=quantile(t_, 0.95))))
    end
end

"""
    fit_chunked(preps, bounds; chunk=10, kwargs...)

`fit` on a few recordings at a time (interleaved, so every chunk mixes the genotypes), returned in the
original order. The GPU scratch space grows with recordings x replicas x particles, so the heavy
settings need chunks of about ten recordings to stay within a few GB.
"""
function fit_chunked(preps, bounds; chunk::Int=10, kwargs...)
    m = length(preps); nch = cld(m, chunk)
    out = Vector{Any}(undef, m)
    for c in 1:nch
        idx = c:nch:m
        r = fit(preps[idx], bounds; kwargs...)
        for (k, j) in enumerate(idx); out[j] = r[k]; end
    end
    out
end

# model voltage and current components of one parameter set on one trace (for figures)
function decompose(theta, p; nsub=2)
    buf = zeros(1, 12, p.n)
    r = candidate(NTuple{17,Float64}(theta), reshape(p.Vd, :, 1), reshape(p.V, :, 1), buf, 1, p.n, 1, Float64(p.tau),
                  Float64(p.rest), nsub, DT)
    g = r[10:12]; tau = p.tau * exp(theta[15])
    # boundary values by least squares on the stored responses
    X = hcat(buf[1, 11, :], buf[1, 12, :])
    fixed = buf[1, 7, :] .+ g[1] .* buf[1, 8, :] .+ g[2] .* buf[1, 9, :] .+ g[3] .* buf[1, 10, :]
    Vm = p.rest .+ fixed .+ X * (X \ (p.V .- p.rest .- fixed))
    sm(x) = [(i <= K || i > p.n - K) ? NaN : dot(p.a, @view x[i-K:i+K]) for i in 1:p.n]
    data = [(i <= K || i > p.n - K) ? NaN : tau * p.D2[i] - p.D1[i] for i in 1:p.n]
    Na = sm(g[1] .* buf[1, 1, :]); Kc = sm(g[2] .* buf[1, 2, :]); L = sm(g[3] .* buf[1, 3, :])
    (t=p.t, V=p.V, Vmodel=Vm, data=data, Na=Na, K=Kc, L=L, total=Na .+ Kc .+ L, g=g)
end

end # module
