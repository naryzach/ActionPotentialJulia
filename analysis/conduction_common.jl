# Shared helpers for the conducted-AP analyses (included by conduction_*.jl). Requires: AM, DT,
# data_folder (config.jl) in scope, and CSV/DataFrames/Statistics/LinearAlgebra loaded.
function load_all()
    out = NamedTuple[]
    for (grp, file) in (("WT","Atratus_WT.csv"), ("P","Atratus_P.csv"), ("EPN","Atratus_EPN.csv"))
        path = joinpath(data_folder, file); nc = length(split(readlines(path)[4], ','))
        df = CSV.read(path, DataFrame; header=4, types=[Float64 for _ in 1:nc], missingstring="")
        for i in 1:(ncol(df) ÷ 2)
            t = collect(skipmissing(df[:, 2i-1])); v = collect(skipmissing(df[:, 2i]))
            push!(out, (group=grp, name=strip(names(df)[2i]), t=t, v=v, dt=round(t[2]-t[1], digits=3)))
        end
    end
    out
end
function harmonise(t, v, dt)
    k = round(Int, DT / dt); k == 1 && return t, v
    n = (length(v) ÷ k) * k
    [mean(@view t[(i-1)*k+1:i*k]) for i in 1:(n÷k)], [mean(@view v[(i-1)*k+1:i*k]) for i in 1:(n÷k)]
end
# Savitzky-Golay (cubic) first and second derivative
function sg(v, m, dt)
    A = [Float64(k)^j for k in -m:m, j in 0:3]; P = pinv(A)
    d1c = P[2, :] ./ dt; d2c = 2 .* P[3, :] ./ dt^2
    n = length(v); d1 = fill(NaN, n); d2 = fill(NaN, n)
    @inbounds for i in m+1:n-m
        a = 0.0; b = 0.0
        for k in 1:2m+1; a += d1c[k] * v[i-m-1+k]; b += d2c[k] * v[i-m-1+k]; end
        d1[i] = a; d2[i] = b
    end
    d1, d2
end
# exponential foot  V = c + A exp(t/tau)  over [RMP+lo, RMP+hi]
function foot_fit(t, v; lo=1.5, hi=20.0, dt=DT)
    rmp = AM.estimate_rmp(v, dt)
    ihi = findfirst(x -> x - rmp >= hi, v); ihi === nothing && return nothing
    ilo = findlast(x -> x - rmp <= lo, v[1:ihi]); ilo === nothing && (ilo = 1)
    ihi - ilo < 5 && (ilo = max(1, ihi - 5))
    w = ilo:ihi; tw = @view t[w]; y = v[w]; best = (Inf, 0.1, rmp, 0.0)
    xe = similar(y); n = length(y); sy = sum(y); syy = sum(abs2, y)
    for τ in exp.(range(log(0.02), log(3.0), length=240))
        @inbounds for k in 1:n; xe[k] = exp((tw[k] - tw[n]) / τ); end
        sx = sum(xe); sxx = sum(abs2, xe); sxy = dot(xe, y)
        den = n * sxx - sx^2; den <= 0 && continue
        b = (n * sxy - sx * sy) / den; a = (sy - b * sx) / n
        b > 0 || continue
        r = (syy - 2a * sy - 2b * sxy + n * a^2 + 2a * b * sx + b^2 * sxx) / n
        r < best[1] && (best = (r, τ, a, b))
    end
    (tau=best[2], rest=best[3], rms=sqrt(max(best[1], 0)), i0=ilo, ihi=ihi)
end
# conducted-AP quantities from a (harmonised) trace
function conducted(th, vh; m=3)
    f = foot_fit(th, vh); f === nothing && return nothing
    d1, d2 = sg(vh, m, DT)
    I = f.tau .* d2 .- d1                              # ionic current / C (mV/ms), + = outward
    Q = (vh .- f.rest) .- f.tau .* d1                  # net inward charge / C since rest (mV)
    n = length(vh); ipk = argmax(vh); iEnd = min(n - m, ipk + round(Int, 3.0 / DT))
    up_end = min(ipk + round(Int, 0.1 / DT), iEnd)
    iin = 0; vin = Inf; imx = 0; vmx = -Inf
    @inbounds for i in max(f.i0, m+1):up_end
        I[i] < vin && (vin = I[i]; iin = i); d1[i] > vmx && (vmx = d1[i]; imx = i)
    end
    iout = 0; vout = -Inf
    @inbounds for i in max(ipk, m+1):iEnd; I[i] > vout && (vout = I[i]; iout = i); end
    (iin == 0 || iout == 0) && return nothing
    amp = vh[ipk] - f.rest
    half = f.rest + amp / 2; ir = findfirst(>=(half), vh); ifl = findfirst(<=(half), @view vh[ipk:end])
    apd50 = (ir === nothing || ifl === nothing) ? NaN : (ipk + ifl - 1 - ir) * DT
    qmx = -Inf; @inbounds for i in max(f.i0, m+1):iEnd; Q[i] > qmx && (qmx = Q[i]); end
    (tau=f.tau, rest=f.rest, foot_rms=f.rms, amplitude=amp, V_peak=vh[ipk], APD50=apd50,
     I_in=-vin, V_at_I_in=vh[iin], I_out=vout, V_at_I_out=vh[iout], Q_in=qmx,
     max_dvdt=vmx, V_at_maxdvdt=vh[imx], in_per_amp=-vin / amp, dvdt_per_amp=vmx / amp,
     t_pk_from_foot=(ipk - f.ihi) * DT)
end
