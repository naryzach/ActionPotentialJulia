# analysis/conduction_analysis.jl
#
# Conducted-AP analysis (see foot_physics.jl: the feet are exponential, so the APs arrive by
# conduction; the drive at the electrode is axial current, not an injected pulse). For a
# travelling wave on a uniform fibre
#       C dV/dt = tau C d2V/dt2 - I_ion      =>     I_ion/C = tau V'' - V'
# so the ionic current per unit capacitance follows from the waveform and the foot time
# constant tau = a / (2 R_i C theta^2) alone — no model, no stimulus, no fibre size.
# Integrating once:  -∫I_ion/C dt = (V - V_rest) - tau V'   (net inward charge per capacitance).
#
# All traces are first put on one 0.02 ms grid (block average) and differentiated with the same
# Savitzky-Golay filter, so nothing depends on the acquisition rate.
#
# Run from the project root:  julia --project=. analysis/conduction_analysis.jl [sg_halfwidth]
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Random, Printf, LinearAlgebra

const DT = 0.02
const M  = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 3          # SG half-width (samples); window = (2M+1)*0.02 ms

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
    for i in m+1:n-m
        w = @view v[i-m:i+m]; d1[i] = dot(d1c, w); d2[i] = dot(d2c, w)
    end
    d1, d2
end
function foot_fit(t, v; lo=1.5, hi=20.0, dt=DT)
    rmp = AM.estimate_rmp(v, dt)
    ihi = findfirst(x -> x - rmp >= hi, v); ilo = findlast(x -> x - rmp <= lo, v[1:ihi]); ilo === nothing && (ilo = 1)
    w = ilo:ihi; tw = t[w]; y = v[w]; best = (Inf, 0.0, 0.0, 0.0)
    for τ in exp.(range(log(0.02), log(3.0), length=480))
        X = hcat(ones(length(tw)), exp.((tw .- tw[end]) ./ τ)); β = X \ y; r = sqrt(mean(abs2, X * β .- y))
        β[2] > 0 && r < best[1] && (best = (r, τ, β[1], β[2]))
    end
    (tau=best[2], rest=best[3], rms=best[1], i0=ilo, ihi=ihi)
end

function analyse(tr)
    th, vh = harmonise(tr.t, tr.v, tr.dt)
    f = foot_fit(th, vh)
    d1, d2 = sg(vh, M, DT)
    I = f.tau .* d2 .- d1                              # ionic current / C (mV/ms = uA/uF), + = outward
    Q = (vh .- f.rest) .- f.tau .* d1                  # net inward charge / C since rest (mV)
    ipk = argmax(vh)
    iEnd = min(length(vh) - M, ipk + round(Int, 3.0 / DT))
    up = f.i0:min(ipk + round(Int, 0.1 / DT), iEnd)    # upstroke window
    dn = ipk:iEnd                                       # repolarisation window
    valid(r) = filter(i -> isfinite(I[i]), collect(r))
    iin = valid(up)[argmin(I[valid(up)])]
    iout = valid(dn)[argmax(I[valid(dn)])]
    imx = valid(up)[argmax(d1[valid(up)])]
    amp = vh[ipk] - f.rest
    half = f.rest + amp / 2; ir = findfirst(>=(half), vh); ifl = findfirst(<=(half), @view vh[ipk:end])
    apd50 = (ir === nothing || ifl === nothing) ? NaN : (ipk + ifl - 1 - ir) * DT
    (tau=f.tau, rest=f.rest, foot_rms=f.rms, amplitude=amp, V_peak=vh[ipk], APD50=apd50,
     I_in=-I[iin], V_at_I_in=vh[iin], I_out=I[iout], V_at_I_out=vh[iout],
     Q_in=maximum(filter(isfinite, Q[f.i0:iEnd])), max_dvdt=d1[imx], V_at_maxdvdt=vh[imx],
     in_per_amp=-I[iin] / amp, dvdt_per_amp=d1[imx] / amp,
     t_pk_from_foot=(ipk - f.ihi) * DT)
end

traces = load_all()
rows = DataFrame()
for tr in traces
    r = analyse(tr)
    # tau re-estimated on the native grid for the fine traces (bias check for block averaging)
    tau_native = foot_fit(tr.t, tr.v; dt=tr.dt).tau
    push!(rows, merge((group=tr.group, name=tr.name, dt_orig=tr.dt, tau_native=tau_native), r); cols=:union)
end
CSV.write(joinpath(@__DIR__, "conduction_features_m$(M).csv"), rows)
println("=== per-trace conducted-AP quantities (SG half-width $M samples) ===")
show(stdout, MIME("text/plain"), select(rows, :group, :name, :dt_orig, :tau, :tau_native, :I_in, :max_dvdt, :I_out, :Q_in, :amplitude, :rest)); println()
fine = rows.dt_orig .< 0.01
@printf("\nblock-averaging bias check (fine traces): median tau(harmonised)/tau(native) = %.3f\n", median(rows.tau[fine] ./ rows.tau_native[fine]))

# ---------------------------------------------------------------- tests
Random.seed!(20261209); const NPERM = 100_000
g = String.(rows.group)
function perm_diff(x, gl, a, b)
    m = (gl .== a) .| (gl .== b); xx = x[m]; gg = gl[m]; obs = mean(xx[gg .== b]) - mean(xx[gg .== a]); s = copy(gg); c = 0
    for _ in 1:NPERM; shuffle!(s); c += abs(mean(xx[s .== b]) - mean(xx[s .== a])) >= abs(obs) - 1e-12; end
    obs, c / NPERM
end
function perm_anova(x, gl)
    F(xv, gv) = (gm = mean(xv); ks = unique(gv); ssb = sum(count(==(k), gv) * (mean(xv[gv .== k]) - gm)^2 for k in ks);
                 ssw = sum(sum((xv[gv .== k] .- mean(xv[gv .== k])) .^ 2) for k in ks); (ssb / 2) / max(ssw / (length(xv) - 3), eps()))
    obs = F(x, gl); s = copy(gl); c = 0
    for _ in 1:NPERM÷2; shuffle!(s); c += F(x, s) >= obs - 1e-12; end
    c / (NPERM ÷ 2)
end
ranks(x) = (p = sortperm(x); r = zeros(length(x)); r[p] = 1:length(x); r)
sp(a, b) = cor(ranks(a), ranks(b))
println("\n=== genotype tests (log scale for positive quantities); between-trace SD within genotype in log units ===")
@printf("%-14s %8s %8s %8s | %-17s | %-17s | %-7s | %s\n", "quantity", "WT", "P", "EPN", "EPN/WT (p)", "P/WT (p)", "omni p", "within SD(log)  rho_RMP  rho_fine")
logq = [:tau, :I_in, :max_dvdt, :I_out, :Q_in, :amplitude, :in_per_amp, :dvdt_per_amp, :APD50]
res = DataFrame()
for q in vcat(logq, [:V_at_I_in, :V_at_maxdvdt, :rest])
    x = Float64.(rows[!, q]); ok = isfinite.(x) .& (q in logq ? x .> 0 : trues(length(x)))
    y = q in logq ? log.(x[ok]) : x[ok]; gl = g[ok]
    dE, pE = perm_diff(y, gl, "WT", "EPN"); dP, pP = perm_diff(y, gl, "WT", "P"); po = perm_anova(y, gl)
    sdw = sqrt(mean([var(y[gl .== k]) for k in ("WT", "P", "EPN")]))
    fm(k) = q in logq ? exp(mean(y[gl .== k])) : mean(y[gl .== k])
    eff(d) = q in logq ? @sprintf("×%.2f (%.3f)", exp(d), 0.0) : @sprintf("%+.1f", d)
    es = q in logq ? @sprintf("×%.2f (%.4f)", exp(dE), pE) : @sprintf("%+.1f (%.4f)", dE, pE)
    ps = q in logq ? @sprintf("×%.2f (%.4f)", exp(dP), pP) : @sprintf("%+.1f (%.4f)", dP, pP)
    @printf("%-14s %8.3f %8.3f %8.3f | %-17s | %-17s | %-7.4f | %.2f   %+.2f   %+.2f\n", q, fm("WT"), fm("P"), fm("EPN"), es, ps, po,
            sdw, sp(y, rows.rest[ok]), sp(y, Float64.(fine[ok])))
    push!(res, (quantity=q, WT=fm("WT"), P=fm("P"), EPN=fm("EPN"), p_EPN=pE, p_P=pP, p_omni=po, sd_within=sdw))
end
CSV.write(joinpath(@__DIR__, "conduction_tests_m$(M).csv"), res)
