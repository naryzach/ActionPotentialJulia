# analysis/foot_physics.jl
#
# What drives the foot of these APs?  The fitting model assumes an injected current pulse
# I = h((t-t0)/d)^dim with a fixed charge. But the recordings look conducted: the AP is triggered
# at a distance (trace notes: "too close to stim art") and travels to the electrode. A conducted
# AP obeys the cable equation, whose travelling-wave form is
#       C dV/dt = (a / 2 R_i theta^2) C d2V/dt2 - I_ion   =>   I_ion/C = tau V'' - V'
# During the foot I_ion ≈ 0 (Na not yet open), so V - V_rest grows EXPONENTIALLY with time
# constant tau (a property of the fibre: conduction velocity, diameter). An injected pulse /
# charging foot does not. This script tests exponential vs power-law feet on every trace.
#
#   exp:   V = c + A exp(t/tau)            (3 parameters)
#   power: V = c + A (t - t0)^p            (4 parameters — deliberately generous)
#
# Window: from the last sample below RMP+1.5 mV to the first sample above RMP+20 mV.
#
# Run from the project root:  julia --project=. analysis/foot_physics.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Printf, LinearAlgebra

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

lsq(X, y) = (β = X \ y; (β, sqrt(mean(abs2, X*β .- y))))

function foot_window(v, rmp; lo=1.5, hi=20.0)
    ihi = findfirst(x -> x - rmp >= hi, v); ihi === nothing && return nothing
    ilo = findlast(x -> x - rmp <= lo, v[1:ihi]); ilo === nothing && (ilo = 1)
    ilo:ihi
end

function fit_exp(t, y)                       # y = c + A exp(t/τ)
    best = (Inf, 0.0, 0.0, 0.0)
    for τ in exp.(range(log(0.02), log(3.0), length=240))
        X = hcat(ones(length(t)), exp.((t .- t[end]) ./ τ)); β, r = lsq(X, y)
        β[2] > 0 && r < best[1] && (best = (r, τ, β[1], β[2]))
    end
    best                                       # rms, τ, c, A
end
function fit_pow(t, y)                        # y = c + A (t - t0)^p
    best = (Inf, 0.0, 0.0, 0.0, 0.0)
    for t0 in range(t[1] - 1.2, t[1] - 0.001, length=80), p in range(1.0, 8.0, length=71)
        X = hcat(ones(length(t)), (t .- t0) .^ p); β, r = lsq(X, y)
        β[2] > 0 && r < best[1] && (best = (r, t0, p, β[1], β[2]))
    end
    best                                       # rms, t0, p, c, A
end

traces = load_all()
rows = DataFrame()
fits = []
for tr in traces
    rmp = AM.estimate_rmp(tr.v, tr.dt)
    w = foot_window(tr.v, rmp); w === nothing && continue
    t = tr.t[w]; y = tr.v[w]
    e = fit_exp(t, y); p = fit_pow(t, y)
    w30 = foot_window(tr.v, rmp; hi=30.0); e30 = fit_exp(tr.t[w30], tr.v[w30]); p30 = fit_pow(tr.t[w30], tr.v[w30])
    push!(rows, (group=tr.group, name=tr.name, dt=tr.dt, rmp=rmp, n=length(w), dur_ms=t[end]-t[1], tau_exp=e[2], rms_exp=e[1],
                 c_exp=e[3], rms_pow=p[1], p_pow=p[3], tau30=e30[2], rms_exp30=e30[1], rms_pow30=p30[1]))
    push!(fits, (tr=tr, rmp=rmp, w=w, e=e, p=p))
end
CSV.write(joinpath(@__DIR__, "foot_physics.csv"), rows)
show(stdout, MIME("text/plain"), select(rows, :group, :name, :dt, :n, :dur_ms, :tau_exp, :rms_exp, :rms_pow, :p_pow, :tau30, :rms_exp30, :rms_pow30)); println()
@printf("\nfoot window RMS error (mV): exponential median %.3f, power-law median %.3f ; exponential better or within 10%% in %d of %d traces\n",
        median(rows.rms_exp), median(rows.rms_pow), count(rows.rms_exp .<= 1.1 .* rows.rms_pow), nrow(rows))
@printf("to +30 mV:  exponential median %.3f, power-law median %.3f\n", median(rows.rms_exp30), median(rows.rms_pow30))
for g in ("WT","P","EPN")
    s = rows[rows.group .== g, :]
    @printf("  %-3s tau_foot (ms): median %.3f  [%.3f, %.3f]\n", g, median(s.tau_exp), minimum(s.tau_exp), maximum(s.tau_exp))
end

# figure: 12 traces, V(t) around the foot with both fits, and log(V - c_exp)
using Plots
sel = vcat([findall(f -> f.tr.group == g, fits)[1:4] for g in ("WT","P","EPN")]...)
ps = []
for k in sel
    f = fits[k]; tr = f.tr; w = f.w; t = tr.t[w]
    rng = max(1, first(w) - round(Int, 0.4/tr.dt)):min(length(tr.v), last(w) + round(Int, 0.15/tr.dt))
    p1 = plot(tr.t[rng], tr.v[rng], lw=2, label="data", title="$(tr.group) $(first(tr.name, 8))", titlefontsize=8, legend=false)
    plot!(p1, t, f.e[3] .+ f.e[4] .* exp.((t .- t[end]) ./ f.e[2]), lw=1.5, label="exp")
    plot!(p1, t, f.p[4] .+ f.p[5] .* (t .- f.p[2]) .^ f.p[3], lw=1.5, ls=:dash, label="power")
    d = tr.v[rng] .- f.e[3]; ok = d .> 0.2
    p2 = plot(tr.t[rng][ok], log10.(d[ok]), seriestype=:scatter, ms=1.5, legend=false, title="log10(V - c)", titlefontsize=8)
    plot!(p2, t, log10.(f.e[4] .* exp.((t .- t[end]) ./ f.e[2])), lw=1.5)
    push!(ps, p1, p2)
end
fig = plot(ps..., layout=(6, 4), size=(1400, 1500))
savefig(fig, joinpath(@__DIR__, "foot_physics.png"))
println("saved analysis/foot_physics.png")
