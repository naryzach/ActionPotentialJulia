# analysis/validate_conduction.jl
#
# Does I_ion/C = tau V'' - V' (tau from the exponential foot) recover the TRUE ionic current of a
# conducted action potential, with the data's noise, ADC step and 50 kHz sampling? And how much
# should a 30% sodium-conductance reduction move each conducted-AP quantity?
#
# Simulated cables (analysis/cable.jl) tuned to the real traces' speed (tau_foot ~0.15 ms,
# max dV/dt ~250-350 mV/ms) via a rate factor phi (temperature), processed exactly like the data,
# 30 noise realisations per case.
#
# Run from the project root:  julia -t 8 --project=. analysis/validate_conduction.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Random, Printf, LinearAlgebra
const DT = 0.02
include(joinpath(_ROOT, "analysis", "conduction_common.jl"))
include(joinpath(_ROOT, "analysis", "cable.jl"))

const QSTEP = 0.30518
phys_h = (H_1 = 0.9, H_3 = -18.0, H_4 = 45.0, H_5 = -7.0, H_6 = 110.0)
mk(g, h) = merge(par_0, (g_Na = g, g_K = 36.0, g_Leak = 0.3), h)
# (label, params, phi, rest)
bases = [("default h, gNa160, phi0.3", 160.0, NamedTuple(), 0.3), ("default h, gNa320, phi0.15", 320.0, NamedTuple(), 0.15),
         ("phys h, gNa40, phi0.15", 40.0, phys_h, 0.15)]
quant = [:tau, :I_in, :max_dvdt, :Q_in, :I_out, :amplitude, :V_at_maxdvdt]
res = DataFrame()
for (lab, g, h, phi) in bases, (cut, f) in (("100%", 1.0), ("70%", 0.7))
    r = cable_ap(mk(g * f, h); RMP=-72.0, phi=phi, T=14.0)
    if maximum(r.v) < 0; println("$lab $cut: no conducted AP"); continue; end
    i1 = max(1, findfirst(>(-71.0), r.v) - 50); i2 = min(length(r.v), findfirst(==(maximum(r.v)), r.v) + 200)
    t = r.t[i1:i2]; v = r.v[i1:i2]; it = r.iion[i1:i2]; ipk = argmax(v)
    truth = (I_in = -minimum(it[1:ipk]), I_out = maximum(it[ipk:end]))
    for (noise, m) in ((0.0, 2), (0.4, 3), (0.64, 3), (0.64, 5))
        acc = [Float64[] for _ in quant]
        for k in 1:(noise == 0 ? 1 : 30)
            rng = Xoshiro(k)
            vn = noise > 0 ? round.((v .+ noise .* randn(rng, length(v))) ./ QSTEP) .* QSTEP : v
            q = conducted(t, vn; m=m); q === nothing && continue
            for (j, s) in enumerate(quant); push!(acc[j], getfield(q, s)); end
        end
        d = Dict{Symbol,Any}(:case => lab, :gNa => cut, :noise => noise, :sg_m => m, :I_in_true => truth.I_in, :I_out_true => truth.I_out)
        for (j, s) in enumerate(quant); d[s] = mean(acc[j]); d[Symbol(s, "_sd")] = noise == 0 ? 0.0 : std(acc[j]); end
        push!(res, d; cols=:union)
    end
end
res.ratio_in = res.I_in ./ res.I_in_true; res.ratio_out = res.I_out ./ res.I_out_true
CSV.write(joinpath(@__DIR__, "validate_conduction.csv"), res)
println("=== recovery of peak currents (estimate / truth) and noise SD (relative) ===")
for r in eachrow(res[res.gNa .== "100%", :])
    @printf("%-28s noise %.2f m=%d | I_in/true %.3f (sd %.3f) | I_out/true %.2f | tau %.3f (sd %.3f) | max dV/dt %.0f (sd %.0f)\n",
            r.case, r.noise, r.sg_m, r.ratio_in, r.I_in_sd / r.I_in_true, r.ratio_out, r.tau, r.tau_sd, r.max_dvdt, r.max_dvdt_sd)
end
println("\n=== effect of a 30% g_Na reduction (ratio 70%/100%, noise 0.4, m=3) — true I_in ratio in brackets ===")
for (lab, _, _, _) in bases
    a = res[(res.case .== lab) .& (res.gNa .== "100%") .& (res.noise .== 0.4), :]
    b = res[(res.case .== lab) .& (res.gNa .== "70%") .& (res.noise .== 0.4), :]
    (isempty(a) || isempty(b)) && continue
    @printf("%-28s ", lab)
    for s in [:tau, :I_in, :max_dvdt, :Q_in, :I_out, :amplitude]; @printf("%s ×%.2f  ", s, b[1, s] / a[1, s]); end
    @printf("V_at_maxdvdt %+.1f mV  [true I_in ×%.2f]\n", b[1, :V_at_maxdvdt] - a[1, :V_at_maxdvdt], b[1, :I_in_true] / a[1, :I_in_true])
end
