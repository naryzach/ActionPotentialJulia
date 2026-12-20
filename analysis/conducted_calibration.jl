# analysis/conducted_calibration.jl
#
# Which sodium quantities does ONE conducted action potential determine, and are the intervals
# reported by `--model conducted` honest? Simulated fibers with known truth (random gating,
# conductances, temperature, rest), processed by exactly the production code (conducted.jl).
#
# Run from the project root:  julia -t 8 --project=. analysis/conducted_calibration.jl [ncases]
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
include(joinpath(_ROOT, "conducted.jl")); using .ConductedAP; const CA = ConductedAP
using CSV, DataFrames, Statistics, Printf, LinearAlgebra, Random, Serialization
const DT = 0.02
for f in ("conduction_common.jl", "cable.jl", "synth_conducted.jl"); include(joinpath(_ROOT, "analysis", f)); end

const NC = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 120
cache = joinpath(@__DIR__, "calib_cases_$(NC).jls")
cases = if isfile(cache)
    deserialize(cache)
else
    out = Vector{Any}(undef, NC)
    Threads.@threads for k in 1:NC
        out[k] = make_case(Xoshiro(hash((7, k))); sigma=isodd(k) ? 0.24 : 0.64)
    end
    c = filter(!isnothing, out); serialize(cache, c); c
end
println("simulated fibers: $(length(cases))")

preps = [CA.prepare(c.t, c.v) for c in cases]
t0 = time(); fits = CA.fit(preps, par_bounds; seed=1, combine=:evidence)
@printf("posterior for %d traces in %.0f s (annealing stages %d, acceptance %.2f)\n", length(fits), time() - t0, fits[1].stages, median(f.acceptance for f in fits))
serialize(joinpath(@__DIR__, "calib_fits.jls"), fits)

truth = Dict(:I_Na => [c.I_Na_true for c in cases], :g_open => [c.g_open_true for c in cases],
             :g_avail => [c.g.g_Na * AM.infty_h(c.rest, c.p) for c in cases], :g_Na => [c.g.g_Na for c in cases],
             :h_rest => [AM.infty_h(c.rest, c.p) for c in cases], :g_K => [c.g.g_K for c in cases])
r2(e, t) = 1 - sum(abs2, e .- t) / sum(abs2, t .- mean(t))
@printf("\n%-9s %8s %10s %12s %14s %12s\n", "quantity", "R2(log)", "median|err|", "bias", "90% interval", "covers truth")
@printf("%-9s %8s %10s %12s %14s %12s\n", "", "", "(median)", "(median)", "(hi/lo)", "(want 90%)")
for q in (:I_Na, :g_open, :g_avail, :g_Na, :h_rest, :g_K)
    med = log.(max.([getfield(f, q).median for f in fits], 1e-9)); lo = [getfield(f, q).lo for f in fits]; hi = [getfield(f, q).hi for f in fits]
    t = log.(truth[q]); cov = mean((lo .<= truth[q]) .& (truth[q] .<= hi))
    @printf("%-9s %8.2f %10.3f %12.3f %14.2f %12.0f%%\n", q, r2(med, t), median(abs.(med .- t)), median(med .- t),
            median(hi ./ max.(lo, 1e-9)), 100cov)
end
tauE = [f.tau_ratio.median * p.tau / c.tau_true for (f, p, c) in zip(fits, preps, cases)]
@printf("tau        foot fit / truth: median %.3f (10-90%% %.3f-%.3f) -> fitted / truth: median %.3f (%.3f-%.3f)\n",
        median(p.tau / c.tau_true for (p, c) in zip(preps, cases)), quantile([p.tau / c.tau_true for (p, c) in zip(preps, cases)], [0.1, 0.9])...,
        median(tauE), quantile(tauE, [0.1, 0.9])...)
@printf("\nresidual RMS / noise SD: median %.2f\n", median(f.resid_ratio for f in fits))
# reproducibility: a second run with another seed should give the same medians
fits2 = CA.fit(preps, par_bounds; seed=2, combine=:evidence)
for q in (:I_Na, :g_open)
    @printf("  seed-to-seed |log difference| of %s medians: median %.3f  90th pct %.3f ; true posterior SD(log) median %.3f\n", q,
            median(abs.(log.([getfield(a, q).median / getfield(b, q).median for (a, b) in zip(fits, fits2)]))),
            quantile(abs.(log.([getfield(a, q).median / getfield(b, q).median for (a, b) in zip(fits, fits2)])), 0.9),
            median(log(getfield(a, q).hi / getfield(a, q).lo) / 3.29 for a in fits))
end
for (lab, m) in (("noise 0.24 mV", [c.sigma < 0.4 for c in cases]), ("noise 0.64 mV", [c.sigma > 0.4 for c in cases]))
    for q in (:I_Na, :g_open)
        med = [getfield(f, q).median for f in fits[m]]; t = truth[q][m]
        @printf("  %-14s %-7s median |log err| %.3f  coverage %.0f%%\n", lab, q, median(abs.(log.(med ./ t))),
                100mean([getfield(f, q).lo <= tt <= getfield(f, q).hi for (f, tt) in zip(fits[m], t)]))
    end
end
