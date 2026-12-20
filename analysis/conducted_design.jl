# analysis/conducted_design.jl
#
# Experiment design: one action potential gives g_Na h_inf(V_rest) but not g_Na itself. Suppose h_inf at
# the resting potential were measured as well (e.g. a prepulse protocol on the same fiber) with some
# error: how well is g_Na then determined? Simulated fibers, the measurement entering as a prior.
#
# Run from the project root:  julia -t 8 --project=. analysis/conducted_design.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
include(joinpath(_ROOT, "conducted.jl")); using .ConductedAP; const CA = ConductedAP
using CSV, DataFrames, Statistics, Printf, Random, Serialization
const DT = 0.02
for f in ("conduction_common.jl", "cable.jl", "synth_conducted.jl"); include(joinpath(_ROOT, "analysis", f)); end

cases = deserialize(joinpath(@__DIR__, "calib_cases_120.jls"))[1:60]
preps = [CA.prepare(c.t, c.v) for c in cases]
h_true = [AM.infty_h(c.rest, c.p) for c in cases]
rest = [c.rest for c in cases]
# h_inf(V) of a candidate column (H_1 is fixed at 1 in conducted.jl)
h_of(th, v) = (a = exp((v + th[9]) / th[6]); b = 1 / (1 + exp((v + th[7]) / th[8])); a / (a + b))
rng = Xoshiro(9)
rows = DataFrame()
for sd in (Inf, 0.2, 0.1, 0.05)                       # relative error of the h_inf measurement
    meas = [h * exp(isfinite(sd) ? sd * randn(rng) : 0.0) for h in h_true]
    prior = isfinite(sd) ? (th, g) -> 0.5 * (log(max(h_of(th, rest[g]), 1e-12) / meas[g]) / sd)^2 : nothing
    fits = CA.fit(preps, par_bounds; seed=1, prior=prior, combine=:evidence)
    for q in (:g_Na, :g_avail, :I_Na)
        tru = q == :g_Na ? [c.g.g_Na for c in cases] : q == :g_avail ? [c.g.g_Na * h for (c, h) in zip(cases, h_true)] :
              [c.I_Na_true for c in cases]
        le = log.(max.([getfield(f, q).median for f in fits], 1e-9) ./ tru)
        inside = mean(getfield(f, q).lo <= t <= getfield(f, q).hi for (f, t) in zip(fits, tru))
        push!(rows, (h_error=sd, quantity=String(q), med_err=median(abs.(le)), bias=median(le), coverage=inside))
    end
    @printf("done: h_inf(rest) measured to %s\n", isfinite(sd) ? "$(round(Int, 100sd))%" : "(not measured)"); flush(stdout)
end
CSV.write(joinpath(@__DIR__, "conducted_design.csv"), rows)
println("\nerror in h_inf(rest) measurement | quantity | median |log error| | bias | 90% coverage")
for r in eachrow(rows)
    @printf("%-14s %-8s %8.3f %+7.3f %6.0f%%\n", isfinite(r.h_error) ? "$(round(Int, 100r.h_error))%" : "not measured", r.quantity,
            r.med_err, r.bias, 100r.coverage)
end
