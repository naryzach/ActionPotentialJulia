# analysis/conducted_design_hold.jl
#
# Experiment design, second option: hold the fiber at a more negative potential before the action
# potential. One AP determines g_Na h_inf(V_rest), and h_inf -> 1 as the fiber is hyperpolarized, so an
# AP from a well hyperpolarized fiber should give g_Na itself, with no prepulse protocol. Test: the same
# simulated fibers (same channels and conductances) with the resting potential drawn from four ranges,
# processed by the production code (conducted.jl). The natural range is the one the recordings sit in.
#
# Run from the project root:  julia -t 16 --project=. analysis/conducted_design_hold.jl [fibres_per_range]
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
include(joinpath(_ROOT, "conducted.jl")); using .ConductedAP; const CA = ConductedAP
using CSV, DataFrames, Statistics, Printf, LinearAlgebra, Random, Serialization, Dates
const DT = 0.02
for f in ("conduction_common.jl", "cable.jl", "synth_conducted.jl"); include(joinpath(_ROOT, "analysis", f)); end

const NC = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 96
const BANDS = [("natural", (-80.0, -65.0)), ("-92..-82", (-92.0, -82.0)), ("-104..-94", (-104.0, -94.0)), ("-116..-106", (-116.0, -106.0))]

function cases_for(label, range)
    cache = joinpath(@__DIR__, "hold_cases_$(label)_$(NC).jls")
    isfile(cache) && return deserialize(cache)
    out = Vector{Any}(undef, NC)
    Threads.@threads for k in 1:NC
        out[k] = make_case(Xoshiro(hash((17, k))); sigma=isodd(k) ? 0.24 : 0.64, rest_range=range)
    end
    c = filter(!isnothing, out); serialize(cache, c); c
end

rows = DataFrame(); store = Dict{String,Any}()
for (label, range) in BANDS
    t0 = time()
    cases = cases_for(label, range)
    @printf("[%s] %-11s %d of %d simulated fibers accepted (%.0f s)\n", Dates.format(now(), "HH:MM:SS"), label, length(cases), NC, time() - t0)
    preps = [CA.prepare(c.t, c.v) for c in cases]
    fits = CA.fit(preps, par_bounds; seed=1, combine=:evidence)
    h_true = [AM.infty_h(c.rest, c.p) for c in cases]
    truth = Dict(:I_Na => [c.I_Na_true for c in cases], :g_open => [c.g_open_true for c in cases],
                 :g_avail => [c.g.g_Na * h for (c, h) in zip(cases, h_true)], :g_Na => [c.g.g_Na for c in cases], :h_rest => h_true)
    store[label] = (cases=[(rest=c.rest, g_Na=c.g.g_Na, h=h) for (c, h) in zip(cases, h_true)], fits=fits)
    for q in (:I_Na, :g_open, :g_avail, :g_Na, :h_rest)
        med = [getfield(f, q).median for f in fits]; lo = [getfield(f, q).lo for f in fits]; hi = [getfield(f, q).hi for f in fits]
        le = log.(max.(med, 1e-9) ./ truth[q])
        push!(rows, (band=label, n=length(cases), mean_true_h=mean(h_true), quantity=String(q), med_abs_err=median(abs.(le)), p90_abs_err=quantile(abs.(le), 0.9),
                     bias=median(le), coverage=mean((lo .<= truth[q]) .& (truth[q] .<= hi)), width=median(log.(hi ./ max.(lo, 1e-9)) ./ 3.29)))
    end
    CSV.write(joinpath(@__DIR__, "conducted_design_hold.csv"), rows)
    serialize(joinpath(@__DIR__, "conducted_design_hold.jls"), store)
    @printf("[%s] %-11s fitted in %.0f s\n", Dates.format(now(), "HH:MM:SS"), label, time() - t0); flush(stdout)
end

println("\nHolding potential of the fiber before the AP  |  quantity  |  median |log err|  90th pct  bias  | 90% interval covers truth  | posterior SD(log)")
for r in eachrow(rows)
    @printf("%-11s (n=%3d, true h_inf %.2f)  %-8s %7.3f %7.3f %+7.3f  %5.0f%%  %6.3f\n", r.band, r.n, r.mean_true_h, r.quantity, r.med_abs_err,
            r.p90_abs_err, r.bias, 100r.coverage, r.width)
end
