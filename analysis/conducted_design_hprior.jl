# analysis/conducted_design_hprior.jl
#
# Follow-up to conducted_design_hold.jl. The fits of fibers held at -95 mV and below sometimes put
# g_Na too high, because the posterior lets the inactivation curve drift so that h_inf at the holding
# potential is only 0.2-0.5 (g_Na then rises to keep g_Na h_inf fixed), although every Nav channel is
# essentially fully available at -100 mV. Test a physiological prior: h_inf(-100 mV) >= H_MIN.
# Same simulated fibers as conducted_design_hold.jl, with and without the prior, and for the "natural"
# resting range too, where the prior also removes part of the g_Na - h_inf ridge.
#
# Run from the project root:  julia -t 16 --project=. analysis/conducted_design_hprior.jl [fibers] [h_min]
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
include(joinpath(_ROOT, "conducted.jl")); using .ConductedAP; const CA = ConductedAP
using CSV, DataFrames, Statistics, Printf, LinearAlgebra, Random, Serialization, Dates
const DT = 0.02
for f in ("conduction_common.jl", "cable.jl", "synth_conducted.jl"); include(joinpath(_ROOT, "analysis", f)); end

const NC = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 96
const H_MIN = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 0.9
const V_REF = -100.0
# h_inf(V) of a candidate column (H_1 is fixed at 1 in conducted.jl)
h_of(th, v) = (a = exp((v + th[9]) / th[6]); b = 1 / (1 + exp((v + th[7]) / th[8])); a / (a + b))
hard_prior(th, g) = h_of(th, V_REF) >= H_MIN ? 0.0 : Inf

rows = DataFrame()
for label in ("natural", "-92..-82", "-104..-94", "-116..-106")
    t0 = time()
    cases = deserialize(joinpath(@__DIR__, "hold_cases_$(label)_$(NC).jls"))
    preps = [CA.prepare(c.t, c.v) for c in cases]
    fits = CA.fit(preps, par_bounds; seed=1, prior=hard_prior, combine=:evidence)
    h_true = [AM.infty_h(c.rest, c.p) for c in cases]
    truth = Dict(:I_Na => [c.I_Na_true for c in cases], :g_open => [c.g_open_true for c in cases],
                 :g_avail => [c.g.g_Na * h for (c, h) in zip(cases, h_true)], :g_Na => [c.g.g_Na for c in cases], :h_rest => h_true)
    for q in (:I_Na, :g_open, :g_avail, :g_Na, :h_rest)
        med = [getfield(f, q).median for f in fits]; lo = [getfield(f, q).lo for f in fits]; hi = [getfield(f, q).hi for f in fits]
        le = log.(max.(med, 1e-9) ./ truth[q])
        push!(rows, (band=label, n=length(cases), mean_true_h=mean(h_true), quantity=String(q), med_abs_err=median(abs.(le)), p90_abs_err=quantile(abs.(le), 0.9),
                     bias=median(le), coverage=mean((lo .<= truth[q]) .& (truth[q] .<= hi)), width=median(log.(hi ./ max.(lo, 1e-9)) ./ 3.29)))
    end
    CSV.write(joinpath(@__DIR__, "conducted_design_hprior.csv"), rows)
    serialize(joinpath(@__DIR__, "conducted_design_hprior.jls"), (band=label, fits=fits))
    @printf("[%s] %-11s fitted in %.0f s\n", Dates.format(now(), "HH:MM:SS"), label, time() - t0); flush(stdout)
end

base = CSV.read(joinpath(@__DIR__, "conducted_design_hold.csv"), DataFrame)
@printf("\nprior h_inf(%.0f mV) >= %.2f   (without the prior in brackets)\n", V_REF, H_MIN)
println("band | quantity | median |log err| | 90th pct | bias | 90% interval covers truth")
for r in eachrow(rows)
    b = base[(base.band .== r.band) .& (base.quantity .== r.quantity), :]
    s = nrow(b) == 1 ? @sprintf("[%.3f %.3f %+.3f %3.0f%%]", b.med_abs_err[1], b.p90_abs_err[1], b.bias[1], 100b.coverage[1]) : ""
    @printf("%-11s (true h_inf %.2f) %-8s %7.3f %7.3f %+7.3f %5.0f%%   %s\n", r.band, r.mean_true_h, r.quantity, r.med_abs_err, r.p90_abs_err,
            r.bias, 100r.coverage, s)
end
