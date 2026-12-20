# analysis/conducted_filter.jl
#
# The real fits leave a residual of about 1.3 times the baseline noise (simulated fibers: 0.8). One
# physical candidate is smoothing in the recording chain: a sharp microelectrode and the amplifier and
# anti-alias filters form a low-pass filter between the membrane and the digitized trace, and it would
# be a different one in the 50 kHz and 200 kHz batches. The foot cannot show it (a first-order filter
# leaves an exponentially growing foot exponential), but the upstroke would be blunted.
# Test: the simulated fibers of the calibration, passed through a first-order low-pass of time
# constant te before noise and quantization, then processed by the production code. How much does it
# bias the sodium estimates, and does it raise the residual to the level seen in the data?
#
# Run from the project root:  julia -t 16 --project=. analysis/conducted_filter.jl [fibers]
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
include(joinpath(_ROOT, "conducted.jl")); using .ConductedAP; const CA = ConductedAP
using CSV, DataFrames, Statistics, Printf, LinearAlgebra, Random, Serialization, Dates
const DT = 0.02
for f in ("conduction_common.jl", "cable.jl", "synth_conducted.jl"); include(joinpath(_ROOT, "analysis", f)); end

const NC = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 120
const TE = [0.0, 0.03, 0.06, 0.12, 0.25]                       # ms
cases = deserialize(joinpath(@__DIR__, "calib_cases_120.jls"))[1:min(NC, 120)]

# causal first-order low-pass of the clean voltage, starting from its baseline value
function lowpass(v, te, dt=DT)
    te == 0 && return copy(v)
    a = exp(-dt / te); y = similar(v); y[1] = v[1]
    for i in 2:length(v); y[i] = a * y[i-1] + (1 - a) * v[i]; end
    y
end

rows = DataFrame()
for te in TE
    rng = Xoshiro(hash((3, te)))
    preps = map(cases) do c
        v = lowpass(c.vclean, te)
        s = round.((v .+ c.sigma .* randn(rng, length(v))) ./ QSTEP_ADC) .* QSTEP_ADC
        CA.prepare(c.t, s)
    end
    t0 = time(); fits = CA.fit(preps, par_bounds; seed=1, combine=:evidence)
    truth = Dict(:I_Na => [c.I_Na_true for c in cases], :g_open => [c.g_open_true for c in cases],
                 :g_avail => [c.g.g_Na * AM.infty_h(c.rest, c.p) for c in cases])
    for q in (:I_Na, :g_open, :g_avail)
        med = [getfield(f, q).median for f in fits]; lo = [getfield(f, q).lo for f in fits]; hi = [getfield(f, q).hi for f in fits]
        le = log.(max.(med, 1e-9) ./ truth[q])
        push!(rows, (te=te, quantity=String(q), n=length(cases), med_abs_err=median(abs.(le)), bias=median(le),
                     coverage=mean((lo .<= truth[q]) .& (truth[q] .<= hi)), resid_over_noise=median(f.resid_ratio for f in fits),
                     tau_fit_over_foot=median(f.tau_ratio.median for f in fits)))
    end
    @printf("[%s] te = %.2f ms done in %.0f s\n", Dates.format(now(), "HH:MM:SS"), te, time() - t0); flush(stdout)
    CSV.write(joinpath(@__DIR__, "conducted_filter.csv"), rows)
end

println("\nrecording-chain time constant te | quantity | median |log err| | bias | 90% interval covers truth | residual / noise | tau fit / foot tau")
for r in eachrow(rows)
    @printf("te = %.2f ms  %-8s %7.3f %+7.3f %5.0f%%   %5.2f   %5.2f\n", r.te, r.quantity, r.med_abs_err, r.bias, 100r.coverage,
            r.resid_over_noise, r.tau_fit_over_foot)
end
