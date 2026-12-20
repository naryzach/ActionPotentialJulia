# analysis/conducted_residuals.jl
#
# Where does the misfit of the real recordings sit (fit RMS about 1.3x the baseline noise, against 0.8x
# for simulated fibers)? Residual (recorded - fitted voltage) / baseline noise in three windows of the
# AP: before the voltage has risen 5 % of the amplitude, from there to the peak, and after the peak;
# plus the lag-1 autocorrelation (white noise: 0) and the mean signed residual on the rise.
# Compared with simulated fibers that match the model exactly, and with simulated fibers passed through
# a first-order low-pass (te = 0.06 ms) that the model does not know about.
#
# Run from the project root:  julia -t 16 --project=. analysis/conducted_residuals.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
include(joinpath(_ROOT, "conducted.jl")); using .ConductedAP; const CA = ConductedAP
include(joinpath(_ROOT, "workflow_conducted.jl"))
using CSV, DataFrames, Statistics, Printf, LinearAlgebra, Random, Serialization, Dates
const DT = 0.02
for f in ("conduction_common.jl", "cable.jl", "synth_conducted.jl"); include(joinpath(_ROOT, "analysis", f)); end

rms(x) = sqrt(mean(abs2, x)); ac1(x) = length(x) > 3 ? cor(x[1:end-1], x[2:end]) : NaN
function structure(label, preps, fits)
    rows = map(zip(preps, fits)) do (p, f)
        d = CA.decompose(f.theta, p)
        r = (p.V .- d.Vmodel) ./ p.sigma
        ipk = argmax(p.V); A = p.V[ipk] - p.rest
        i5 = something(findfirst(>(p.rest + 0.05A), p.V), 1)
        base = 1:max(i5 - 1, 2); rise = i5:ipk; dec = (ipk+1):length(r)
        (rms_base=rms(r[base]), rms_rise=rms(r[rise]), rms_dec=rms(r[dec]), ac_base=ac1(r[base]), ac_rise=ac1(r[rise]), ac_dec=ac1(r[dec]),
         mean_rise=mean(r[rise]), mean_dec_early=mean(r[dec[1:min(15, length(dec))]]), n_rise=length(rise), total=f.resid_ratio)
    end
    df = DataFrame(rows)
    @printf("%-34s n=%2d | RMS/noise: baseline %.2f  rise %.2f  decay %.2f | lag-1 autocorr: base %+.2f  rise %+.2f  decay %+.2f | mean signed: rise %+.2f  early decay %+.2f | total %.2f\n",
            label, nrow(df), median(df.rms_base), median(df.rms_rise), median(df.rms_dec), median(skipmissing(df.ac_base)), median(skipmissing(df.ac_rise)),
            median(skipmissing(df.ac_dec)), median(df.mean_rise), median(df.mean_dec_early), median(df.total))
    df
end

# ------------------------------------------------------------------ real recordings
recs = load_recordings()
rp = [CA.prepare(r.t, r.v; name=r.name, group=r.group) for r in recs]
rf = CA.fit(rp, par_bounds; seed=1, combine=:evidence)
real = structure("real recordings (all)", rp, rf)
fine = [r.t[2] - r.t[1] < 0.01 for r in recs]
structure("  200 kHz", rp[fine], rf[fine]); structure("  50 kHz", rp[.!fine], rf[.!fine])
real.name = [p.name for p in rp]; real.dt = [p.dt_orig for p in rp]
CSV.write(joinpath(@__DIR__, "conducted_residuals_real.csv"), real)

# ------------------------------------------------------------------ simulated fibers, with and without smoothing
cases = deserialize(joinpath(@__DIR__, "calib_cases_120.jls"))[1:60]
function lowpass(v, te, dt=DT)
    te == 0 && return copy(v)
    a = exp(-dt / te); y = similar(v); y[1] = v[1]
    for i in 2:length(v); y[i] = a * y[i-1] + (1 - a) * v[i]; end
    y
end
for te in (0.0, 0.06)
    rng = Xoshiro(hash((5, te)))
    sp = map(cases) do c
        s = round.((lowpass(c.vclean, te) .+ c.sigma .* randn(rng, length(c.vclean))) ./ QSTEP_ADC) .* QSTEP_ADC
        CA.prepare(c.t, s)
    end
    sf = CA.fit(sp, par_bounds; seed=1, combine=:evidence)
    structure(@sprintf("simulated, te = %.2f ms", te), sp, sf)
end
