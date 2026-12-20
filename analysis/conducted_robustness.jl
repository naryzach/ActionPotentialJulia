# analysis/conducted_robustness.jl
#
# Do the sodium results of conducted.jl survive when the fiber does NOT obey the fitted equations?
# Variants: (a) the original squid-axon rate laws, (b) m^2 h activation instead of m^3 h, (c) the
# recording site close to the stimulus (wave not yet settled), (d) slow baseline drift added.
# Reports errors of peak Na current, open conductance at peak current and g_Na h_inf(rest), plus how
# often the calibrated 90 % intervals contain the truth.
#
# Run from the project root:  julia -t 8 --project=. analysis/conducted_robustness.jl [ncases]
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
include(joinpath(_ROOT, "conducted.jl")); using .ConductedAP; const CA = ConductedAP
using CSV, DataFrames, Statistics, Printf, LinearAlgebra, Random, Serialization
const DT = 0.02
for f in ("conduction_common.jl", "cable.jl", "synth_conducted.jl"); include(joinpath(_ROOT, "analysis", f)); end
const NC = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 60

# one simulated fiber of a variant, kept only if it resembles the recordings
function variant_case(rng, variant; sigma)
    for _ in 1:60
        c = draw_case(rng)
        p = c.p; rates = model_rates; mexp = 3; rec = 90; phi = c.phi
        h_inf_rest = AM.infty_h(c.rest, p)
        if variant == :squid
            p = merge(p, (shift = -8 + 10rand(rng),)); rates = squid_rates; phi = exp(rand(rng) * log(5 / 1.2) + log(1.2))
            an, bn, am, bm, ah, bh = squid_rates(c.rest, p); h_inf_rest = ah / (ah + bh)
        elseif variant == :m2h
            mexp = 2
        elseif variant == :near
            rec = 28
        end
        r = cable_ap(p; RMP=c.rest, phi=phi, T=14.0, rates=rates, mexp=mexp, rec=rec)
        maximum(r.v) < 0 && continue
        i1 = max(1, something(findfirst(>(c.rest + 1.0), r.v), 1) - 50); i2 = min(length(r.v), argmax(r.v) + 250)
        t = r.t[i1:i2]; v = r.v[i1:i2]
        vn = v .+ sigma .* randn(rng, length(v))
        variant == :drift && (vn .+= (0.4 + 0.8rand(rng)) .* sin.(2pi .* t ./ (3 + 7rand(rng)) .+ 2pi * rand(rng)))
        s = round.(vn ./ QSTEP_ADC) .* QSTEP_ADC
        f = foot_fit(t, s); f === nothing && continue
        q = conducted(t, s; m=3); q === nothing && continue
        (0.07 <= f.tau <= 0.45 && 80 <= q.max_dvdt <= 700) || continue
        k = argmin(r.iNa[i1:i2])
        return (; t=t, v=s, I_Na=-r.iNa[i1-1+k], g_open=r.gopen[i1-1+k], g_avail=c.g.g_Na * h_inf_rest, g_Na=c.g.g_Na)
    end
    nothing
end

rows = DataFrame()
for variant in (:matched, :squid, :m2h, :near, :drift)
    cache = joinpath(@__DIR__, "robust_$(variant)_$(NC).jls")
    cases = if isfile(cache)
        deserialize(cache)
    else
        out = Vector{Any}(undef, NC)
        Threads.@threads for k in 1:NC
            out[k] = variant_case(Xoshiro(hash((11, variant, k))), variant; sigma=isodd(k) ? 0.24 : 0.64)
        end
        c = filter(!isnothing, out); serialize(cache, c); c
    end
    preps = [CA.prepare(c.t, c.v) for c in cases]
    fits = CA.fit(preps, par_bounds; seed=1, combine=:evidence)
    for q in (:I_Na, :g_open, :g_avail)
        tru = [getfield(c, q) for c in cases]
        med = [getfield(f, q).median for f in fits]
        le = log.(max.(med, 1e-9) ./ tru)
        inside = [getfield(f, q).lo <= t <= getfield(f, q).hi for (f, t) in zip(fits, tru)]    # the pipeline's own intervals
        r2 = 1 - sum(abs2, le) / sum(abs2, log.(tru) .- mean(log.(tru)))
        push!(rows, (variant=String(variant), n=length(cases), quantity=String(q), R2=r2, med_err=median(abs.(le)),
                     bias=median(le), coverage=mean(inside), resid=median(f.resid_ratio for f in fits)))
    end
    @printf("%-8s done (%d fibers)\n", variant, length(cases)); flush(stdout)
end
CSV.write(joinpath(@__DIR__, "conducted_robustness.csv"), rows)
println("\nvariant   quantity   R2(log)  median|err|   bias   coverage(90%)  residual/noise")
for r in eachrow(rows)
    @printf("%-8s  %-8s  %7.2f  %10.3f  %+6.3f  %10.0f%%  %10.2f\n", r.variant, r.quantity, r.R2, r.med_err, r.bias, 100r.coverage, r.resid)
end
