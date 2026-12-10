# analysis/vclamp_synthetic.jl
#
# Can the voltage-driven regression (vclamp.jl) recover g_Na from a conducted AP when the gate
# kinetics are UNKNOWN? Synthetic cable APs with random kinetics, conductances, temperature (phi)
# and rest, cut / noised / quantised like the data, then fitted exactly as the real traces would be
# (kinetics searched by differential evolution within the model's physiological bounds).
#
# Run from the project root:  julia -t 8 --project=. analysis/vclamp_synthetic.jl [ncases] [seed]
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Printf, LinearAlgebra, Random, CUDA, Serialization
const DT = 0.02
for f in ("conduction_common.jl", "cable.jl", "synth_conducted.jl", "gpu_de_native.jl", "vclamp.jl")
    include(joinpath(_ROOT, "analysis", f))
end

const NC = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 120
const SEED = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1

cache = joinpath(@__DIR__, "synth_cases_$(NC)_$(SEED).jls")
if isfile(cache)
    cases = deserialize(cache)
else
    out = Vector{Any}(undef, NC)
    Threads.@threads for k in 1:NC
        sig = isodd(k) ? 0.24 : 0.64          # the two noise levels present in the data
        out[k] = make_case(Xoshiro(hash((SEED, k))); sigma=sig)
    end
    cases = filter(!isnothing, out)
    serialize(cache, cases)
end
println("usable synthetic cases: $(length(cases)) of $NC")

preps = [vc_prep(c.t, c.v) for c in cases]
d = VCData(preps)

r2(est, tru) = (m = isfinite.(est) .& (est .> 0) .& (tru .> 0); x = log.(tru[m]); e = log.(est[m]); 1 - sum(abs2, e .- x) / sum(abs2, x .- mean(x)))
med_err(est, tru) = (m = isfinite.(est) .& (est .> 0); median(abs.(log.(est[m] ./ tru[m]))))
bias(est, tru) = (m = isfinite.(est) .& (est .> 0); median(log.(est[m] ./ tru[m])))

truth = (g_Na = [c.g.g_Na for c in cases], g_K = [c.g.g_K for c in cases], gNa_h = [truth_gNah(c) for c in cases],
         I_Na = [c.I_in_true for c in cases])

function report(label, R)
    println("\n--- $label ---")
    for (nm, est, tru) in (("g_Na", [r.g_Na for r in R], truth.g_Na), ("g_Na*h_inf(rest)", [r.gNa_h for r in R], truth.gNa_h),
                           ("peak I_Na (vs net I_in)", [r.I_Na for r in R], truth.I_Na), ("g_K", [r.g_K for r in R], truth.g_K))
        @printf("  %-24s R2(log) %6.2f   median |log error| %.3f   median bias %+.3f\n", nm, r2(est, tru), med_err(est, tru), bias(est, tru))
    end
    @printf("  residual / expected noise: median %.2f (90th pct %.2f)\n", median([r.resid_ratio for r in R]), quantile([r.resid_ratio for r in R], 0.9))
end

# (0) upper bound: true kinetics, tau from the foot
Rtrue = map(eachindex(cases)) do j
    c = cases[j]; r = vc_cpu(vc_vec(c.p; phi=c.phi), preps[j]; nsub=2)
    (g_Na=r[2], g_K=r[3], g_L=r[4], gNa_h=r[5], I_Na=r[6], resid_ratio=r[1] / ((preps[j].n - 2VC_K) * preps[j].vy))
end
report("true kinetics (upper bound)", Rtrue)

# (1) kinetics unknown: all-GPU DE over the physiological box
t0 = time()
Rde = vc_de_native(d; NP=4000, gens=300, nsub=2, seed=SEED)
@printf("\nDE: %d traces x 4000 candidates x 300 generations in %.1f s\n", length(cases), time() - t0)
report("kinetics unknown (DE, physiological box)", Rde)

# (2) model-free peak inward current, for comparison
Rmf = [(g_Na=NaN, g_K=NaN, gNa_h=NaN, I_Na=conducted(c.t, c.v; m=5).I_in, resid_ratio=NaN) for c in cases]
@printf("\nmodel-free  tau V'' - V' (SG half-width 5):  R2(log) vs true net inward current %.3f   median |log err| %.3f\n",
        r2([r.I_Na for r in Rmf], truth.I_Na), med_err([r.I_Na for r in Rmf], truth.I_Na))
serialize(joinpath(@__DIR__, "vclamp_synth_results_$(NC)_$(SEED).jls"), (truth=truth, Rtrue=Rtrue, Rde=Rde, Rmf=Rmf,
          h=[c.h for c in cases], sigma=[c.sigma for c in cases]))

# split by the h-gate family and noise
for (lab, mask) in (("default h", [c.h == "default" for c in cases]), ("phys h", [c.h == "phys" for c in cases]),
                    ("noise 0.24", [c.sigma < 0.4 for c in cases]), ("noise 0.64", [c.sigma > 0.4 for c in cases]))
    m = findall(mask); isempty(m) && continue
    @printf("%-12s n=%3d  DE: R2 g_Na %5.2f  R2 gNa*h %5.2f  R2 I_Na %5.2f | resid %.2f\n", lab, length(m),
            r2([Rde[j].g_Na for j in m], truth.g_Na[m]), r2([Rde[j].gNa_h for j in m], truth.gNa_h[m]),
            r2([Rde[j].I_Na for j in m], truth.I_Na[m]), median([Rde[j].resid_ratio for j in m]))
end
