# analysis/vclamp_shared_run.jl
#
# Do all 30 conducted APs share one set of channel kinetics? If yes, each trace's conductances are
# determined (relative to the shared kinetics) — the route to g_Na that failed with the injected-
# stimulus model. Validated first on a synthetic cohort with shared kinetics and known g's.
#
# Run from the project root:  julia -t 8 --project=. analysis/vclamp_shared_run.jl [synthetic|real]
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Printf, LinearAlgebra, Random, CUDA, Serialization
const DT = 0.02
for f in ("conduction_common.jl", "cable.jl", "synth_conducted.jl", "gpu_de_native.jl", "vclamp.jl", "vclamp_shared.jl")
    include(joinpath(_ROOT, "analysis", f))
end
const MODE = length(ARGS) >= 1 ? ARGS[1] : "synthetic"

# a cohort of conducted APs with ONE kinetic set: own conductances, rest, phi (temperature), noise
function shared_cohort(n; seed=17, phisd=0.15)
    rng = Xoshiro(seed)
    local base, phi0
    for _ in 1:60                                   # a kinetic set that conducts APs for typical g's
        base = draw_case(rng; jit=0.08)
        phi0 = exp(rand(rng) * log(0.5 / 0.2) + log(0.2))
        r = cable_ap(merge(par_0, base.kin, (g_Na = 160.0, g_K = 36.0, g_Leak = 0.3)); RMP=-72.0, phi=phi0, T=14.0)
        maximum(r.v) > 20 && break
    end
    kin = base.kin
    one_case(k) = begin
        rr = Xoshiro(hash((seed, k)))
        g = (g_Na = exp(rand(rr) * log(320 / 40) + log(40)), g_K = exp(rand(rr) * log(80 / 20) + log(20)), g_Leak = exp(rand(rr) * log(1.5 / 0.1) + log(0.1)))
        rest = -80 + 15 * rand(rr); phi = phi0 * exp(phisd * randn(rr)); sigma = isodd(k) ? 0.24 : 0.64
        p = merge(par_0, kin, g)
        r = cable_ap(p; RMP=rest, phi=phi, T=14.0)
        maximum(r.v) < 0 && return nothing
        i1 = max(1, something(findfirst(>(rest + 1.0), r.v), 1) - 50); i2 = min(length(r.v), argmax(r.v) + 250)
        t = r.t[i1:i2]; v = r.v[i1:i2]; s = round.((v .+ sigma .* randn(rr, length(v))) ./ QSTEP_ADC) .* QSTEP_ADC
        f = foot_fit(t, s); f === nothing && return nothing
        q = conducted(t, s; m=3); q === nothing && return nothing
        (0.07 <= f.tau <= 0.45 && 80 <= q.max_dvdt <= 700) || return nothing
        (; t=t, v=s, p=p, kin=kin, g=g, phi=phi, rest=rest, sigma=sigma, I_in_true=-minimum(r.iion[i1:i2][1:argmax(v)]), h=base.h)
    end
    out = Any[]
    for batch in 0:11
        res = Vector{Any}(nothing, 32)
        Threads.@threads for k in 1:32; res[k] = one_case(32batch + k); end
        append!(out, filter(!isnothing, res))
        length(out) >= n && break
    end
    out[1:min(n, end)], phi0
end

r2(est, tru) = (m = isfinite.(est) .& (est .> 0); x = log.(tru[m]); e = log.(est[m]); 1 - sum(abs2, e .- x) / sum(abs2, x .- mean(x)))
rel_r2(est, tru) = (m = isfinite.(est) .& (est .> 0); e = log.(est[m]) .- log.(tru[m]); x = log.(tru[m]); 1 - sum(abs2, e .- median(e)) / sum(abs2, x .- mean(x)))
rel_err(est, tru) = (m = isfinite.(est) .& (est .> 0); e = log.(est[m] ./ tru[m]); median(abs.(e .- median(e))))

const PHI_GRID = exp.(range(-0.8, 0.8, length=17))          # per-trace temperature factor

function best_shared(d, phis; seeds=1:3, gens=900)
    fits = [shared_de(d; NP=3000, gens=gens, seed=s, phis=phis, patience=100, tol=0.02) for s in seeds]
    fits[argmin([f.nll for f in fits])], [f.nll for f in fits]
end

function run_synthetic(seed, phisd)
    cases, phi0 = shared_cohort(30; seed=seed, phisd=phisd)
    preps = [vc_prep(c.t, c.v) for c in cases]; d = VCData(preps)
    t0 = time()
    ind = vc_de_native(d; NP=4000, gens=300, seed=1)
    phis = phisd == 0 ? [1.0] : PHI_GRID
    fit, nlls = best_shared(d, phis)
    det = shared_details(d, fit.theta; phis=phis)
    tNa = [c.g.g_Na for c in cases]; tK = [c.g.g_K for c in cases]; tI = [c.I_in_true for c in cases]
    th = shared_details(d, vc_vec(cases[1].p; phi=1.0)[1:13]; phis = phisd == 0 ? [phi0] : phi0 .* PHI_GRID)
    @printf("\n=== synthetic shared-kinetics cohort (seed %d, temperature SD %.2f, h=%s): %d traces, %.0f s ===\n", seed, phisd, cases[1].h, length(cases), time() - t0)
    @printf("  total NLL: shared fit %.1f (seeds %s) | true kinetics %.1f | independent fits %.1f\n", sum(x.nll for x in det),
            join([@sprintf("%.0f", v) for v in nlls], "/"), sum(x.nll for x in th), sum(0.5 * i.sse / p.vy / VC_K for (i, p) in zip(ind, preps)))
    @printf("  residual/noise median: shared %.2f | true kinetics %.2f | independent %.2f\n", median(x.resid_ratio for x in det),
            median(x.resid_ratio for x in th), median(x.resid_ratio for x in ind))
    for (lab, R) in (("independent fits", ind), ("SHARED kinetics", det))
        @printf("  %-17s g_Na: median rel err %.2f (R2 up to global scale %6.2f) | within 20%%: %2d/%d | I_Na R2 %.2f\n", lab,
                rel_err([x.g_Na for x in R], tNa), rel_r2([x.g_Na for x in R], tNa),
                (e = log.(max.([x.g_Na for x in R], 1e-6) ./ tNa); count(<(log(1.2)), abs.(e .- median(e)))), length(cases), r2([x.I_Na for x in R], tI))
        tA = [c.g.g_Na * AM.infty_h(c.rest, c.p) for c in cases]
        @printf("  %-17s g_Na*h_inf(rest): median rel err %.2f | I_Na vs truth: median rel err %.2f\n", lab,
                rel_err([x.gNa_h for x in R], tA), rel_err([x.I_Na for x in R], tI))
    end
end

if MODE == "synthetic"
    run_synthetic(17, 0.0); run_synthetic(23, 0.15); run_synthetic(31, 0.15); run_synthetic(47, 0.15)
else
    traces = load_all(); H = [harmonise(tr.t, tr.v, tr.dt) for tr in traces]
    preps = [vc_prep(th, vh) for (th, vh) in H]; d = VCData(preps)
    g = [tr.group for tr in traces]; fine = [tr.dt < 0.01 for tr in traces]
    t0 = time()
    ind = vc_de_native(d; NP=8000, gens=400, seed=1)
    nll_ind = sum(0.5 * i.sse / p.vy / VC_K for (i, p) in zip(ind, preps))
    @printf("independent fits: sum NLL %.1f, median residual/noise %.2f\n", nll_ind, median(i.resid_ratio for i in ind))
    results = Dict{String,Any}()
    for (lab, phis) in (("common temperature", [1.0]), ("per-trace temperature", PHI_GRID))
        fit, nlls = best_shared(d, phis)
        det = shared_details(d, fit.theta; phis=phis)
        results[lab] = (fit=fit, det=det, nlls=nlls)
        @printf("\n=== shared kinetics, %s (3 seeds: NLL %s) ===\n", lab, join([@sprintf("%.1f", v) for v in nlls], ", "))
        @printf("  sum NLL %.1f (independent %.1f, difference %.1f for %d fewer kinetic dof)\n", sum(x.nll for x in det), nll_ind,
                sum(x.nll for x in det) - nll_ind, 29 * 13)
        @printf("  residual/noise: median %.2f, 90th pct %.2f, worst %.2f ; traces > 2x noise: %d\n", median(x.resid_ratio for x in det),
                quantile([x.resid_ratio for x in det], 0.9), maximum(x.resid_ratio for x in det), count(x -> x.resid_ratio > 2, det))
        for (nm, f_) in (("g_Na (shared kinetics)", x -> x.g_Na), ("g_K", x -> x.g_K), ("peak I_Na", x -> x.I_Na))
            y = log.(max.([f_(x) for x in det], 1e-3))
            @printf("  %-22s geom.mean WT %.0f P %.0f EPN %.0f | within-group SD(log) %.2f\n", nm, (exp(mean(y[g .== k])) for k in ("WT", "P", "EPN"))...,
                    sqrt(mean([var(y[g .== k]) for k in ("WT", "P", "EPN")])))
        end
        Random.seed!(1)
        for (nm, f_) in (("g_Na", x -> x.g_Na), ("g_Na*h_inf(rest)", x -> x.gNa_h), ("peak I_Na", x -> x.I_Na))
            y = log.(max.([f_(x) for x in det], 1e-3))
            @printf("  %-18s geom.mean WT %.1f P %.1f EPN %.1f | within SD(log) %.2f |", nm, (exp(mean(y[g .== k])) for k in ("WT", "P", "EPN"))...,
                    sqrt(mean([var(y[g .== k]) for k in ("WT", "P", "EPN")])))
            for b in ("P", "EPN")
                m = (g .== "WT") .| (g .== b); xx = y[m]; gg = g[m]; obs = mean(xx[gg .== b]) - mean(xx[gg .== "WT"]); s = copy(gg); c = 0
                for _ in 1:100_000; shuffle!(s); c += abs(mean(xx[s .== b]) - mean(xx[s .== "WT"])) >= abs(obs) - 1e-12; end
                @printf("  %s/WT ×%.2f p=%.3f", b, exp(obs), c / 100_000)
            end
            println()
        end
        @printf("  corr(g_Na shared, I_Na independent) = %.2f ; corr(log phi, fine-recording) = %.2f\n",
                cor(log.([x.g_Na for x in det]), log.([x.I_Na for x in ind])), cor(log.([x.phi for x in det]), Float64.(fine)))
    end
    CSV.write(joinpath(@__DIR__, "vclamp_shared_real.csv"), DataFrame(group=g, name=[t.name for t in traces],
        g_Na_common=[x.g_Na for x in results["common temperature"].det], g_Na_temp=[x.g_Na for x in results["per-trace temperature"].det],
        phi=[x.phi for x in results["per-trace temperature"].det], resid=[x.resid_ratio for x in results["per-trace temperature"].det],
        I_Na_independent=[x.I_Na for x in ind]))
    serialize(joinpath(@__DIR__, "vclamp_shared_real.jls"), (results=results, ind=ind))
    @printf("total %.0f s\n", time() - t0)
end
