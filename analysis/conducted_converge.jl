# analysis/conducted_converge.jl
#
# Do the seed-to-seed disagreements on the real recordings (mostly g_Na h_inf(rest), occasionally the
# open conductance) come from too little sampling effort? Fit all 30 recordings several times with the
# pipeline's settings and several times with far more effort (3x the replicas, 2.7x the particles,
# twice the DE search), then compare how much the answers vary between seeds.
#
# Run from the project root (about 40-60 minutes on a 16 GB GPU):
#   julia -t 16 --project=. analysis/conducted_converge.jl            # all of it
#   julia -t 16 --project=. analysis/conducted_converge.jl quick      # 1 seed each, 1/3 effort: a smoke test
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
include(joinpath(_ROOT, "conducted.jl")); include(joinpath(_ROOT, "workflow_conducted.jl"))
using Statistics, Printf, Serialization, Dates

quick = "quick" in ARGS
preps = [ConductedAP.prepare(r.t, r.v; name=r.name, group=r.group) for r in load_recordings()]
m = length(preps)

# the three effort levels: the pipeline's, and a heavy one (run in chunks of 10 recordings so the
# GPU scratch space stays at a few GB)
const DEFAULT = (label="default", replicas=ConductedAP.REPLICAS, settings=ConductedAP.SETTINGS_GPU, seeds=quick ? [11] : [11, 12, 13])
const HEAVY = (label="heavy", replicas=quick ? 6 : 12,
               settings=(particles=quick ? 1024 : 2048, moves=10, rejuvenate=200, draws=10, thin=30, de_gens=quick ? 150 : 300),
               seeds=quick ? [21] : [21, 22, 23])

function run_all(cfg, seed)
    t0 = time(); out = Vector{Any}(undef, m)
    chunks = [c:3:m for c in 1:3]                       # interleaved, so every chunk mixes the genotypes
    for ch in chunks
        r = ConductedAP.fit(preps[ch], par_bounds; seed=seed, settings=cfg.settings, replicas=cfg.replicas, combine=:evidence)
        for (k, j) in enumerate(ch); out[j] = r[k]; end
    end
    @printf("[%s] %-8s seed %d  %.0f s\n", Dates.format(now(), "HH:MM:SS"), cfg.label, seed, time() - t0); flush(stdout)
    out
end

results = Dict{Tuple{String,Int},Any}()
for cfg in (DEFAULT, HEAVY), s in cfg.seeds
    results[(cfg.label, s)] = run_all(cfg, s)
    serialize(joinpath(_ROOT, "analysis", quick ? "conducted_converge_quick.jls" : "conducted_converge.jls"),
              (names=[p.name for p in preps], groups=[p.group for p in preps], dt=[p.dt_orig for p in preps],
               results=Dict(k => [(I_Na=f.I_Na, g_open=f.g_open, g_avail=f.g_avail, g_Na=f.g_Na, h_rest=f.h_rest,
                                   resid=f.resid_ratio, weights=f.replica_weights, tau=f.tau_ratio) for f in v] for (k, v) in results)))
end

# ------------------------------------------------------------------ comparison
med(r, j, q) = getfield(r[j], q).median
function spread(label, q)                               # per recording: largest |log ratio| between any two seeds
    runs = [results[(label, s)] for s in (label == "default" ? DEFAULT.seeds : HEAVY.seeds)]
    [maximum(abs(log(med(a, j, q) / med(b, j, q))) for a in runs for b in runs) for j in 1:m]
end
println("\nLargest disagreement between seeds, per recording (|log ratio| of the posterior median; 0.10 = 10 %)")
@printf("%-8s %-8s | %7s %7s %7s %7s\n", "quantity", "effort", "median", "90th", "max", "n>0.15")
for q in (:I_Na, :g_open, :g_avail)
    for label in ("default", "heavy")
        d = spread(label, q)
        @printf("%-8s %-8s | %7.3f %7.3f %7.3f %7d\n", q, label, median(d), quantile(d, 0.9), maximum(d), count(>(0.15), d))
    end
end

hv = [results[("heavy", s)] for s in HEAVY.seeds]; df = [results[("default", s)] for s in DEFAULT.seeds]
println("\nHeavy-effort answer vs the default-effort answer (median over the seeds of each), |log ratio|")
for q in (:I_Na, :g_open, :g_avail)
    d = [abs(log(median(med(r, j, q) for r in hv) / median(med(r, j, q) for r in df))) for j in 1:m]
    @printf("%-8s median %.3f   90th %.3f   max %.3f   (n>0.15: %d)\n", q, median(d), quantile(d, 0.9), maximum(d), count(>(0.15), d))
end

println("\nRecordings where the seeds still disagree by more than 15 % in g_avail at heavy effort, or where default and heavy differ by more than 15 % in any quantity:")
for j in 1:m
    flag = String[]
    for q in (:I_Na, :g_open, :g_avail)
        a = [med(r, j, q) for r in hv]; b = [med(r, j, q) for r in df]
        maximum(abs.(log.(a ./ a[1]))) > 0.15 && push!(flag, @sprintf("%s heavy seeds %s", q, join((@sprintf("%.3g", x) for x in a), "/")))
        abs(log(median(a) / median(b))) > 0.15 && push!(flag, @sprintf("%s default %.3g vs heavy %.3g", q, median(b), median(a)))
    end
    isempty(flag) || @printf("  %-4s %-26s %s\n", preps[j].group, preps[j].name, join(flag, "; "))
end

println("\nBest-fit residual / noise (smaller = a better mode found): default vs heavy, recordings where they differ by more than 3 %")
for j in 1:m
    a = minimum(r[j].resid_ratio for r in df); b = minimum(r[j].resid_ratio for r in hv)
    abs(b / a - 1) > 0.03 && @printf("  %-26s default %.3f  heavy %.3f\n", preps[j].name, a, b)
end
