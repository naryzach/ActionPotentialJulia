# analysis/conducted_combine_run.jl
#
# Sampling step of the comparison between ways of combining the posterior copies of one recording
# (conducted.jl: combine=:evidence, the original rule, and combine=:mode). Every copy's own draws of the
# derived quantities are saved, so that any rule can be applied afterward (analysis/conducted_combine_eval.jl,
# analysis/conducted_combine_real.jl) without sampling again, and so that disjoint subsets of the copies
# can stand in for independent runs.
#
#   julia -t 16 --project=. analysis/conducted_combine_run.jl DATA EFFORT [seed] [copies]
#     DATA    sim     120 simulated fibers whose equations match the fit (analysis/calib_cases_120.jls)
#             squid | m2h | near | drift | matched   60 simulated fibers each that do NOT obey the fitted equations
#                     (analysis/conducted_robustness.jl: squid-axon rate laws, m^2 h gating, recording site near the
#                     stimulus, baseline drift; "matched" = the fitted equations)
#             real    the 30 recordings
#     EFFORT  thorough (1536 particles, 48 copies unless `copies` is given; about 22 minutes for 30 traces)  |  default (the pipeline's)
#
# Results: analysis/conducted_combine_<DATA>_<EFFORT>_<seed>.jls  (written after every chunk; a rerun resumes)
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
include(joinpath(_ROOT, "conducted.jl")); using .ConductedAP; const CA = ConductedAP
using Statistics, Printf, Random, Serialization, Dates

const DATA = length(ARGS) >= 1 ? ARGS[1] : "sim"
const EFFORT = length(ARGS) >= 2 ? ARGS[2] : "thorough"
const SEED = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : (EFFORT == "thorough" ? 41 : 1)
DATA in ("sim", "real", "squid", "m2h", "near", "drift", "matched") && EFFORT in ("thorough", "default") ||
    error("usage: sim|real|squid|m2h|near|drift|matched thorough|default [seed] [copies]")

if DATA == "real"
    include(joinpath(_ROOT, "workflow_conducted.jl"))
    recs = load_recordings()
    preps = [CA.prepare(r.t, r.v; name=r.name, group=r.group) for r in recs]
    tracenames = [r.name for r in recs]
else
    const DT = 0.02
    for f in ("conduction_common.jl", "cable.jl", "synth_conducted.jl"); include(joinpath(_ROOT, "analysis", f)); end
    cases = deserialize(joinpath(@__DIR__, DATA == "sim" ? "calib_cases_120.jls" : "robust_$(DATA)_60.jls"))
    preps = [CA.prepare(c.t, c.v) for c in cases]
    tracenames = ["$(DATA)$(k)" for k in eachindex(cases)]
end
const settings = EFFORT == "thorough" ? CA.SETTINGS_THOROUGH : CA.SETTINGS_GPU
const replicas = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : (EFFORT == "thorough" ? CA.REPLICAS_THOROUGH : CA.REPLICAS)
const OUT = joinpath(@__DIR__, "conducted_combine_$(DATA)_$(EFFORT)_$(SEED).jls")
const KEEP = 400                                              # draws kept per copy

n = length(preps)
chunk = EFFORT == "thorough" ? (replicas >= 48 ? 3 : 6) : n
chunks = [i:min(i + chunk - 1, n) for i in 1:chunk:n]
done = isfile(OUT) ? deserialize(OUT).done : Dict{Int,Any}()
println("[", Dates.format(now(), "HH:MM:SS"), "] $(DATA) $(EFFORT) seed $(SEED): $(n) traces x $(replicas) copies in $(length(chunks)) chunks; $(length(done)) already done"); flush(stdout)
t00 = time()
for (ci, idx) in enumerate(chunks)
    haskey(done, ci) && continue
    t0 = time()
    fits = CA.fit(preps[idx], par_bounds; seed=SEED * 1000 + ci, settings=settings, replicas=replicas, keep_draws=KEEP, combine=:evidence)
    done[ci] = [(trace=idx[k], name=tracenames[idx[k]], summary=f.replica_summary, draws=f.replica_draws,
                 evidence=(I_Na=f.I_Na, g_open=f.g_open, g_avail=f.g_avail, g_Na=f.g_Na, h_rest=f.h_rest), resid=f.resid_ratio)
                for (k, f) in enumerate(fits)]
    serialize(OUT, (done=done, settings=settings, replicas=replicas, seed=SEED, data=DATA, effort=EFFORT, keep=KEEP))
    @printf("[%s] chunk %d/%d (traces %d-%d) %.0f s;  %.0f s so far\n", Dates.format(now(), "HH:MM:SS"), ci, length(chunks), first(idx), last(idx),
            time() - t0, time() - t00); flush(stdout)
end
println("[", Dates.format(now(), "HH:MM:SS"), "] finished: ", OUT)
