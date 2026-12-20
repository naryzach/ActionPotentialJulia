# analysis/conducted_modes.jl
#
# Mode census for the recordings whose available conductance g_Na h_inf(rest) is not reproducible between
# seeds (analysis/conducted_converge.jl). 48 independent posterior copies per recording; for every copy
# the log evidence, best fit and the medians of its draws are listed, and the copies are grouped by the
# available conductance they report. Questions: does the posterior really have separate modes, how large
# are the evidence differences between them, and how many copies find each (the pipeline weights copies by
# evidence, so a mode found by many copies is favored over one found by few)?
#
# Run from the project root (about 20-30 minutes on a 16 GB GPU):  julia -t 16 --project=. analysis/conducted_modes.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
include(joinpath(_ROOT, "conducted.jl")); include(joinpath(_ROOT, "workflow_conducted.jl"))
using Statistics, Printf, Serialization, Dates

const WATCH = ["VLT097-AP5-atratus-P", "CRF3106-AP1-atratus-EPN", "CRF3112-AP9-atratus-EPN", "CRF3609-AP3-atratus-WT",
               "CRF3619-AP2-atratus-WT", "CRF3620-AP3-atratus-WT", "MTJH1703-AP1-atratus-P"]
const REPLICAS_CENSUS = 48
const SETTINGS_CENSUS = (particles=1536, moves=10, rejuvenate=200, draws=10, thin=30, de_gens=300)

all_preps = [ConductedAP.prepare(r.t, r.v; name=r.name, group=r.group) for r in load_recordings()]
preps = [p for nm in WATCH for p in all_preps if p.name == nm]
@assert length(preps) == length(WATCH)

t0 = time()
fits = ConductedAP.fit_chunked(preps, par_bounds; chunk=3, seed=31, settings=SETTINGS_CENSUS, replicas=REPLICAS_CENSUS, combine=:evidence)
@printf("[%s] %d recordings x %d posterior copies in %.0f s\n", Dates.format(now(), "HH:MM:SS"), length(preps), REPLICAS_CENSUS, time() - t0)
serialize(joinpath(@__DIR__, "conducted_modes.jls"), (names=WATCH, fits=[(f.replica_summary, f.replica_weights, f.g_avail, f.I_Na) for f in fits]))

lme(x) = (m = maximum(x); m + log(sum(exp.(x .- m))))                       # log-sum-exp
function wmedian(x, w)
    o = sortperm(x); c = cumsum(w[o]) ./ sum(w); x[o][searchsortedfirst(c, 0.5)]
end
for (nm, f) in zip(WATCH, fits)
    rs = f.replica_summary; n = length(rs)
    lz = [r.logz for r in rs]; ga = [r.g_avail for r in rs]
    o = sortperm(ga); groups = [Int[]]
    for k in o
        isempty(groups[end]) || ga[k] / ga[groups[end][end]] < 1.6 ? push!(groups[end], k) : push!(groups, [k])
    end
    @printf("\n%s   (pipeline answer: g_avail %.1f (%.1f - %.1f), I_Na %.0f)\n", nm, f.g_avail.median, f.g_avail.lo, f.g_avail.hi, f.I_Na.median)
    @printf("  %-9s %-7s %-12s %-10s %-9s %-9s %-10s %s\n", "g_avail", "copies", "log-evidence", "(mean-exp)", "I_Na", "h_rest", "best nll", "share by copies / by evidence per mode")
    zmode = [lme(lz[g]) - log(length(g)) for g in groups]                    # a mode's evidence: mean of its copies' estimates
    wm = exp.(zmode .- maximum(zmode)); wm ./= sum(wm)
    wc = [length(g) / n for g in groups]
    for (gi, g) in enumerate(groups)
        @printf("  %-9.1f %-7d %-12.1f %-10.1f %-9.0f %-9.2f %-10.1f %.2f / %.2f\n", median(ga[g]), length(g), maximum(lz[g]) - maximum(lz), zmode[gi] - maximum(zmode),
                median([rs[k].I_Na for k in g]), median([rs[k].h_rest for k in g]), minimum(rs[k].best_nll for k in g) - minimum(r.best_nll for r in rs), wc[gi], wm[gi])
    end
    w = zeros(n); for (gi, g) in enumerate(groups), k in g; w[k] = wm[gi] / length(g); end
    @printf("  weighted median of the copies' g_avail: weighting each MODE by its evidence %.1f   |   each COPY by its evidence (pipeline) %.1f   |   unweighted %.1f\n",
            wmedian(ga, w), wmedian(ga, exp.(lz .- maximum(lz))), median(ga))
end
