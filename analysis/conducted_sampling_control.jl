# analysis/conducted_sampling_control.jl
#
# All WT recordings were sampled at 200 kHz, many P and EPN ones at 50 kHz. Does the sampling rate by
# itself change the sodium estimates? Refit every 200 kHz recording after keeping only every 4th raw
# sample (no averaging: exactly what a 50 kHz acquisition without extra filtering would give).
#
# Run from the project root:  julia -t 8 --project=. analysis/conducted_sampling_control.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
include(joinpath(_ROOT, "conducted.jl")); include(joinpath(_ROOT, "workflow_conducted.jl"))
using Statistics, Printf

recs = filter(r -> r.t[2] - r.t[1] < 0.01, load_recordings())
full = [ConductedAP.prepare(r.t, r.v; name=r.name, group=r.group) for r in recs]
thin = [ConductedAP.prepare(r.t[1:4:end], r.v[1:4:end]; name=r.name, group=r.group) for r in recs]
a = ConductedAP.fit(full, par_bounds; seed=1, combine=:evidence); b = ConductedAP.fit(thin, par_bounds; seed=1, combine=:evidence)
c = ConductedAP.fit(full, par_bounds; seed=2, combine=:evidence)                      # same data, other seed: the noise floor
for q in (:I_Na, :g_open, :g_avail)
    r = [getfield(y, q).median / getfield(x, q).median for (x, y) in zip(a, b)]
    s = [getfield(y, q).median / getfield(x, q).median for (x, y) in zip(a, c)]
    @printf("%-8s thinned / full: median %.3f (10-90%% %.3f - %.3f) | another seed / first: median %.3f (%.3f - %.3f)   n=%d\n",
            q, median(r), quantile(r, 0.1), quantile(r, 0.9), median(s), quantile(s, 0.1), quantile(s, 0.9), length(r))
end
