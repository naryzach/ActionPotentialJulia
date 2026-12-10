# analysis/gpu_stage_timing.jl
#
# Where does the core GPU pipeline spend its time, and what does running the GPU search on a
# decimated copy of the 200 kHz traces (every 4th sample, so exact timing, 4x fewer integration
# steps) change in the FINAL fit? The final objective is untouched: candidates are re-scored and
# polished by the exact CPU solver on the full-resolution trace in both variants.
#
# Run from the project root:  julia -t 8 --project=. analysis/gpu_stage_timing.jl [ntraces]
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Printf, Random
const DT = 0.02
include(joinpath(_ROOT, "analysis", "conduction_common.jl"))

const OPN = opt_par_names
traces = load_all()
fine_idx = findall(t -> t.dt < 0.01, traces)
n = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : length(fine_idx)
sel = fine_idx[1:min(n, end)]

# copy of `ap` holding every `k`-th data sample, with the SAME stimulus and resting potential
function decimated(ap, tr, k)
    c = AM.ActionPotential(ap.params, tr.v[1:k:end], tr.t[1:k:end]; name=ap.name)
    c.params = ap.params; c.V_init = ap.V_init
    c.tot_wait = ap.tot_wait; c.stim_d = ap.stim_d; c.stim_h = ap.stim_h; c.stim_dim = ap.stim_dim
    c
end

function fit(tr; stride=1)
    t = Float64[]; clock = time()
    lap() = (push!(t, time() - clock); clock = time())
    ap = AM.ActionPotential(par_0, tr.v, tr.t; name=tr.name); AM.find_foot!(ap; quiet=true); lap()
    s = stride == 1 ? ap : decimated(ap, tr, stride)
    de = AM.gpu_de_search!(s, OPN; popsize=24000, generations=82, nsub=1, bounds=par_bounds, range=0.9, verbose=false); lap()
    cm = AM.gpu_cmaes_refine!(s, OPN, de["candidates"][1]; lambda=8000, nsub=2, bounds=par_bounds, range=0.9, verbose=false); lap()
    pool = vcat([cm["par"]], de["candidates"])
    static = (time_points=ap.time_points, dt=ap.dt, experimental_trace=ap.AP_val, stim_d=ap.stim_d, stim_h=ap.stim_h,
              stim_dim=ap.stim_dim, tot_wait=ap.tot_wait, stabil_time=ap.stabil_time, trace_data_len=length(ap.trace_data))
    masks = AM._score_masks(ap.tot_wait, ap.time_points, ap.dt, ap.stabil_time, length(ap.trace_data))
    sc = [AM._calculate_score(merge(c, static), ap.time_points, ap.dt, ap.AP_val, masks) for c in pool]
    best = pool[argmin(sc)]; lap()
    AM.update_model!(ap, best)
    fin = redirect_stdout(devnull) do
        AM.optimize_model(ap, OPN; bounds=par_bounds, simplex_b=0.02, iterations=2000, f_reltol=1e-6)
    end
    lap()
    (value=fin["value"], par=fin["par"], t=t, gpu_best=minimum(sc))
end

fit(traces[sel[1]]); fit(traces[sel[1]]; stride=4)           # compile
rows = DataFrame()
for i in sel
    tr = traces[i]
    a = fit(tr); b = fit(tr; stride=4)
    push!(rows, (name=tr.name, foot=a.t[1], de=a.t[2], cma=a.t[3], rescore=a.t[4], polish=a.t[5], total=sum(a.t),
                 de4=b.t[2], cma4=b.t[3], total4=sum(b.t), value=a.value, value4=b.value, gpuval=a.gpu_best, gpuval4=b.gpu_best))
    @printf("%-26s full: DE %.2f CMA %.2f rescore %.2f polish %.2f total %.2f s, SSE %.5g | stride 4: DE %.2f CMA %.2f total %.2f s, SSE %.5g\n",
            tr.name, a.t[2], a.t[3], a.t[4], a.t[5], sum(a.t), a.value, b.t[2], b.t[3], sum(b.t), b.value)
end
CSV.write(joinpath(@__DIR__, "gpu_stage_timing.csv"), rows)
@printf("\n%d traces (200 kHz): mean seconds per trace  full %.2f (GPU DE+CMA %.2f, polish %.2f) -> stride-4 search %.2f (GPU %.2f)\n", nrow(rows),
        mean(rows.total), mean(rows.de .+ rows.cma), mean(rows.polish), mean(rows.total4), mean(rows.de4 .+ rows.cma4))
r = rows.value4 ./ rows.value
@printf("final exact-objective SSE, stride-4 search / full search: median %.4f  | better by >1%%: %d, worse by >1%%: %d, worst %.3f\n",
        median(r), count(<(0.99), r), count(>(1.01), r), maximum(r))
