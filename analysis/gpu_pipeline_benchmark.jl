# analysis/gpu_pipeline_benchmark.jl
#
# End-to-end per-trace comparison of the two optimisation pipelines on real traces:
#   cpu: find_foot! -> BlackBoxOptim (20 000 evals) -> Nelder-Mead          (the original)
#   gpu: find_foot! -> GPU DE (+CMA-ES) -> exact CPU re-score -> Nelder-Mead (small simplex)
# Reports wall time per stage and the final score (SSE; lower is better).
#
#   julia --project=. analysis/gpu_pipeline_benchmark.jl [gpu|cpu|both]
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Printf, Statistics

function load(group, idx)
    d = CSV.read(joinpath(data_folder, "Atratus_$(group).csv"), DataFrame; header=4, missingstring="")
    return collect(skipmissing(d[:, 2idx])), collect(skipmissing(d[:, 2idx - 1]))
end

which = [("WT", 1), ("WT", 6), ("P", 2), ("P", 9), ("EPN", 4), ("EPN", 6)]
mode  = length(ARGS) >= 1 ? ARGS[1] : "both"
rows  = []
for (g, i) in which
    tr, tm = load(g, i)
    @printf("\n######## %s #%d ########\n", g, i); flush(stdout)
    if mode in ("both", "gpu")
        ap = AM.ActionPotential(par_0, tr, tm, name="$(g)_$i"); AM.find_foot!(ap)
        t_g = @elapsed gr = AM.gpu_global_search!(ap, opt_par_names; eval_budget=2_000_000, range=0.9, bounds=par_bounds, verbose=false)
        AM.update_model!(ap, gr["par"])
        t_l = @elapsed lr = AM.optimize_model(ap, opt_par_names; bounds=par_bounds, simplex_b=0.02)
        @printf("GPU path: global %.1f s (score %.5g) + local %.1f s -> final %.6g  [total %.1f s]\n", t_g, gr["value"], t_l, lr["value"], t_g + t_l)
        push!(rows, (g, i, "gpu", t_g, gr["value"], t_l, lr["value"])); flush(stdout)
    end
    if mode in ("both", "cpu")
        ap = AM.ActionPotential(par_0, tr, tm, name="$(g)_$i")
        t_c = @elapsed res = AM.optimize!(ap, opt_par_names; bounds=par_bounds, use_gpu=false)
        @printf("CPU path: total %.1f s -> final %.6g\n", t_c, res["value"])
        push!(rows, (g, i, "cpu", t_c, NaN, NaN, res["value"])); flush(stdout)
    end
end
println("\n=========== SUMMARY (the first GPU row includes one-time JIT compilation) ===========")
@printf("%-5s %-3s %-4s %9s %12s %9s %12s\n", "grp", "#", "path", "global s", "global score", "local s", "final score")
for r in rows
    @printf("%-5s %-3d %-4s %9.1f %12.5g %9.1f %12.5g\n", r...)
end
