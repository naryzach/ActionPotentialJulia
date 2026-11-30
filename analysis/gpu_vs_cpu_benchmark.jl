# analysis/gpu_vs_cpu_benchmark.jl — the one GPU-requiring script in analysis/
# (every other script here is GPU-free; see analysis/README.md).
#
# Measures whether gpu_grid_search! actually beats the CPU global_optimize
# path on this machine, and at what trajectory count the crossover (if any)
# happens. Run from the project root:
#
#   julia --project=. analysis/gpu_vs_cpu_benchmark.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl"))
include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
using CSV, DataFrames, Printf

df    = CSV.read(joinpath(data_folder, "Atratus_WT.csv"), DataFrame; header=4, missingstring="")
trace = collect(skipmissing(df[:, 2]))
time  = collect(skipmissing(df[:, 1]))
ap    = ActionPotentialModel.ActionPotential(par_0, trace, time, name="bench_WT_1")
ActionPotentialModel.find_foot!(ap)

println("\n=== GPU warm-up (pays one-time kernel JIT compilation cost) ==="); flush(stdout)
t_warmup = @elapsed ActionPotentialModel.gpu_grid_search!(ap, opt_par_names; num_trajectories=200, range=0.9, bounds=par_bounds)
@printf("Warm-up (200 trajectories, includes JIT compile): %.2f s\n", t_warmup); flush(stdout)

println("\n=== Equal-budget comparison ==="); flush(stdout)
for n in (2_000, 20_000)
    println("--- n=$n: running CPU global_optimize ---"); flush(stdout)
    t_cpu = @elapsed cpu_res = ActionPotentialModel.global_optimize(ap, opt_par_names;
                                    max_evals=n, range=0.9, bounds=par_bounds)
    @printf("  CPU done: %.2fs\n", t_cpu); flush(stdout)

    println("--- n=$n: running GPU gpu_grid_search! ---"); flush(stdout)
    t_gpu = @elapsed gpu_res = ActionPotentialModel.gpu_grid_search!(ap, opt_par_names;
                                    num_trajectories=n, range=0.9, bounds=par_bounds)
    @printf("  GPU done: %.2fs\n", t_gpu); flush(stdout)

    @printf("\nn=%d\n", n)
    @printf("  CPU (BlackBoxOptim): %8.2f s   (%.0f evals/s)   best score=%.4g\n",
            t_cpu, n / t_cpu, cpu_res["value"])
    @printf("  GPU (grid search):   %8.2f s   (%.0f traj/s)    best score=%.4g\n",
            t_gpu, n / t_gpu, gpu_res["value"])
    @printf("  Speed ratio (CPU time / GPU time): %.2fx  (>1 means GPU is faster)\n", t_cpu / t_gpu)
    flush(stdout)
end
println("\nDone."); flush(stdout)
