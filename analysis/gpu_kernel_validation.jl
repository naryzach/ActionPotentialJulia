# analysis/gpu_kernel_validation.jl
#
# Validates the custom GPU kernel (gpu_kernel.jl) against the CPU pipeline's objective
# and a tight-tolerance reference integrator, and measures its throughput.
#
#   * accuracy: relative error of the kernel's SSE score vs a Rodas5P (1e-8) reference,
#     for Float32/Float64 and 1/2/4/8 sub-steps per saved sample, next to the same
#     error for the CPU pipeline objective itself (Rosenbrock23, tol 1e-4);
#   * rank agreement (Spearman) between kernel scores and reference scores — what a
#     differential-evolution search actually relies on;
#   * throughput: candidates scored per second vs population size.
#
# Run from the project root:  julia --project=. analysis/gpu_kernel_validation.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Printf, Sobol, StaticArrays, DifferentialEquations, Logging, CUDA

df = CSV.read(joinpath(data_folder, "Atratus_WT.csv"), DataFrame; header=4, missingstring="")
trace = collect(skipmissing(df[:, 2])); time = collect(skipmissing(df[:, 1]))
ap = AM.ActionPotential(par_0, trace, time, name="v"); AM.find_foot!(ap)
static = (time_points=ap.time_points, dt=ap.dt, experimental_trace=ap.AP_val, stim_d=ap.stim_d,
          stim_h=ap.stim_h, stim_dim=ap.stim_dim, tot_wait=ap.tot_wait, stabil_time=ap.stabil_time,
          trace_data_len=length(ap.trace_data))
masks = AM._score_masks(ap.tot_wait, ap.time_points, ap.dt, ap.stabil_time, length(ap.trace_data))

names8 = opt_par_names
lb = [par_bounds[k][1] for k in names8]; ub = [par_bounds[k][2] for k in names8]
sq = SobolSeq(lb, ub)
NR = 200
X = hcat([next!(sq) for _ in 1:NR]...)                       # random in-bounds sets
fit = CSV.read(joinpath(_ROOT, "Parameter_Files/Trace/latest/Atratus_WT_trace_parameters.csv"), DataFrame)
Xfit = hcat([[Float64(fit[r, k]) for k in names8] for r in 1:nrow(fit)]...)   # fitted WT sets
Xall = hcat(X, Xfit); NA = size(Xall, 2)
psets = [merge(ap.params, static, (; zip(names8, Xall[:, c])...)) for c in 1:NA]

cpuV = [AM._simulate_trace(p, static.time_points, static.dt) for p in psets]
cpuS = [all(isfinite, v) ? AM._score_from_masks(v, masks, ap.AP_val) : Inf for v in cpuV]

function refsim(p)
    u0 = @SVector [p.RMP, AM.infty_n(p.RMP, p), AM.infty_m(p.RMP, p), AM.infty_h(p.RMP, p)]
    prob = ODEProblem(AM.hodgkin_huxley, u0, (static.time_points[1], static.time_points[end]), p)
    stops = collect(range(p.tot_wait, p.tot_wait + p.stim_d; length=max(6, ceil(Int, p.stim_d / static.dt))))
    sol = with_logger(NullLogger()) do
        solve(prob, Rodas5P(); saveat=static.dt, reltol=1e-8, abstol=1e-8, tstops=stops, dtmin=1e-12, maxiters=5_000_000)
    end
    successful_retcode(sol) && length(sol.u) == length(static.time_points) ? [v[1] for v in sol.u] : fill(Inf, length(static.time_points))
end
refV = [refsim(p) for p in psets]
refS = [all(isfinite, v) ? AM._score_from_masks(v, masks, ap.AP_val) : Inf for v in refV]

spearman(a, b) = (ra = invperm(sortperm(a)); rb = invperm(sortperm(b)); cor(ra, rb))
println("=== accuracy (", NA, " parameter sets: ", NR, " random in-bounds + ", size(Xfit, 2), " fitted) ===")
cpu_rel = [abs(c - r) / max(r, 1) for (c, r) in zip(cpuS, refS) if isfinite(c) && isfinite(r)]
@printf("CPU pipeline objective vs reference:  median rel score err %.2e   95th pct %.2e\n", median(cpu_rel), quantile(cpu_rel, 0.95))
for T in (Float32, Float64), nsub in (1, 2, 4, 8)
    ctx = AM.gpu_context(ap; T=T, nsub=nsub)
    s, V = AM.gpu_eval!(ctx, AM.gpu_fullparams(ap.params, names8, Xall, T); store=true)
    maxdv = Float64[]; rel = Float64[]
    for c in 1:NA
        all(isfinite, refV[c]) || continue
        push!(maxdv, maximum(abs.(Float64.(V[:, c]) .- refV[c])))
        isfinite(s[c]) && push!(rel, abs(s[c] - refS[c]) / max(refS[c], 1))
    end
    ok = [isfinite(s[c]) && isfinite(refS[c]) for c in 1:NA]
    @printf("%-8s nsub=%d  median max|dV| %.4f mV (95th %.3f) | rel score err vs ref: median %.2e, 95th %.2e | Spearman %.4f\n",
            string(T), nsub, median(maxdv), quantile(maxdv, 0.95), median(rel), quantile(rel, 0.95), spearman(s[ok], refS[ok]))
end

println("\n=== throughput (Float32, 4 sub-steps/sample) ===")
ctx = AM.gpu_context(ap; T=Float32, nsub=4, capacity=262144)
for N in (1000, 4000, 16000, 64000, 256000)
    Xr = hcat([next!(sq) for _ in 1:N]...)
    P = AM.gpu_fullparams(ap.params, names8, Xr, Float32)
    AM.gpu_eval!(ctx, P); t = @elapsed AM.gpu_eval!(ctx, P)
    @printf("N=%7d   %.3f s   %9.0f candidates/s\n", N, t, N / t)
end
ctx64 = AM.gpu_context(ap; T=Float64, nsub=4, capacity=16000)
Xr = hcat([next!(sq) for _ in 1:16000]...); P64 = AM.gpu_fullparams(ap.params, names8, Xr, Float64)
AM.gpu_eval!(ctx64, P64); t = @elapsed AM.gpu_eval!(ctx64, P64)
@printf("Float64, N=16000: %.3f s  %.0f candidates/s\n", t, 16000 / t)
