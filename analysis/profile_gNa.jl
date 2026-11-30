# profile_gNa.jl — profile likelihood of g_Na on the average WT trace.
#
# Fix g_Na at a grid of values; at each, re-optimise ALL other channel-shape and
# conductance params (scaled NelderMead, bounded, multi-start). The resulting
# "best achievable SSE vs g_Na" curve reveals identifiability:
#   • flat / monotone valley  → g_Na NOT identifiable from the waveform
#   • clear well with a minimum → g_Na identifiable (well width ≈ uncertainty)
# Also records the re-fit g_K at each g_Na to expose the g_Na↔g_K trade-off.
#
#   julia -t 8 profile_gNa.jl
#
# Writes profile_gNa.png and prints a table.

const _ROOT = dirname(@__DIR__)   # scripts live in analysis/; resolve repo files from root
cd(_ROOT)
include(joinpath(_ROOT, "config.jl"))
include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
using CSV, DataFrames, Printf, Plots, Statistics, Optim, ProgressMeter

# --- average WT trace (same source as the derivation) ---
df   = CSV.read(joinpath(data_folder, "AP_trace.csv"), DataFrame)
time = collect(skipmissing(df[:, 11])); volt = collect(skipmissing(df[:, 12]))
nn   = min(length(time), length(volt)); time, volt = time[1:nn], volt[1:nn]

ap = ActionPotentialModel.ActionPotential(par_0, volt, time, name="WT_average")
ActionPotentialModel.find_foot!(ap)
@printf("Average WT: RMP=%.2f  stim onset=%.3f  d=%.3f  dim=%.2f\n",
        ap.params.RMP, ap.tot_wait, ap.stim_d, ap.stim_dim)

# Everything except g_Na is re-optimised at each fixed g_Na.
free = (:M_1,:M_2,:M_6,:M_7, :H_1,:H_3,:H_4,:H_5,:H_6,
        :N_1,:N_2,:N_6,:N_7, :g_K, :g_Leak)

static = (time_points=ap.time_points, dt=ap.dt, experimental_trace=ap.AP_val,
          stim_d=ap.stim_d, stim_h=ap.stim_h, stim_dim=ap.stim_dim,
          tot_wait=ap.tot_wait, stabil_time=ap.stabil_time,
          trace_data_len=length(ap.trace_data))

gNa_grid = exp.(range(log(10.0), log(400.0); length=28))
scores   = fill(Inf, length(gNa_grid))
gK_at    = fill(NaN, length(gNa_grid))
gL_at    = fill(NaN, length(gNa_grid))
i_gK     = findfirst(==(:g_K),    free)
i_gL     = findfirst(==(:g_Leak), free)

prog = Progress(length(gNa_grid); desc="g_Na profile ", showspeed=true)
Threads.@threads for i in eachindex(gNa_grid)
    base  = merge(ap.params, (g_Na = gNa_grid[i],))
    init  = [base[k] for k in free]
    scale = [v == 0 ? 1.0 : abs(v) for v in init]
    function obj(x)
        p  = x .* scale
        ip = merge(base, static, (; zip(free, p)...))
        s  = ActionPotentialModel._calculate_score(ip, static.time_points, static.dt,
                 static.experimental_trace, static.stabil_time, static.trace_data_len)
        return s + ActionPotentialModel._bounds_penalty(p, free, par_bounds)
    end
    best = Inf; bestp = init
    for j in 1:3                                  # multi-start (jitter g_K span)
        x0 = (init ./ scale)
        x0[i_gK] *= (0.3 + 0.7 * j)               # 1.0×, 1.7×, 2.4× g_K starts
        r  = optimize(obj, x0, NelderMead(), Optim.Options(iterations=4000, f_reltol=1e-9))
        if Optim.minimum(r) < best
            best = Optim.minimum(r); bestp = Optim.minimizer(r) .* scale
        end
    end
    scores[i] = best; gK_at[i] = bestp[i_gK]; gL_at[i] = bestp[i_gL]
    next!(prog)
end
finish!(prog)

println("\n   g_Na        SSE         g_K     g_Leak")
for i in eachindex(gNa_grid)
    @printf("%7.1f  %10.2f  %8.2f  %7.3f\n", gNa_grid[i], scores[i], gK_at[i], gL_at[i])
end
mn = minimum(scores); imin = argmin(scores)
within2 = gNa_grid[scores .<= 2*mn]
@printf("\nMin SSE = %.2f at g_Na = %.1f mS/cm².\n", mn, gNa_grid[imin])
@printf("g_Na within 2× of min SSE spans [%.1f, %.1f]  (par_0 g_Na = 120)\n",
        minimum(within2), maximum(within2))

p1 = plot(gNa_grid, scores; xscale=:log10, marker=:circle, lw=2, legend=false,
          xlabel="g_Na (mS/cm²)", ylabel="best SSE", title="g_Na profile likelihood (avg WT)")
vline!(p1, [120.0]; ls=:dash, color=:gray)
p2 = plot(gNa_grid, gK_at; xscale=:log10, marker=:circle, lw=2, legend=false,
          xlabel="g_Na (mS/cm²)", ylabel="re-fit g_K", title="g_Na ↔ g_K trade-off")
savefig(plot(p1, p2; layout=(2,1), size=(720,720)), "profile_gNa.png")
println("Saved profile_gNa.png")
