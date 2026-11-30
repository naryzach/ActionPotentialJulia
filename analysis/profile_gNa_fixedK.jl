# analysis/profile_gNa_fixedK.jl
#
# Tests the reduced-parameter hypothesis: if the K channel is NOT evolutionarily
# modified, fixing the K parameters (g_K, N_*) at common values should break the
# g_Na<->g_K degeneracy and make g_Na identifiable.
#
# Profiles g_Na on the average WT trace, re-optimising only the Na-side kinetics
# (M_*, H_*) at each fixed g_Na — K and leak held at par_0. Compares three
# free-sets to find the minimal one that yields an identifiable g_Na:
#   set A: free M + H   (fix K, leak)
#   set B: free M only  (fix K, leak, H)
#   set C: none         (g_Na only; fix everything else)
#
#   julia -t 8 analysis/profile_gNa_fixedK.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl"))
include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
using CSV, DataFrames, Printf, Plots, Statistics, Optim

df   = CSV.read(joinpath(data_folder, "AP_trace.csv"), DataFrame)
time = collect(skipmissing(df[:, 11])); volt = collect(skipmissing(df[:, 12]))
n = min(length(time), length(volt)); time, volt = time[1:n], volt[1:n]
ap = ActionPotentialModel.ActionPotential(par_0, volt, time, name="WT_average")
ActionPotentialModel.find_foot!(ap)

static = (time_points=ap.time_points, dt=ap.dt, experimental_trace=ap.AP_val,
          stim_d=ap.stim_d, stim_h=ap.stim_h, stim_dim=ap.stim_dim,
          tot_wait=ap.tot_wait, stabil_time=ap.stabil_time,
          trace_data_len=length(ap.trace_data))

gNa_grid = exp.(range(log(10.0), log(400.0); length=24))

function profile(free::Tuple, label)
    scores = fill(Inf, length(gNa_grid))
    Threads.@threads for i in eachindex(gNa_grid)
        base = merge(ap.params, (g_Na = gNa_grid[i],))
        if isempty(free)
            ip = merge(base, static)
            scores[i] = ActionPotentialModel._calculate_score(ip, static.time_points, static.dt,
                            static.experimental_trace, static.stabil_time, static.trace_data_len)
        else
            init = [base[k] for k in free]; scale = [v == 0 ? 1.0 : abs(v) for v in init]
            obj(x) = begin
                p = x .* scale
                ip = merge(base, static, (; zip(free, p)...))
                ActionPotentialModel._calculate_score(ip, static.time_points, static.dt,
                    static.experimental_trace, static.stabil_time, static.trace_data_len) +
                    ActionPotentialModel._bounds_penalty(p, free, par_bounds)
            end
            best = Inf
            for s in 1:2
                r = optimize(obj, (init ./ scale) .* (0.7 + 0.3s), NelderMead(),
                             Optim.Options(iterations=3000, f_reltol=1e-9))
                best = min(best, Optim.minimum(r))
            end
            scores[i] = best
        end
    end
    mn = minimum(scores); within = gNa_grid[scores .<= 2*mn]
    @printf("%-26s min SSE=%.0f at g_Na=%.0f;  within 2x: g_Na in [%.0f, %.0f]  %s\n",
            label, mn, gNa_grid[argmin(scores)], minimum(within), maximum(within),
            (maximum(within)/minimum(within) < 1.6 ? "<-- IDENTIFIABLE" : "(flat)"))
    return scores
end

println("\nProfiling g_Na on average WT with K fixed at par_0:\n")
sA = profile((:M_1,:M_2,:M_6,:M_7, :H_1,:H_3,:H_4,:H_5,:H_6), "A: free M+H (fix K,leak)")
sB = profile((:M_1,:M_2,:M_6,:M_7),                            "B: free M   (fix K,leak,H)")
sC = profile((),                                               "C: g_Na only (fix all else)")

p = plot(xscale=:log10, xlabel="g_Na (mS/cm^2)", ylabel="best SSE",
         title="g_Na profile with K fixed (avg WT)", legend=:top)
plot!(p, gNa_grid, sA, marker=:circle, lw=2, label="free M+H")
plot!(p, gNa_grid, sB, marker=:square, lw=2, label="free M")
plot!(p, gNa_grid, sC, marker=:diamond, lw=2, label="g_Na only")
vline!(p, [120.0], ls=:dash, color=:gray, label="")
savefig(p, joinpath(@__DIR__, "profile_gNa_fixedK.png"))
println("\nSaved analysis/profile_gNa_fixedK.png")
