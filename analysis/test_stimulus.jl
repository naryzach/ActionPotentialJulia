# analysis/test_stimulus.jl — verify the stimulus reproduces the experimental foot.
# Runs only find_foot! (fast, no channel fit) and overlays the stimulus cumulative
# charge (RMP + ∫I dt) on the experimental trace, zoomed on the foot.
#   julia analysis/test_stimulus.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl"))
include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
using CSV, DataFrames, Printf, Plots

cumint(T, d, h, dim) = (T <= 0 || d <= 0) ? 0.0 : h*d/(dim+1)*(T/d)^(dim+1)

df = CSV.read(joinpath(data_folder, "Atratus_WT.csv"), DataFrame; header=4, missingstring="")
for i in (1, 4, 6)
    trace = collect(skipmissing(df[:, 2i])); time = collect(skipmissing(df[:, 2i-1]))
    ap = ActionPotentialModel.ActionPotential(par_0, trace, time, name="WT_$i")
    ActionPotentialModel.find_foot!(ap)
    t0, d, h, dim, rmp = ap.tot_wait, ap.stim_d, ap.stim_h, ap.stim_dim, ap.params.RMP
    foot_t = ap.stabil_time + (ActionPotentialModel.detect_foot_index(trace, rmp) - 1) * ap.dt

    tt = ap.time_points
    stim_v = [ t < t0 ? rmp :
               (t <= t0 + d ? cumint(t - t0, d, h, dim) + rmp : cumint(d, d, h, dim) + rmp)
               for t in tt ]
    win = (tt .>= t0 - 1.0) .& (tt .<= t0 + d + 2.0)
    p = plot(tt[win], ap.AP_val[win]; label="experimental", color=:red, lw=2,
             xlabel="Time (ms)", ylabel="Voltage (mV)",
             title=@sprintf("WT %d: stimulus charge vs foot (onset=%.2f d=%.2f dim=%.1f)", i, t0, d, dim))
    plot!(p, tt[win], stim_v[win]; label="RMP + ∫I_stim", color=:blue, lw=2, ls=:dash)
    vline!(p, [t0];     label="stim onset", color=:green,  ls=:dot)
    vline!(p, [t0 + d]; label="stim end",   color=:purple, ls=:dot)
    vline!(p, [foot_t]; label="detected foot", color=:black, ls=:dashdot)
    savefig(p, joinpath(@__DIR__, "stim_foot_WT_$i.png"))
    @printf("WT %d: onset=%.3f  d=%.3f  dim=%.2f  h=%.1f  charge=%.2f  (detected foot=%.3f, trace start=%.1f)\n",
            i, t0, d, dim, h, h*d/(dim+1), foot_t, ap.stabil_time)
end
println("Saved analysis/stim_foot_WT_{1,4,6}.png")
