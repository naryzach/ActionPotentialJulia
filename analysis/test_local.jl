# analysis/test_local.jl — reliability test of the LOCAL-from-par_0 fitter:
# find_foot! then optimize_model with the ref-penalty (stay near par_0) on the
# full quiescence objective. par_0 already fires every trace, so this should
# refine the shape without losing the single stimulus-driven AP.
#   julia analysis/test_local.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl"))
include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
using CSV, DataFrames, Printf, Plots

function count_spikes(vs, rmp)
    thr = rmp + 40.0; n = 0; above = false
    for v in vs
        if v > thr && !above; n += 1; above = true
        elseif v < thr - 5; above = false; end
    end
    n
end

df = CSV.read(joinpath(data_folder, "Atratus_WT.csv"), DataFrame; header=4, missingstring="")
fired = 0; tot = 0
for i in 1:Int(ncol(df)/2)
    trace = collect(skipmissing(df[:, 2i])); time = collect(skipmissing(df[:, 2i-1]))
    ap = ActionPotentialModel.ActionPotential(par_0, trace, time, name="WT_trace_$i")
    ActionPotentialModel.find_foot!(ap)
    t = @elapsed begin
        res = ActionPotentialModel.optimize_model(ap, opt_par_names; bounds=par_bounds, ref=par_0)
        ActionPotentialModel.update_model!(ap, res["par"])
    end
    nsp = count_spikes(ap.Vs, ap.params.RMP); global tot += 1; nsp == 1 && (global fired += 1)
    @printf("WT %2d: score=%8.0f  g_Na=%5.1f  g_K=%5.1f  RMP=%6.1f  spikes=%d %s (%.0fs)\n",
            i, res["value"], res["par"].g_Na, res["par"].g_K, ap.params.RMP, nsp,
            nsp == 1 ? "OK " : "BAD", t)
    flush(stdout)
    savefig(ActionPotentialModel.create_ap_plot(ap), joinpath(@__DIR__, "local_WT_$i.png"))
end
@printf("\n%d/%d WT traces: single stimulus-driven AP\n", fired, tot)
println("Saved analysis/local_WT_*.png")
