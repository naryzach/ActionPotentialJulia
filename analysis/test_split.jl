# analysis/test_split.jl — test the coordinate-descent split optimizer for
# per-trace fit RELIABILITY. Fits representative WT traces (incl. the deep-RMP
# failure trace 1 and the small-peak trace 3) and reports whether each fires a
# single stimulus-driven AP and how good the fit is.
#   julia analysis/test_split.jl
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
for i in (1, 4)
    trace = collect(skipmissing(df[:, 2i])); time = collect(skipmissing(df[:, 2i-1]))
    ap = ActionPotentialModel.ActionPotential(par_0, trace, time, name="WT_trace_$i")
    ActionPotentialModel.find_foot!(ap)
    # baseline: does the par_0 config fire this trace at all?
    ActionPotentialModel.update_model!(ap, ap.params)
    base_sp = count_spikes(ap.Vs, ap.params.RMP)
    @printf("WT %d: par_0 baseline spikes=%d  RMP=%.1f\n", i, base_sp, ap.params.RMP)
    flush(stdout)
    t = @elapsed begin
        res = ActionPotentialModel.optimize_split!(ap; bounds=par_bounds, n_cycles=6)
        ActionPotentialModel.update_model!(ap, res["par"])
    end
    nsp = count_spikes(ap.Vs, ap.params.RMP)
    @printf("WT %d: split  score=%.0f  g_Na=%.1f  g_K=%.1f  spikes=%d %s  (%.0fs)\n",
            i, res["value"], res["par"].g_Na, res["par"].g_K, nsp,
            nsp == 1 ? "OK" : "<-- FAILED", t)
    flush(stdout)
    savefig(ActionPotentialModel.create_ap_plot(ap), joinpath(@__DIR__, "split_WT_$i.png"))
end
println("Saved analysis/split_WT_{1,4}.png")
