# analysis/test_fit.jl — quick single-trace fit sanity check (no workflow/pmap).
# Fits a few WT traces with the current opt set and saves plots so we can verify
# the quiescence term killed the spontaneous spikes and judge fit quality.
#   julia analysis/test_fit.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__)
cd(_ROOT)
include(joinpath(_ROOT, "config.jl"))
include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
using CSV, DataFrames, Printf, Plots

df = CSV.read(joinpath(data_folder, "Atratus_WT.csv"), DataFrame; header=4, missingstring="")

# Count spikes (threshold crossings well above rest) to detect spontaneous APs.
function count_spikes(vs, rmp)
    thr = rmp + 40.0
    n = 0; above = false
    for v in vs
        if v > thr && !above; n += 1; above = true
        elseif v < thr - 5; above = false; end
    end
    n
end

for i in (1, 4, 9)
    trace = collect(skipmissing(df[:, 2i])); time = collect(skipmissing(df[:, 2i-1]))
    ap = ActionPotentialModel.ActionPotential(par_0, trace, time, name="WT_trace_$i")
    res = ActionPotentialModel.optimize!(ap, opt_par_names; bounds=par_bounds, use_gpu=false)
    ActionPotentialModel.update_model!(ap, res["par"])
    nsp = count_spikes(ap.Vs, ap.params.RMP)
    @printf("trace %d: score=%.1f  g_Na=%.1f  g_K=%.1f  RMP=%.1f  model spikes=%d  (1 = good)\n",
            i, res["value"], res["par"].g_Na, res["par"].g_K, ap.params.RMP, nsp)
    savefig(ActionPotentialModel.create_ap_plot(ap), joinpath(@__DIR__, "testfit_WT_$i.png"))
end
println("Saved analysis/testfit_WT_{1,4,9}.png")
