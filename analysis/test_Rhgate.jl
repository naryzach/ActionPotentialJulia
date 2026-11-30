# analysis/test_Rhgate.jl — test whether R's snake-specific h-gate (Na mostly
# inactivated at rest, h_inf(-70)~0.03) fixes the per-trace instability that the
# textbook h-gate (h_inf~0.75, hair-trigger) caused. Fits the failure traces with
# the h-gate fixed at R's values vs textbook, comparing spike count and score.
#   julia analysis/test_Rhgate.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl"))
include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
using CSV, DataFrames, Printf, Plots

# R's snake par_0 differs from config only in the h-gate (and has no H_1, i.e. H_1=1).
par_R = merge(par_0, (H_1 = 1.0, H_3 = -21.1, H_4 = 68.3, H_5 = -3.67, H_6 = 161.5))
@printf("h_inf(-70): textbook=%.3f   R_hgate=%.3f\n",
        ActionPotentialModel.infty_h(-70.0, par_0),
        ActionPotentialModel.infty_h(-70.0, par_R))

function count_spikes(vs, rmp)
    thr = rmp + 40.0; n = 0; above = false
    for v in vs
        if v > thr && !above; n += 1; above = true
        elseif v < thr - 5; above = false; end
    end
    n
end

df = CSV.read(joinpath(data_folder, "Atratus_WT.csv"), DataFrame; header=4, missingstring="")
for i in (1, 4, 5, 9)            # traces that failed with the textbook h-gate
    trace = collect(skipmissing(df[:, 2i])); time = collect(skipmissing(df[:, 2i-1]))
    for (label, base) in (("textbook", par_0), ("R_hgate", par_R))
        ap = ActionPotentialModel.ActionPotential(base, trace, time, name="WT_$(i)_$label")
        ActionPotentialModel.find_foot!(ap)
        res = ActionPotentialModel.optimize_model(ap, opt_par_names; bounds=par_bounds, ref=base)
        ActionPotentialModel.update_model!(ap, res["par"])
        nsp = count_spikes(ap.Vs, ap.params.RMP)
        @printf("WT %d %-9s: score=%9.0f  g_Na=%5.1f  spikes=%d %s\n",
                i, label, res["value"], res["par"].g_Na, nsp, nsp == 1 ? "OK" : "BAD")
        label == "R_hgate" && savefig(ActionPotentialModel.create_ap_plot(ap),
                                      joinpath(@__DIR__, "Rhgate_WT_$i.png"))
        flush(stdout)
    end
end
println("Saved analysis/Rhgate_WT_*.png")
