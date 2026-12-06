# analysis/shared_gating_diagnostics.jl
#
# Why did the shared-gating hierarchical fit (analysis/hierarchical_gna.jl real) fail to describe the
# recorded traces (weighted RMS residual 6-17 mV)? Two diagnostics from the existing single-trace fits:
#   1. the weighted RMS residual of each trace's OWN best fit (how well CAN this model fit it?);
#   2. for each parameter, the intraclass correlation across traces using the near-optimal ensemble of
#      the 25 group-workflow fits as replicates: ICC ~ 1 means the parameter differs between traces by
#      much more than the fit uncertainty within a trace — i.e. the traces are NOT consistent with one
#      shared value; ICC ~ 0 means the between-trace spread is no larger than the fitting noise.
#
# Run from the project root:  julia --project=. analysis/shared_gating_diagnostics.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Printf

Pfit = vcat([CSV.read(joinpath(_ROOT, "Parameter_Files", "Trace", "latest", "Atratus_$(g)_trace_parameters.csv"), DataFrame) for g in ("WT", "P", "EPN")]...)
Pfit.name = strip.(String.(Pfit.name))
rms = Float64[]; names_ = String[]
for (grp, file) in (("WT","Atratus_WT.csv"),("P","Atratus_P.csv"),("EPN","Atratus_EPN.csv"))
    path = joinpath(data_folder, file); nc = length(split(readlines(path)[4], ','))
    df = CSV.read(path, DataFrame; header=4, types=[Float64 for _ in 1:nc], missingstring="")
    for i in 1:(ncol(df) ÷ 2)
        v = collect(skipmissing(df[:, 2i])); t = collect(skipmissing(df[:, 2i-1])); name = strip(names(df)[2i])
        ap = AM.ActionPotential(par_0, v, t, name=name); redirect_stdout(devnull) do; AM.find_foot!(ap); end
        m = AM._score_masks(ap.tot_wait, ap.time_points, ap.dt, ap.stabil_time, length(ap.trace_data))
        wsum = sum(m.idx_quiet) + 5 * sum(m.idx_peak) + sum(m.idx_post_peak)
        push!(rms, sqrt(Pfit.score[findfirst(==(name), Pfit.name)] / wsum)); push!(names_, name)
    end
end
@printf("1. weighted RMS residual of each trace's OWN best single-trace fit: median %.2f mV, range [%.2f, %.2f]; >4 mV: %d of 30\n",
        median(rms), minimum(rms), maximum(rms), count(>(4), rms))
println("   (shared-gating hierarchical fit: median 9.3 mV, range [6.0, 17.5], all 30 above 4 mV)")

G = CSV.read(joinpath(_ROOT, "Parameter_Files", "Group_Trace", "latest", "All_sim_data.csv"), DataFrame)
off = Dict("WT" => 0, "P" => 9, "EPN" => 20); G.trace = [off[g] + i for (g, i) in zip(G.group, G.indiv)]
println("\n2. between-trace vs within-trace variation of each fitted parameter (near-optimal ensembles: fits within 25% of that trace's best)")
println("   param    between-trace SD   within-trace SD   ICC     (SD in the parameter's own units)")
for k in (:M_2, :M_6, :M_7, :M_1, :N_6, :N_7, :g_K, :g_Na)
    groups = Vector{Vector{Float64}}()
    for t in 1:30
        d = G[G.trace .== t, :]; keep = d.score .<= 1.25 * minimum(d.score); x = Float64.(d[keep, k]); k in (:g_K, :g_Na) && (x = log.(x)); push!(groups, x)
    end
    ni = length.(groups); N = sum(ni); gm = mean(reduce(vcat, groups)); mu = mean.(groups)
    msb = sum(ni .* (mu .- gm) .^ 2) / (30 - 1); msw = sum(sum((g .- mean(g)) .^ 2) for g in groups) / (N - 30)
    n0 = (N - sum(ni .^ 2) / N) / (30 - 1); icc = max((msb - msw) / (msb + (n0 - 1) * msw), 0.0)
    @printf("   %-6s %12.3f %17.3f %9.2f%s\n", k, sqrt(max((msb - msw) / n0, 0.0)), sqrt(msw), icc, k in (:g_K, :g_Na) ? "   (log units)" : "")
end
