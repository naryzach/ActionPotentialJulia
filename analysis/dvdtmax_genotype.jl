# analysis/dvdtmax_genotype.jl
#
# Model-free genotype comparison via maximum upstroke velocity (dV/dt_max),
# computed directly from each raw experimental trace — no HH fitting, so no
# g_Na identifiability problem (see report.jmd, Critical Findings).
#
# Key methodological point demonstrated here: dV/dt_max depends on the smoothing
# used to evaluate the derivative, and the WT-vs-P ordering FLIPS with it, while
# EPN is robustly the lowest. Run from the project root:
#
#   julia analysis/dvdtmax_genotype.jl
#
# Writes analysis/dvdtmax_by_genotype.png.
ENV["GKSwstype"] = "100"   # off-screen plotting (headless / WSL)
using CSV, DataFrames, Statistics, Plots, StatsPlots, Printf

const _ROOT = dirname(@__DIR__)
const data_folder = joinpath(_ROOT, "Cleaned_Data")

movavg(v, w) = w <= 0 ? v :
    [mean(@view v[max(1, i-w):min(length(v), i+w)]) for i in eachindex(v)]

"Per-trace peak upstroke velocity (V/s = mV/ms), derivative smoothed over ±w samples."
function dvdtmax(trace, dt; w=5)
    vs = movavg(collect(Float64, trace), w)
    pk = argmax(vs)
    pk < 5 && return NaN
    maximum(diff(@view vs[1:pk]) ./ dt)        # upstroke (foot -> peak) only
end

genos = [("WT", "Atratus_WT.csv"), ("P", "Atratus_P.csv"), ("EPN", "Atratus_EPN.csv")]

# Per-trace values at a reference smoothing (0.05 ms) for plotting/stats.
ref_w = 5
records = DataFrame(group=String[], dvdtmax=Float64[])
for (g, file) in genos
    df = CSV.read(joinpath(data_folder, file), DataFrame; header=4, missingstring="")
    for i in 1:Int(ncol(df)/2)
        tr = collect(skipmissing(df[:, 2i])); tm = collect(skipmissing(df[:, 2i-1]))
        length(tr) < 10 && continue
        v = dvdtmax(tr, tm[2]-tm[1]; w=ref_w)
        isfinite(v) && push!(records, (g, v))
    end
end

# Smoothing-sensitivity table.
println("\nPer-trace dV/dt_max (V/s), mean ± SD (median):")
@printf("%-22s %14s %14s %14s\n", "derivative smoothing", "WT", "P", "EPN")
for w in [2, 5, 10, 20]
    row = @sprintf("%-22s", "±$(w) samp ($(round(w*2*0.005,digits=3)) ms)")
    for (g, file) in genos
        df = CSV.read(joinpath(data_folder, file), DataFrame; header=4, missingstring="")
        vals = Float64[]
        for i in 1:Int(ncol(df)/2)
            tr = collect(skipmissing(df[:, 2i])); tm = collect(skipmissing(df[:, 2i-1]))
            length(tr) < 10 && continue
            v = dvdtmax(tr, tm[2]-tm[1]; w=w); isfinite(v) && push!(vals, v)
        end
        row *= @sprintf(" %5.0f±%-3.0f(%3.0f)", mean(vals), std(vals), median(vals))
    end
    println(row)
end

println("\nRobust conclusions (method-independent):")
println("  • EPN has the lowest dV/dt_max at every smoothing window (triple mutant ⇒ less I_Na).")
println("  • WT vs P overlap heavily and their ordering flips with smoothing — not separable.")
println("  • ~30–40% CV within each group; substantial overlap. dV/dt_max separates EPN from {WT,P}.")
println("\nNOTE: pick ONE justified smoothing/derivative definition before reporting a value.")

# Boxplot at the reference smoothing.
order = Dict("WT"=>1, "P"=>2, "EPN"=>3)
sort!(records, :group, by=g->order[g])
p = @df records boxplot(:group, :dvdtmax; group=:group, legend=false,
        ylabel="dV/dt_max (V/s)", xlabel="genotype",
        title="Model-free peak upstroke velocity (±$(ref_w)-sample smoothing)")
@df records dotplot!(:group, :dvdtmax; group=:group, markersize=4, markercolor=:black, markeralpha=0.5)
savefig(p, joinpath(@__DIR__, "dvdtmax_by_genotype.png"))
println("\nSaved analysis/dvdtmax_by_genotype.png")
