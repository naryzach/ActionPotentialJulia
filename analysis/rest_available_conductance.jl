# analysis/rest_available_conductance.jl
#
# 1. Do the fitted per-trace parameters track the resting potential (RMP), the acquisition batch
#    (200 vs 50 kHz) or genotype?  (Spearman, permutation p; per-trace median of near-optimal fits.)
# 2. Is the REST-AVAILABLE Na conductance  g_Na * h_inf(RMP)  better determined than g_Na itself,
#    independent of RMP, and what does it say about genotype?  (ensemble ICC, bootstrap ratios.)
#
# "Near-optimal" = fits of the group workflow within 25% of that trace's best score.
# Run from the project root:  julia --project=. analysis/rest_available_conductance.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Random, Printf

H = CSV.read(joinpath(@__DIR__, "harmonized_features.csv"), DataFrame)
G = CSV.read(joinpath(_ROOT, "Parameter_Files", "Group_Trace", "latest", "All_sim_data.csv"), DataFrame)
off = Dict("WT" => 0, "P" => 9, "EPN" => 20); G.trace = [off[g] + i for (g, i) in zip(G.group, G.indiv)]
near(t) = (d = G[G.trace .== t, :]; d[d.score .<= 1.25 * minimum(d.score), :])
ranks(x) = (p = sortperm(x); r = zeros(length(x)); i = 1; while i <= length(x); j = i; while j < length(x) && x[p[j+1]] == x[p[i]]; j += 1; end; r[p[i:j]] .= mean(i:j); i = j + 1; end; r)
sp(a, b) = cor(ranks(a), ranks(b))
function perm_p(a, b; n=20_000)
    obs = sp(a, b); rg = Xoshiro(1)
    p = let s = copy(b), c = 0
        for _ in 1:n; shuffle!(rg, s); c += abs(sp(a, s)) >= abs(obs) - 1e-12; end
        c / n
    end
    obs, p
end
rmp = H.RMP; fine = Float64.(H.dt_orig .< 0.01); gl = String.(H.group); gnum = [Dict("WT"=>0.0,"P"=>1.0,"EPN"=>2.0)[g] for g in gl]

println("1. per-trace median of near-optimal fits vs resting potential / 200 kHz batch / genotype   [Spearman rho (permutation p)]")
for k in (:M_2, :N_7, :N_6, :M_6, :M_7, :M_1, :g_K, :g_Na)
    x = [median(Float64.(near(t)[!, k])) for t in 1:30]; k in (:g_K, :g_Na) && (x = log.(x))
    r1, p1 = perm_p(x, rmp); r2, p2 = perm_p(x, fine); r3, p3 = perm_p(x, gnum)
    @printf("   %-5s RMP %+.2f (%.3f) | batch %+.2f (%.3f) | genotype %+.2f (%.3f)\n", k, r1, p1, r2, p2, r3, p3)
end

hinf(r) = (p = (; (k => Float64(r[k]) for k in keys(par_0))...); AM.infty_h(p.RMP, p))
gr_A = Vector{Vector{Float64}}(); gr_g = Vector{Vector{Float64}}()
for t in 1:30
    d = near(t); push!(gr_A, [log(d.g_Na[i] * hinf(d[i, :])) for i in 1:nrow(d)]); push!(gr_g, log.(d.g_Na))
end
function icc(gr)
    ni = length.(gr); N = sum(ni); gm = mean(reduce(vcat, gr)); mu = mean.(gr)
    msb = sum(ni .* (mu .- gm) .^ 2) / 29; msw = sum(sum((g .- mean(g)) .^ 2) for g in gr) / (N - 30); n0 = (N - sum(ni .^ 2) / N) / 29
    (sqrt(max((msb - msw) / n0, 0)), sqrt(msw), max((msb - msw) / (msb + (n0 - 1) * msw), 0))
end
println("\n2. rest-available Na conductance")
for (lab, gr) in (("log g_Na                                 ", gr_g), ("log[g_Na * h_inf(RMP)] (rest-available)", gr_A))
    b, w, i = icc(gr); @printf("   %s between-trace SD %.2f, within-trace SD %.2f, ICC %.2f\n", lab, b, w, i)
end
A = [median(g) for g in gr_A]; rg = Xoshiro(2)
rho_r = sp(A, rmp); _, pA = perm_p(gnum, A, n=50_000)
@printf("   vs RMP: rho=%+.2f ; genotype trend rho=%+.2f, permutation p=%.3f\n", rho_r, sp(gnum, A), pA)
function ci(a, b)
    xa = A[gl .== a]; xb = A[gl .== b]; est = exp(mean(xb) - mean(xa))
    bs = [exp(mean(rand(rg, xb, length(xb))) - mean(rand(rg, xa, length(xa)))) for _ in 1:10_000]; (est, quantile(bs, 0.025), quantile(bs, 0.975))
end
for (a, b) in (("WT", "EPN"), ("WT", "P")); @printf("   %s/%s ratio %.2f [%.2f, %.2f]\n", b, a, ci(a, b)...); end
@printf("   between-trace SD of log(rest-available conductance) within genotype: %s\n", join([@sprintf("%s %.2f", g, std(A[gl .== g])) for g in ("WT", "P", "EPN")], "  "))
