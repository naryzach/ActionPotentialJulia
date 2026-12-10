# analysis/vclamp_real.jl
#
# Voltage-driven (conducted-AP) regression on the 30 real traces: per-trace fit over all gate
# kinetics (GPU DE, several seeds), peak sodium current per capacitance, residual relative to the
# noise level, and genotype tests. Also compares with the model-free current  tau V'' - V'.
#
# Run from the project root:  julia -t 8 --project=. analysis/vclamp_real.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Printf, LinearAlgebra, Random, CUDA, Plots, Serialization
const DT = 0.02
for f in ("conduction_common.jl", "gpu_de_native.jl", "vclamp.jl")
    include(joinpath(_ROOT, "analysis", f))
end

traces = load_all()
H = [harmonise(tr.t, tr.v, tr.dt) for tr in traces]
preps = [vc_prep(th, vh) for (th, vh) in H]
d = VCData(preps)
g = [tr.group for tr in traces]; fine = [tr.dt < 0.01 for tr in traces]
@printf("noise sigma (mV): fine median %.3f, coarse median %.3f\n", median([p.sigma for p in preps[fine]]), median([p.sigma for p in preps[.!fine]]))

# several independent searches; keep the best per trace
runs = [vc_de_native(d; NP=8000, gens=400, seed=s) for s in 1:4]
best = [runs[argmin([r[j].score for r in runs])][j] for j in 1:30]
spread = [maximum(r[j].score for r in runs) - minimum(r[j].score for r in runs) for j in 1:30]
inaspread = [std(log(r[j].I_Na) for r in runs) for j in 1:30]
@printf("search reproducibility over 4 seeds: median score spread %.2f nats; median SD(log I_Na) %.4f\n", median(spread), median(inaspread))
mf = [conducted(th, vh; m=5) for (th, vh) in H]

df = DataFrame(group=g, name=[tr.name for tr in traces], dt=[tr.dt for tr in traces], I_Na=[b.I_Na for b in best],
               I_in_modelfree=[m.I_in for m in mf], g_Na_h=[b.gNa_h for b in best], g_Na=[b.g_Na for b in best],
               g_K=[b.g_K for b in best], g_L=[b.g_L for b in best], h0=[b.h0 for b in best],
               tau_foot=[p.tau for p in preps], tau_scale=[b.theta[14] for b in best], phi=[exp(b.theta[15]) for b in best],
               resid_ratio=[b.resid_ratio for b in best], sigma=[p.sigma for p in preps], noise_vs_white=[p.vy / p.vy_white for p in preps])
CSV.write(joinpath(@__DIR__, "vclamp_real.csv"), df)
serialize(joinpath(@__DIR__, "vclamp_real.jls"), (best=best, runs=runs))
println()
show(stdout, MIME("text/plain"), select(df, :group, :name, :I_Na, :I_in_modelfree, :g_Na_h, :g_K, :resid_ratio, :tau_scale, :phi, :noise_vs_white)); println()
@printf("\nresidual / noise: median %.2f   25-75%% %.2f-%.2f   fine %.2f  coarse %.2f   > 2x noise in %d of 30 traces\n",
        median(df.resid_ratio), quantile(df.resid_ratio, .25), quantile(df.resid_ratio, .75), median(df.resid_ratio[fine]),
        median(df.resid_ratio[.!fine]), sum(df.resid_ratio .> 2))
@printf("log I_Na(fit) vs log I_in(model-free): correlation %.3f, median ratio %.2f\n", cor(log.(df.I_Na), log.(df.I_in_modelfree)), median(df.I_Na ./ df.I_in_modelfree))

Random.seed!(20261209); const NPERM = 200_000
function perm(y, gl, a, b)
    m = (gl .== a) .| (gl .== b); xx = y[m]; gg = gl[m]; obs = mean(xx[gg .== b]) - mean(xx[gg .== a]); s = copy(gg); c = 0
    for _ in 1:NPERM; shuffle!(s); c += abs(mean(xx[s .== b]) - mean(xx[s .== a])) >= abs(obs) - 1e-12; end
    exp(obs), c / NPERM
end
ci(y, gl, a, b; B=20000) = (rng = Xoshiro(7); xa = y[gl .== a]; xb = y[gl .== b];
    d_ = [mean(rand(rng, xb, length(xb))) - mean(rand(rng, xa, length(xa))) for _ in 1:B]; exp.(quantile(d_, [0.025, 0.975])))
println("\n=== genotype comparisons of peak sodium current per capacitance (log scale) ===")
for (nm, x) in (("fit I_Na", df.I_Na), ("model-free I_in", df.I_in_modelfree), ("g_Na*h(rest)", df.g_Na_h))
    y = log.(x)
    sdw = sqrt(mean([var(y[g .== k]) for k in ("WT", "P", "EPN")]))
    @printf("%-16s geom.mean WT %.0f  P %.0f  EPN %.0f | within-group SD(log) %.2f\n", nm,
            exp(mean(y[g .== "WT"])), exp(mean(y[g .== "P"])), exp(mean(y[g .== "EPN"])), sdw)
    for b in ("P", "EPN")
        r, p = perm(y, g, "WT", b); c = ci(y, g, "WT", b)
        mf_ = fine; r2, p2 = perm(y[mf_], g[mf_], "WT", b)
        @printf("      %-3s/WT ×%.2f [95%% CI %.2f-%.2f] p=%.4f   | 200 kHz recordings only: ×%.2f p=%.3f (n=%d vs %d)\n",
                b, r, c[1], c[2], p, r2, p2, sum((g .== b) .& fine), sum((g .== "WT") .& fine))
    end
end

# figure: data current (weak form) and fitted components for a few traces
function model_current(theta, pr, gNa, gK, gL; nsub=2)
    lM1, M2, M6, M7, lH1, H3, H4, H5, H6, lN1, N2, N6, N7, tsc, lphi = theta
    M1 = exp(lM1); H1 = exp(lH1); N1 = exp(lN1); phi = exp(lphi)
    ENa = VC_ENa; EK = VC_EK; Vr = pr.Vr
    rates(v) = (N1 * _vsoftplus(v - N2), exp((v + N7) / N6), M1 * _vsoftplus(v - M2), exp((v + M7) / M6), H1 * exp((v + H6) / H3), 1 / (1 + exp((v + H4) / H5)))
    an, bn, am, bm, ah, bh = rates(Vr); ng = an / (an + bn); mg = am / (am + bm); hg = ah / (ah + bh)
    bNa = mg^3 * hg * (Vr - ENa); bK = ng^4 * (Vr - EK)
    nT = pr.n; iNa = zeros(nT); iK = zeros(nT); iL = zeros(nT); prev = Vr
    for t in 1:nT
        for k in 1:nsub
            vm = prev + (pr.V[t] - prev) * (k - 0.5) / nsub; an, bn, am, bm, ah, bh = rates(vm); hs = DT * phi / nsub
            ng = an / (an + bn) + (ng - an / (an + bn)) * exp(-hs * (an + bn))
            mg = am / (am + bm) + (mg - am / (am + bm)) * exp(-hs * (am + bm))
            hg = ah / (ah + bh) + (hg - ah / (ah + bh)) * exp(-hs * (ah + bh))
        end
        prev = pr.V[t]
        iNa[t] = gNa * (mg^3 * hg * (pr.V[t] - ENa) - bNa); iK[t] = gK * (ng^4 * (pr.V[t] - EK) - bK); iL[t] = gL * (pr.V[t] - Vr)
    end
    sm(x) = [(i <= VC_K || i > nT - VC_K) ? NaN : dot(pr.a, @view x[i-VC_K:i+VC_K]) for i in 1:nT]
    y = [(i <= VC_K || i > nT - VC_K) ? NaN : pr.tau * tsc * pr.D2[i] - pr.D1[i] for i in 1:nT]
    (t=(0:nT-1) .* DT, y=y, Na=sm(iNa), K=sm(iK), L=sm(iL), tot=sm(iNa .+ iK .+ iL))
end
pick = [findfirst(==(k), g) + o for (k, o) in (("WT", 1), ("WT", 6), ("P", 0), ("P", 5), ("EPN", 3), ("EPN", 7))]
plts = map(pick) do j
    b = best[j]; mc = model_current(b.theta, preps[j], b.g_Na, b.g_K, b.g_L)
    p1 = plot(mc.t, mc.y, label="data: tau V'' - V'", lw=3, alpha=0.45, color=:black, title="$(g[j]) $(traces[j].name)", titlefontsize=8,
              xlabel="ms", ylabel="I/C (mV/ms)", legend=:bottomright, legendfontsize=6)
    plot!(p1, mc.t, mc.tot, label="fit total", color=:red, lw=1.5)
    plot!(p1, mc.t, mc.Na, label="Na", color=:blue, ls=:dash); plot!(p1, mc.t, mc.K, label="K", color=:green, ls=:dash)
    plot!(p1, mc.t, mc.L, label="leak", color=:gray, ls=:dot)
    p1
end
savefig(plot(plts...; layout=(3, 2), size=(1100, 950)), joinpath(@__DIR__, "vclamp_real_fits.png"))
println("figure: analysis/vclamp_real_fits.png")
