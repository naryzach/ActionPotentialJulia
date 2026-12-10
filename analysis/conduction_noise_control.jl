# analysis/conduction_noise_control.jl
#
# conduction_analysis.jl found group differences in conducted-AP current densities, but the traces
# differ in NOISE (block-averaging the 200 kHz recordings halves their noise relative to the 50 kHz
# ones), and peak-type features are biased upward by noise — the sampling-rate confound again.
# Control: bring every trace to the SAME noise level (add white noise up to the 90th-percentile
# baseline noise), average features over many noise realisations, and repeat for several
# Savitzky-Golay window widths. A real genotype difference must survive both.
#
# Run from the project root:  julia -t 8 --project=. analysis/conduction_noise_control.jl
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Random, Printf, LinearAlgebra

const DT = 0.02
include(joinpath(_ROOT, "analysis", "conduction_common.jl"))

traces = load_all()
H = [harmonise(tr.t, tr.v, tr.dt) for tr in traces]
# baseline noise per trace (robust SD of first differences before the foot, /sqrt(2))
noise = map(H) do (th, vh)
    f = foot_fit(th, vh)
    base = vh[1:max(f.i0 - 1, 8)]
    d = diff(base)
    1.4826 * median(abs.(d .- median(d))) / sqrt(2)
end
g = [tr.group for tr in traces]; fine = [tr.dt < 0.01 for tr in traces]
@printf("baseline noise on the 0.02 ms grid (mV): fine traces median %.3f, coarse median %.3f; 90th percentile %.3f\n",
        median(noise[fine]), median(noise[.!fine]), quantile(noise, 0.9))
target = quantile(noise, 0.9)

const KREAL = 40
feat_names = [:tau, :I_in, :max_dvdt, :I_out, :Q_in, :amplitude, :in_per_amp, :APD50]
function eq_features(i, m)
    th, vh = H[i]; f0 = foot_fit(th, vh)
    add = sqrt(max(target^2 - noise[i]^2, 0))
    acc = zeros(length(feat_names)); n = 0
    for k in 1:KREAL
        rng = Xoshiro(hash((i, k)))
        vn = vh .+ add .* randn(rng, length(vh))
        r = conducted(th, vn; m=m)
        r === nothing && continue
        acc .+= [getfield(r, q) for q in feat_names]; n += 1
    end
    acc ./ n
end

Random.seed!(1209); const NPERM = 100_000
function perm_p(x, gl, a, b)
    m = (gl .== a) .| (gl .== b); xx = x[m]; gg = gl[m]; obs = mean(xx[gg .== b]) - mean(xx[gg .== a]); s = copy(gg); c = 0
    for _ in 1:NPERM; shuffle!(s); c += abs(mean(xx[s .== b]) - mean(xx[s .== a])) >= abs(obs) - 1e-12; end
    exp(obs), c / NPERM
end
out = DataFrame()
for m in (3, 5, 8)
    F = Matrix{Float64}(undef, 30, length(feat_names))
    Threads.@threads for i in 1:30; F[i, :] = eq_features(i, m); end
    @printf("\n=== noise-equalised, SG window %.2f ms ===\n", (2m+1)*DT)
    @printf("%-11s %9s %9s %9s | %-16s | %-16s | %-16s | %s\n", "quantity", "WT", "P", "EPN", "EPN/WT (p)", "P/WT (p)", "EPN/WT fine-only", "within SD(log)  rho_fine")
    for (j, q) in enumerate(feat_names)
        x = F[:, j]; ok = isfinite.(x) .& (x .> 0); y = log.(x[ok]); gl = g[ok]; fo = fine[ok]
        e, pE = perm_p(y, gl, "WT", "EPN"); p_, pP = perm_p(y, gl, "WT", "P")
        e2, pE2 = perm_p(y[fo], gl[fo], "WT", "EPN")
        sdw = sqrt(mean([var(y[gl .== k]) for k in ("WT", "P", "EPN")]))
        ranks(z) = (s = sortperm(z); r = zeros(length(z)); r[s] = 1:length(z); r)
        rf = cor(ranks(y), ranks(Float64.(fo)))
        @printf("%-11s %9.3f %9.3f %9.3f | ×%.2f (%.4f)   | ×%.2f (%.4f)   | ×%.2f (%.3f)     | %.2f   %+.2f\n", q,
                exp(mean(y[gl .== "WT"])), exp(mean(y[gl .== "P"])), exp(mean(y[gl .== "EPN"])), e, pE, p_, pP, e2, pE2, sdw, rf)
        push!(out, (window=m, quantity=q, EPN_WT=e, p_EPN=pE, P_WT=p_, p_P=pP, EPN_WT_fine=e2, p_fine=pE2, sd_within=sdw, rho_fine=rf))
    end
end
CSV.write(joinpath(@__DIR__, "conduction_noise_control.csv"), out)
