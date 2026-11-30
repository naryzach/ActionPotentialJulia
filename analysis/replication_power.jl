# analysis/replication_power.jl
#
# How many traces per genotype would a confirmatory study need to detect the one lead
# found in harmonized_features.jl / lead_scan.jl — the voltage at the steepest point
# of the upstroke (V_at_maxdvdt), ordered WT < P < EPN? Simulation-based power for a
# two-sample permutation/t comparison of EPN vs WT, using the observed between-trace
# SD and two effect sizes: the raw difference and the (roughly halved) difference left
# after adjusting for the acquisition-batch confound.
#
# Run from the project root:  julia --project=. analysis/replication_power.jl
using CSV, DataFrames, Statistics, Random, Printf
const _ROOT = dirname(@__DIR__)
rows = CSV.read(joinpath(@__DIR__, "harmonized_features.csv"), DataFrame)
x = Float64.(rows.V_at_maxdvdt); g = String.(rows.group)
sd_within = sqrt(mean([var(x[g .== k]) for k in ("WT", "P", "EPN")]))
d_raw = mean(x[g .== "EPN"]) - mean(x[g .== "WT"])
@printf("V_at_maxdvdt: pooled within-genotype SD = %.2f mV; observed EPN-WT = %+.2f mV (Cohen d = %.2f)\n", sd_within, d_raw, d_raw / sd_within)

Random.seed!(1)
# complementary error function (Abramowitz & Stegun 7.1.26, |error| < 1.5e-7) — avoids a SpecialFunctions dependency
function erfc(x)
    z = abs(x); t = 1 / (1 + 0.3275911z)
    y = 1 - (((((1.061405429t - 1.453152027)t) + 1.421413741)t - 0.284496736)t + 0.254829592) * t * exp(-z * z)
    return x >= 0 ? 1 - y : 1 + y
end
welch_p(a, b) = begin             # normal approx. to Welch t (adequate for n >= 8)
    t = (mean(a) - mean(b)) / sqrt(var(a)/length(a) + var(b)/length(b))
    erfc(abs(t) / sqrt(2))
end
function power(delta, sd, n; reps=4000, alpha=0.05)
    hits = 0
    for _ in 1:reps
        a = sd .* randn(n); b = delta .+ sd .* randn(n)
        hits += welch_p(a, b) < alpha
    end
    hits / reps
end
println("\nPower (two-sided α=0.05) for EPN vs WT with n traces per genotype:")
@printf("%8s | %s\n", "n/group", join([@sprintf("Δ=%4.1f mV", d) for d in (d_raw, d_raw/2, d_raw/3)], " | "))
for n in (10, 15, 20, 30, 40, 60, 80)
    @printf("%8d | %s\n", n, join([@sprintf("%9.2f ", power(d, sd_within, n)) for d in (d_raw, d_raw/2, d_raw/3)], " | "))
end
for (lab, d) in (("raw Δ", d_raw), ("Δ/2 (≈ batch-adjusted)", d_raw/2), ("Δ/3", d_raw/3))
    n80 = 2 * (1.96 + 0.8416)^2 * (sd_within / d)^2
    @printf("n/group for 80%% power, %-22s: ≈ %.0f\n", lab, ceil(n80))
end
