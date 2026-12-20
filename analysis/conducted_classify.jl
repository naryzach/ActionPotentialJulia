# analysis/conducted_classify.jl
#
# How well can the genotype (WT / P / EPN) be recovered from what the conducted-AP fit measures?
# Leave-one-out accuracy of a shrinkage linear discriminant on per-recording features, compared with
# (1) the majority-class rate, (2) a classifier that only knows the acquisition batch (sampling
# interval), and (3) a permutation null in which the genotype labels are shuffled WITHIN each batch, so
# any accuracy above it cannot come from the batch alone.
#
# Run from the project root:  julia --project=. analysis/conducted_classify.jl
using CSV, DataFrames, Statistics, Printf, LinearAlgebra, Random

const _ROOT = dirname(@__DIR__)
tab = CSV.read(joinpath(_ROOT, "Parameter_Files", "Conducted", "latest", "per_trace.csv"), DataFrame)
y = String.(tab.group); classes = ["WT", "P", "EPN"]; yi = [findfirst(==(c), classes) for c in y]
batch = [d < 0.01 ? 1 : 2 for d in tab.dt]                        # 1 = 200 kHz, 2 = 50 kHz
n = nrow(tab)

feat(sym) = log.(max.(tab[!, sym], 1e-9))
FEATURESETS = [
    "I_Na"                           => [feat(:I_Na)],
    "I_Na, g_open"                   => [feat(:I_Na), feat(:g_open)],
    "I_Na, g_open, g_avail"          => [feat(:I_Na), feat(:g_open), feat(:g_avail)],
    "rest, amplitude, foot tau"      => [tab.rest, tab.amplitude, log.(tab.tau_foot)],
    "all of the above"               => [feat(:I_Na), feat(:g_open), feat(:g_avail), tab.rest, tab.amplitude, log.(tab.tau_foot)],
    "batch only (sampling interval)" => [Float64.(batch)],
]

# shrinkage LDA: pooled within-class covariance shrunk toward its diagonal, equal priors
function lda_loo(X, yi, K; shrink=0.3)
    n, d = size(X); pred = zeros(Int, n)
    for i in 1:n
        tr = setdiff(1:n, i); Xt = X[tr, :]; yt = yi[tr]
        mu = Matrix{Float64}(undef, K, d); S = zeros(d, d)
        for k in 1:K
            idx = findall(==(k), yt); mu[k, :] = isempty(idx) ? mean(Xt; dims=1)[:] : mean(Xt[idx, :]; dims=1)[:]
            for j in idx; r = Xt[j, :] .- mu[k, :]; S .+= r * r'; end
        end
        S ./= max(length(tr) - K, 1); S = (1 - shrink) * S + shrink * Diagonal(diag(S)) + 1e-6I
        sd = sqrt.(diag(S) .+ 1e-12)
        Si = inv(Symmetric(S)); x = X[i, :]
        score = [-0.5 * (x .- mu[k, :])' * Si * (x .- mu[k, :]) for k in 1:K]
        pred[i] = argmax(score)
    end
    pred
end
acc(pred, yi) = mean(pred .== yi)

standardize(X) = (X .- mean(X; dims=1)) ./ (std(X; dims=1) .+ 1e-12)
majority = maximum(count(==(k), yi) for k in 1:3) / n
@printf("n = %d (WT %d, P %d, EPN %d); 200 kHz: %d, 50 kHz: %d; majority-class rate %.2f\n\n", n, count(==(1), yi), count(==(2), yi),
        count(==(3), yi), count(==(1), batch), count(==(2), batch), majority)

# permutation null: shuffle labels within batch
function null_accs(X, yi, batch; nperm=2000, rng=Xoshiro(1))
    out = zeros(nperm)
    for p in 1:nperm
        yp = copy(yi)
        for b in unique(batch); idx = findall(==(b), batch); yp[idx] = yp[idx][randperm(rng, length(idx))]; end
        out[p] = acc(lda_loo(X, yp, 3), yp)
    end
    out
end

@printf("%-34s %9s   %-30s\n", "features", "LOO acc.", "permutation null within batch (mean, 95th pct) -> p")
for (name, cols) in FEATURESETS
    X = standardize(hcat(cols...)); a = acc(lda_loo(X, yi, 3), yi)
    nul = null_accs(X, yi, batch); p = (1 + count(>=(a - 1e-12), nul)) / (1 + length(nul))
    @printf("%-34s %9.2f   %.2f, %.2f -> p = %.3f\n", name, a, mean(nul), quantile(nul, 0.95), p)
end

# binary questions, restricted to the 200 kHz batch where all three genotypes exist (WT vs the rest)
println("\n200 kHz recordings only (WT vs P vs EPN with n = ", join((count(==(k), yi[batch .== 1]) for k in 1:3), " / "), "):")
m = batch .== 1
for (name, cols) in FEATURESETS[1:5]
    X = standardize(hcat(cols...))[m, :]; yy = yi[m]
    a = acc(lda_loo(X, yy, 3), yy)
    nul = null_accs(X, yy, ones(Int, length(yy)); nperm=2000); p = (1 + count(>=(a - 1e-12), nul)) / (1 + length(nul))
    @printf("%-34s %9.2f   %.2f, %.2f -> p = %.3f   (majority %.2f)\n", name, a, mean(nul), quantile(nul, 0.95), p,
            maximum(count(==(k), yy) for k in 1:3) / length(yy))
end
