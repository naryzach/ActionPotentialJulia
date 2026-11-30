# analysis/classification.jl
#
# How well can a trace's genotype (WT / P / EPN) be predicted, honestly?
#
# * Outer leave-one-trace-out CV; EVERYTHING data-dependent happens inside the training fold:
#   standardisation, ANOVA-F feature ranking, and the choice of how many features to keep
#   (inner leave-one-out over k in {1,2,3,5,all}).
# * Three simple classifiers: nearest centroid, shrinkage LDA, 3-nearest-neighbour.
# * Feature sets: harmonised shape features; the same + acquisition sampling interval;
#   sampling interval ALONE (the confound baseline — how much "accuracy" the acquisition
#   cohort gives for free); fitted HH parameters; shape + fitted parameters.
# * Uncertainty: Wilson 95% interval on accuracy (n=30), a bootstrap-over-traces interval
#   of the LOO accuracy, and a label-permutation null that reruns the WHOLE nested
#   pipeline on shuffled labels (p-value + null 95th percentile).
# * Confound control: classification within acquisition strata (P vs EPN among 50 kHz
#   traces; WT vs P among 200 kHz traces).
#
# Run from the project root:  julia -t 8 --project=. analysis/classification.jl
using CSV, DataFrames, Statistics, Random, Printf, LinearAlgebra
const _ROOT = dirname(@__DIR__)
const NPERM = 300

H = CSV.read(joinpath(@__DIR__, "harmonized_features.csv"), DataFrame)
cls = Dict("WT" => 1, "P" => 2, "EPN" => 3); names3 = ["WT", "P", "EPN"]
y = [cls[g] for g in H.group]
fine = Float64.(H.dt_orig .< 0.01)

# fitted HH parameters from the latest per-trace fits, matched by trace name
P = vcat([CSV.read(joinpath(_ROOT, "Parameter_Files", "Trace", "latest", "Atratus_$(g)_trace_parameters.csv"), DataFrame) for g in ("WT", "P", "EPN")]...)
P.name = strip.(String.(P.name)); idx = [findfirst(==(strip(String(n))), P.name) for n in H.name]
@assert all(!isnothing, idx) "trace names must match between feature and parameter tables"
Pm = P[idx, :]
shape_cols = [:max_dvdt, :V_at_maxdvdt, :min_dvdt, :t_maxdvdt, :t_peak, :APD50, :amplitude, :V_peak, :AHP, :RMP,
              :max_dvdt_norm, :repol_ratio, :V_thr10, :t_thr10]
shape_cols = [c for c in shape_cols if all(isfinite, H[!, c])]
par_cols   = [:N_7, :N_6, :M_6, :M_7, :M_1, :M_2, :g_Na, :g_K]
Fshape = Matrix{Float64}(H[:, shape_cols]); Fpar = Matrix{Float64}(Pm[:, par_cols])
sets = [("shape features (14)", Fshape),
        ("shape + sampling interval", hcat(Fshape, fine)),
        ("sampling interval ALONE (confound baseline)", reshape(fine, :, 1)),
        ("fitted HH parameters (8)", Fpar),
        ("shape + fitted parameters", hcat(Fshape, Fpar))]
println("shape features used: ", shape_cols)

# ---------------------------------------------------------------- classifiers
function anovaF(x, y, K)
    gm = mean(x); ssb = 0.0; ssw = 0.0
    for c in 1:K
        v = x[y .== c]; isempty(v) && continue
        ssb += length(v) * (mean(v) - gm)^2; ssw += sum(abs2, v .- mean(v))
    end
    ssb / max(ssw, eps())
end
function fit_predict(Xtr, ytr, Xte, method::Symbol, k::Int, K::Int)
    mu = vec(mean(Xtr, dims=1)); sd = vec(std(Xtr, dims=1)); sd[sd .< 1e-12] .= 1.0
    Z  = (Xtr .- mu') ./ sd'; Zt = (Xte .- mu') ./ sd'
    if size(Z, 2) > 1
        sel = sortperm([anovaF(Z[:, j], ytr, K) for j in 1:size(Z, 2)], rev=true)[1:min(k, size(Z, 2))]
        Z = Z[:, sel]; Zt = Zt[:, sel]
    end
    classes = sort(unique(ytr))
    if method == :centroid
        C = [vec(mean(Z[ytr .== c, :], dims=1)) for c in classes]
        return [classes[argmin([norm(Zt[i, :] .- c) for c in C])] for i in 1:size(Zt, 1)]
    elseif method == :lda
        d = size(Z, 2); C = [vec(mean(Z[ytr .== c, :], dims=1)) for c in classes]
        R = vcat([Z[ytr .== c, :] .- C[j]' for (j, c) in enumerate(classes)]...)
        S = (R' * R) / max(size(R, 1) - length(classes), 1)
        S = 0.7 .* S .+ 0.3 .* Matrix(I, d, d) .* max(tr(S) / d, 1e-9)          # shrinkage toward spherical
        Si = inv(S); pri = [log(count(==(c), ytr) / length(ytr)) for c in classes]
        return [classes[argmax([-0.5 * dot(Zt[i, :] .- C[j], Si * (Zt[i, :] .- C[j])) + pri[j] for j in eachindex(classes)])] for i in 1:size(Zt, 1)]
    else # :knn (k=3, Euclidean)
        out = Int[]
        for i in 1:size(Zt, 1)
            d = [norm(Zt[i, :] .- Z[j, :]) for j in 1:size(Z, 1)]; nn = sortperm(d)[1:min(3, length(d))]
            votes = zeros(Int, maximum(classes)); for j in nn; votes[ytr[j]] += 1; end
            push!(out, argmax(votes))
        end
        return out
    end
end
function inner_acc(X, y, method, k, K)
    n = size(X, 1); c = 0
    for i in 1:n
        tr = [j for j in 1:n if j != i]
        c += fit_predict(X[tr, :], y[tr], X[i:i, :], method, k, K)[1] == y[i]
    end
    c / n
end
function nested_loo(X, y, method, K)
    n = size(X, 1); d = size(X, 2)
    ks = d == 1 ? [1] : sort(unique(min.([1, 2, 3, 5, d], d)))
    pred = zeros(Int, n)
    for i in 1:n
        tr = [j for j in 1:n if j != i]
        bk = ks[1]; ba = -1.0
        for k in ks
            a = inner_acc(X[tr, :], y[tr], method, k, K); a > ba + 1e-12 && (ba = a; bk = k)
        end
        pred[i] = fit_predict(X[tr, :], y[tr], X[i:i, :], method, bk, K)[1]
    end
    pred
end
wilson(p, n; z=1.96) = (c = (p + z^2 / 2n) / (1 + z^2 / n); h = z * sqrt(p * (1 - p) / n + z^2 / 4n^2) / (1 + z^2 / n); (c - h, c + h))
balacc(pred, y, K) = mean([mean(pred[y .== c] .== c) for c in 1:K if any(y .== c)])

function evaluate(X, y, method, K; nperm=NPERM, seed=1)
    pred = nested_loo(X, y, method, K); acc = mean(pred .== y); n = length(y)
    null = zeros(nperm)
    Threads.@threads for p in 1:nperm
        rng = Random.Xoshiro(seed * 100_000 + p); ys = shuffle(rng, y)
        null[p] = mean(nested_loo(X, ys, method, K) .== ys)
    end
    rng = Random.Xoshiro(seed); boots = [mean((pred .== y)[rand(rng, 1:n, n)]) for _ in 1:2000]
    (acc=acc, bal=balacc(pred, y, K), wilson=wilson(acc, n), boot=(quantile(boots, 0.025), quantile(boots, 0.975)),
     p=(1 + count(>=(acc - 1e-12), null)) / (nperm + 1), null95=quantile(null, 0.95), pred=pred)
end

println("\nmajority-class baseline accuracy: ", round(maximum([count(==(c), y) for c in 1:3]) / length(y), digits=3),
        "   (class sizes WT/P/EPN = ", join([count(==(c), y) for c in 1:3], "/"), ")\n")
@printf("%-46s %-9s %5s %6s  %-15s %-15s %6s %7s\n", "feature set", "method", "acc", "bal.", "Wilson 95% CI", "bootstrap 95%", "perm p", "null95")
results = Dict{Tuple{String,Symbol},Any}()
for (nm, X) in sets, method in (:centroid, :lda, :knn)
    r = evaluate(X, y, method, 3); results[(nm, method)] = r
    @printf("%-46s %-9s %5.3f %6.3f  [%.2f, %.2f]    [%.2f, %.2f]    %6.3f %7.3f\n", nm, string(method), r.acc, r.bal, r.wilson..., r.boot..., r.p, r.null95)
    flush(stdout)
end

# confusion matrix for the best honest (non-confound) configuration
cands = [(k, v) for (k, v) in results if !occursin("sampling", k[1]) || occursin("shape + sampling", k[1])]
best  = argmax(k -> results[k].acc, [k for (k, _) in cands])
@printf("\nConfusion matrix (rows = true, cols = predicted) for '%s' / %s:\n", best[1], best[2])
cm = zeros(Int, 3, 3); for (t, p) in zip(y, results[best].pred); cm[t, p] += 1; end
println("          ", join([@sprintf("%5s", n) for n in names3], " "))
for i in 1:3; println(@sprintf("%-9s ", names3[i]), join([@sprintf("%5d", cm[i, j]) for j in 1:3], " "), @sprintf("   recall %.2f", cm[i, i] / sum(cm[i, :]))); end

# ---------------------------------------------------------------- strata
println("\nWithin acquisition strata (feature selection + k chosen inside the folds; shape features, shrinkage LDA / centroid):")
for (lab, m, a, b) in (("50 kHz traces only: P vs EPN", fine .== 0, 2, 3), ("200 kHz traces only: WT vs P", fine .== 1, 1, 2))
    sel = m .& ((y .== a) .| (y .== b)); Xs = Fshape[sel, :]; ys = [yy == a ? 1 : 2 for yy in y[sel]]
    for method in (:centroid, :lda)
        r = evaluate(Xs, ys, method, 2; nperm=200, seed=7)
        @printf("  %-30s n=%2d (%d/%d) %-9s acc %.3f  Wilson [%.2f, %.2f]  perm p=%.3f  (null 95th pct %.2f; majority %.2f)\n",
                lab, length(ys), count(==(1), ys), count(==(2), ys), string(method), r.acc, r.wilson..., r.p, r.null95, max(count(==(1), ys), count(==(2), ys)) / length(ys))
    end
end
