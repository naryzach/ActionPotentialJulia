# analysis/conducted_combine_common.jl — rules for combining the posterior copies of one recording, applied offline
# to the draws every copy kept (analysis/conducted_combine_run.jl). Needs CA = ConductedAP in scope.
#
#   E          the original rule: copy weight = estimated evidence Z_i
#   U          all copies equal (the unweighted pool; wrong whenever a poor mode is found more often than a good one)
#   W(delta)   window: the copies whose evidence is within delta log units of the best copy count equally, the rest not at all
#   M(eps,a)   mode-aware: copies within a factor exp(eps) (chained) of each other in the medians of
#              I_Na, g_open, g_avail are one mode; modes are weighted by their evidence (mean of the copies' Z_i);
#              inside a mode a copy gets the weight Z_i^a (a = 0: equal; a = 1: evidence) normalized in the mode
using Statistics, Printf

const QI = (I_Na=1, g_open=2, g_avail=3, g_Na=4, h_rest=5)               # rows of a copy's draw matrix
const QS = (:I_Na, :g_open, :g_avail)                                    # what one AP determines

feats(e, ids) = Float64[log(max(getfield(e.summary[i], q), 1e-9)) for i in ids, q in (:I_Na, :g_open, :g_avail)]

function weights_of(rule, e, ids)
    logz = Float64[e.summary[i].logz for i in ids]
    rule.kind === :E && (w = exp.(logz .- maximum(logz)); return w ./ sum(w))
    rule.kind === :U && return fill(1 / length(ids), length(ids))
    if rule.kind === :W                                   # window: copies within delta log units of the best copy count equally
        w = Float64.(logz .>= maximum(logz) - rule.delta); return w ./ sum(w)
    end
    lab = CA.copy_modes(feats(e, ids), rule.eps); nm = maximum(lab)
    lz = [CA.logmeanexp(logz[lab .== k]) for k in 1:nm]
    wm = exp.(lz .- maximum(lz)); wm ./= sum(wm)
    w = zeros(length(ids))
    for k in 1:nm
        in_k = findall(==(k), lab)
        inner = exp.(rule.alpha .* (logz[in_k] .- maximum(logz[in_k]))); inner ./= sum(inner)
        w[in_k] = wm[k] .* inner
    end
    w
end

function wquant(x, w, ps)
    o = sortperm(x); xs = x[o]; cw = cumsum(w[o]); cw ./= cw[end]
    [xs[min(searchsortedfirst(cw, p), length(xs))] for p in ps]
end

# (median, 5 %, 95 %) of every quantity for the copies `ids` combined by `rule`
function estimate(rule, e, ids)
    w = weights_of(rule, e, ids)
    K = size(e.draws[1], 2)
    ww = repeat(w, inner=K)
    map(QI) do qi
        x = Float64.(vcat((view(e.draws[i], qi, :) for i in ids)...))
        wquant(x, ww, (0.5, 0.05, 0.95))
    end
end

RULES = Any[(name="E (original)", kind=:E), (name="U (equal)", kind=:U)]
for eps in (0.25, 0.47, 0.8), a in (0.0, 0.5, 1.0)
    push!(RULES, (name=@sprintf("M(eps=%.2f, a=%.1f)", eps, a), kind=:M, eps=eps, alpha=a))
end
for d in (6.0, 12.0, 20.0)
    push!(RULES, (name=@sprintf("W(delta=%.0f)", d), kind=:W, delta=d))
end
const MAIN = "M(eps=0.47, a=0.0)"
rule_named(nm) = RULES[findfirst(r -> r.name == nm, RULES)]

# the production function and this file give the same weights
function check_against_production(e, R)
    w1, _ = CA.copy_weights(Float64[e.summary[i].logz for i in 1:R], feats(e, 1:R); rule=:mode, eps=0.47)
    w2 = weights_of(rule_named(MAIN), e, 1:R)
    w3, _ = CA.copy_weights(Float64[e.summary[i].logz for i in 1:R], feats(e, 1:R); rule=:evidence)
    @assert maximum(abs.(w1 .- w2)) < 1e-12 "mode weights: evaluation and production differ"
    @assert maximum(abs.(w3 .- weights_of(rule_named("E (original)"), e, 1:R))) < 1e-12 "evidence weights: evaluation and production differ"
w4, _ = CA.copy_weights(Float64[e.summary[i].logz for i in 1:R], feats(e, 1:R); rule=:window, delta=12.0)
@assert maximum(abs.(w4 .- weights_of(rule_named("W(delta=12)"), e, 1:R))) < 1e-12 "window weights: evaluation and production differ"
end

const DESIGNS = [(r=4, label="4 copies (default effort)"), (r=12, label="12 copies (heavy)"), (r=24, label="24 copies"), (r=48, label="48 copies (thorough)")]
blocks_of(r, R) = [((b - 1) * r + 1):(b * r) for b in 1:(R ÷ r)]
