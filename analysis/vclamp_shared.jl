# analysis/vclamp_shared.jl — ONE set of channel kinetics for many conducted APs (GPU).
#
# Per candidate kinetics theta (13 dims) every trace keeps its own conductances (solved by NNLS)
# and its own rate multiplier phi (temperature; grid search). Thread layout:
#   i = (trace-1)*NP*NF + (f-1)*NP + c     (c = candidate, f = phi grid point)
# so each warp is homogeneous in trace length. Aggregation (min over phi, sum over traces) is on
# the GPU. The host runs DE over theta.
const SH_ND = 13

struct SharedEval
    d::VCData
    NP::Int; NF::Int
    lphi::Vector{Float32}
    vy::CuVector{Float32}
    tridx::CuVector{Int32}; pidx::CuVector{Int32}
    P::CuMatrix{Float32}; out::CuMatrix{Float32}
    Pbuf::Matrix{Float32}
end

function shared_setup(d::VCData; NP=3000, phis=exp.(range(-0.7, 0.7, length=9)))
    ntr = length(d.preps); NF = length(phis)
    tridx = CuArray(Int32[j for j in 1:ntr for f in 1:NF for c in 1:NP])
    pidx = CuArray(Int32[(f - 1) * NP + c for j in 1:ntr for f in 1:NF for c in 1:NP])
    Pbuf = Matrix{Float32}(undef, VC_NP, NP * NF)
    SharedEval(d, NP, NF, Float32.(log.(phis)), CuArray(Float32[p.vy for p in d.preps]), tridx, pidx,
               CUDA.zeros(Float32, VC_NP, NP * NF), CUDA.zeros(Float32, 7, ntr * NP * NF), Pbuf)
end

# total NLL for each of the NP candidates (columns of Θ, size 13 x NP)
function shared_nll!(e::SharedEval, Θ::AbstractMatrix; nsub=2)
    NP = e.NP; NF = e.NF; ntr = length(e.d.preps)
    @inbounds for f in 1:NF, c in 1:NP
        col = (f - 1) * NP + c
        for r in 1:13; e.Pbuf[r, col] = Float32(Θ[r, c]); end
        e.Pbuf[14, col] = 1f0; e.Pbuf[15, col] = e.lphi[f]
    end
    copyto!(e.P, e.Pbuf)
    vc_eval(e.d, e.P, e.tridx, e.pidx; nsub=nsub, out=e.out)
    S = reshape(view(e.out, 1, :), NP, NF, ntr)
    best = dropdims(minimum(S; dims=2); dims=2)                      # NP x ntr
    nll = 0.5f0 .* vec(sum(best ./ reshape(e.vy, 1, ntr); dims=2)) ./ Float32(VC_K)
    v = Array(nll)
    map!(x -> isfinite(x) ? x : Inf32, v, v)
    return Float64.(v)
end

# per-trace results (conductances, phi, residual ratio) for one theta
function shared_details(d::VCData, θ::AbstractVector; phis=exp.(range(-0.7, 0.7, length=9)), nsub=2)
    ntr = length(d.preps); NF = length(phis)
    P = Matrix{Float32}(undef, VC_NP, NF)
    for f in 1:NF
        P[1:13, f] .= Float32.(θ[1:13]); P[14, f] = 1f0; P[15, f] = Float32(log(phis[f]))
    end
    tridx = CuArray(Int32[j for j in 1:ntr for f in 1:NF]); pidx = CuArray(Int32[f for j in 1:ntr for f in 1:NF])
    R = Array(vc_eval(d, CuArray(P), tridx, pidx; nsub=nsub))
    map(1:ntr) do j
        p = d.preps[j]
        f = argmin([R[1, (j-1)*NF+f] for f in 1:NF])
        r = Float64.(R[:, (j-1)*NF+f]); nsamp = p.n - 2VC_K
        (phi=phis[f], sse=r[1], g_Na=r[2], g_K=r[3], g_L=r[4], gNa_h=r[5], I_Na=r[6], h0=r[7],
         resid_ratio=r[1] / (nsamp * p.vy), nll=0.5 * r[1] / p.vy / VC_K)
    end
end

function shared_de(d::VCData; NP=3000, gens=600, seed=1, patience=60, tol=0.05, phis=exp.(range(-0.7, 0.7, length=9)),
                   nsub=2, verbose=false, X0=nothing)
    lb, ub = vc_bounds(); lb = lb[1:13]; ub = ub[1:13]
    e = shared_setup(d; NP=NP, phis=phis)
    rng = Xoshiro(seed)
    X = X0 === nothing ? lb .+ (ub .- lb) .* rand(rng, 13, NP) : copy(X0)
    sc = shared_nll!(e, X; nsub=nsub)
    trial = similar(X); hist = [minimum(sc)]; stall = 0
    for g in 1:gens
        order = sortperm(sc); npb = max(2, round(Int, 0.1NP))
        AM._de_trials!(trial, X, order, npb, lb, ub, seed, g)
        ts = shared_nll!(e, trial; nsub=nsub)
        for i in 1:NP
            if ts[i] <= sc[i]; sc[i] = ts[i]; @views X[:, i] .= trial[:, i]; end
        end
        b = minimum(sc); push!(hist, b)
        stall = hist[end-1] - b > tol ? 0 : stall + 1
        verbose && g % 50 == 0 && @printf("    gen %4d  best %.2f  median %.2f\n", g, b, median(sc))
        stall >= patience && break
    end
    i = argmin(sc)
    (theta=X[:, i], nll=sc[i], pop=X, popnll=sc, gens=length(hist) - 1)
end
