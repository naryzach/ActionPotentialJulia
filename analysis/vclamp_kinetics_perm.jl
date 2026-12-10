# analysis/vclamp_kinetics_perm.jl
#
# Do traces of the same genotype share channel kinetics more than traces in general?
# For a partition of the 30 conducted APs into groups, fit ONE kinetic set per group (per-trace
# temperature and conductances free) and add up the negative log-likelihoods. Compare the genotype
# partition with partitions whose labels are permuted WITHIN recording batch (200 kHz / 50 kHz), so
# that batch composition is held fixed. Same test for the batch partition itself.
#
# Run from the project root:  julia -t 8 --project=. analysis/vclamp_kinetics_perm.jl [nperm]
ENV["GKSwstype"] = "100"
const _ROOT = dirname(@__DIR__); cd(_ROOT)
include(joinpath(_ROOT, "config.jl")); include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel; const AM = ActionPotentialModel
using CSV, DataFrames, Statistics, Printf, LinearAlgebra, Random, CUDA, Serialization
const DT = 0.02
for f in ("conduction_common.jl", "gpu_de_native.jl", "vclamp.jl", "vclamp_shared.jl")
    include(joinpath(_ROOT, "analysis", f))
end
const NPERM = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 40
const GRID = exp.(range(-0.8, 0.8, length=17))

traces = load_all(); H = [harmonise(tr.t, tr.v, tr.dt) for tr in traces]
const PREPS = [vc_prep(th, vh) for (th, vh) in H]
const G = [tr.group for tr in traces]; const FINE = [tr.dt < 0.01 for tr in traces]
const CACHE = Dict{Vector{Int},Float64}()

function group_nll(idx)
    get!(CACHE, sort(idx)) do
        d = VCData(PREPS[sort(idx)])
        fit = shared_de(d; NP=2500, gens=900, seed=1, phis=GRID, patience=100, tol=0.02)
        sum(x.nll for x in shared_details(d, fit.theta; phis=GRID))
    end
end
partition_nll(labels) = sum(group_nll(findall(labels .== k)) for k in unique(labels))

function run_test(name, labels, strata; seed=1)
    obs = partition_nll(labels)
    rng = Xoshiro(seed); perm = Float64[]
    for r in 1:NPERM
        lab = copy(labels)
        for s in unique(strata)
            m = findall(strata .== s); lab[m] = labels[shuffle(rng, m)]
        end
        push!(perm, partition_nll(lab))
        r % 10 == 0 && (@printf("  %s: %d/%d permutations, observed %.1f, permuted mean %.1f sd %.1f\n", name, r, NPERM, obs, mean(perm), std(perm)); flush(stdout))
    end
    p = (1 + count(<=(obs), perm)) / (1 + NPERM)
    @printf("RESULT %s: observed total NLL %.1f | permuted mean %.1f (sd %.1f, min %.1f) | z %.2f | permutation p = %.3f\n",
            name, obs, mean(perm), std(perm), minimum(perm), (obs - mean(perm)) / std(perm), p)
    flush(stdout)
    (obs=obs, perm=perm, p=p)
end

t0 = time()
@printf("one kinetic set for all 30: total NLL %.1f\n", group_nll(collect(1:30))); flush(stdout)
r_geno = run_test("genotype (permuted within batch)", String.(G), FINE; seed=11)
r_batch = run_test("recording batch", FINE .|> x -> x ? "200k" : "50k", fill(1, 30); seed=12)
serialize(joinpath(@__DIR__, "vclamp_kinetics_perm.jls"), (genotype=r_geno, batch=r_batch, nperm=NPERM))
@printf("done in %.0f s\n", time() - t0)
