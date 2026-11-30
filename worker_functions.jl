# worker_functions.jl
#
# Top-level worker functions for distributed pmap.
# Included @everywhere in main.jl AFTER workers are added, so each worker
# has these definitions in its own top-level world (Julia 1.12 requirement).

# Loaded here (a top-level include, so `import` is legal) rather than in main.jl's
# @everywhere block (inside a function, where `import` is a syntax error). Workers
# need ProgressMeter present so they can deserialise progress_pmap's wrapper
# closure, whose type lives in the ProgressMeter module.
import ProgressMeter
using Distributed

function fit_trace(task)
    p0, bounds, trace, time, name, opn, use_gpu, num_traj = task[1:8]
    gpar = length(task) >= 9 ? task[9] : nothing      # precomputed GPU global result, if any
    redirect_stdout(devnull) do
        ap     = ActionPotentialModel.ActionPotential(p0, trace, time, name=name)
        result = ActionPotentialModel.optimize!(ap, opn; bounds=bounds, use_gpu=use_gpu,
                                                num_trajectories=num_traj, global_par=gpar)
        # Model-free features (dV/dt_max etc.) from the EXPERIMENTAL trace — these
        # are the robust, identifiable observables for the genotype comparison
        # (fitted g_Na is non-identifiable; see report.jmd Critical Findings).
        feats  = ActionPotentialModel.extract_ap_features(ap; use_experimental=true)
        return (
            name           = name,
            params         = result["par"],
            value          = result["value"],
            convergence    = result["convergence"],
            RMP            = ap.params.RMP,
            final_stim_d   = ap.stim_d,
            final_stim_dim = ap.stim_dim,
            final_tot_wait = ap.tot_wait,
            features       = feats
        )
    end
end

function run_group_fit(task)
    tbl, grp, indiv, seed_p, bounds, trace, time, opn, use_gpu, num_traj = task[1:10]
    gpar = length(task) >= 11 ? task[11] : nothing    # precomputed GPU global result, if any
    redirect_stdout(devnull) do
        ap     = ActionPotentialModel.ActionPotential(seed_p, trace, time,
                                                      name="T$tbl-G$grp-I$indiv")
        result = ActionPotentialModel.optimize!(ap, opn; bounds=bounds, use_gpu=use_gpu,
                                                num_trajectories=num_traj, global_par=gpar)
        # use_experimental=true: feat_* must come from the REAL recording (ap.AP_val),
        # not the fitted simulated trace (ap.Vs) -- see analysis/model_free_features_real_traces.jl.
        # ap.Vs depends on this fit's Sobol-randomised nuisance-parameter draw, so without
        # this flag feat_* would vary table-to-table for the SAME real individual, which
        # contradicts the "model-free, measured directly from the trace" premise these
        # features are used for (report.jmd, Statistical Modelling).
        feats  = ActionPotentialModel.extract_ap_features(ap; use_experimental=true)

        res = Dict{Symbol, Any}(pairs(result["par"]))
        res[:tbl]      = tbl
        res[:group_id] = grp
        res[:indiv]    = indiv
        res[:score]    = result["value"]

        if !isnothing(feats)
            for (k, v) in pairs(feats)
                res[Symbol("feat_", k)] = v
            end
        end
        return res
    end
end

# ---------------------------------------------------------------------------
# Two-stage GPU pipeline
#
#   stage 1 (main process, owns the GPU): find_foot! + batched differential
#           evolution + CMA-ES on the GPU  ->  a global-search parameter set
#   stage 2 (distributed workers): exact-CPU Nelder-Mead refinement + features
#
# Stage 2 of fit i runs on the workers WHILE stage 1 of fit i+1 runs on the GPU,
# so the GPU and all CPU cores stay busy. find_foot! is deterministic, so
# stage 2 simply recomputes it instead of shipping the whole ActionPotential.
# ---------------------------------------------------------------------------
function _gpu_stage(seed_p, bounds, trace, time, name, opn, num_traj)
    # No redirect_stdout here: stage 1 runs on several threads at once and
    # redirect_stdout is process-global. Everything below has a quiet/verbose=false switch.
    ap = ActionPotentialModel.ActionPotential(seed_p, trace, time, name=name)
    ActionPotentialModel.find_foot!(ap; quiet=true)
    g = ActionPotentialModel.gpu_global_search!(ap, opn; eval_budget=num_traj, range=0.9,
                                                bounds=bounds, verbose=false)
    return g["par"]
end

function gpu_stage_trace(task)
    p0, bounds, trace, time, name, opn, _, num_traj = task[1:8]
    return _gpu_stage(p0, bounds, trace, time, name, opn, num_traj)
end

function gpu_stage_group(task)
    _, _, _, seed_p, bounds, trace, time, opn, _, num_traj = task[1:10]
    return _gpu_stage(seed_p, bounds, trace, time, "gpu-stage", opn, num_traj)
end

function gpu_two_stage_map(stage1::Function, fit_fn::Function, tasks; progress=nothing,
                           concurrency::Int = parse(Int, get(ENV, "AP_GPU_CONCURRENCY", "2")))
    # Measured (analysis/gpu_kernel_validation.jl, bench notes in report.jmd): kernels from
    # different CUDA streams do NOT overlap on this GPU, so concurrency does not add GPU
    # throughput. A small value (2) still lets one fit's host-side work (DE operators,
    # CPU re-scoring) overlap another fit's kernel launches.
    n       = length(tasks)
    results = Vector{Any}(undef, n)
    pool    = WorkerPool(workers())   # workers() == [1] when no extra processes were added
    ready   = Channel{Tuple{Int,Any}}(n)
    sem     = Base.Semaphore(concurrency)
    producer = @async try
        @sync for (i, t) in enumerate(tasks)
            Base.acquire(sem)
            Threads.@spawn try
                put!(ready, (i, stage1(t)))
            finally
                Base.release(sem)
            end
        end
    finally
        close(ready)
    end
    @sync for (i, gpar) in ready                      # dispatch polishes as GPU results arrive
        @async begin
            results[i] = remotecall_fetch(fit_fn, pool, (tasks[i]..., gpar))
            isnothing(progress) || ProgressMeter.next!(progress)
        end
    end
    wait(producer)
    return results
end
