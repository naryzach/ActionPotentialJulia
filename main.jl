# main.jl
#
# Entry point for the Action Potential analysis pipeline.
#
# ── CPU-only (local, 8 cores) ──────────────────────────────────────────────
#   julia -t 8 main.jl --workflow traces --cores 8
#
# Those commands (and the GPU one below) apply to --model injected. The default,
# --model conducted, treats the recordings as conducted action potentials and uses
# the GPU automatically when there is one:
#   julia -t 8 --project=. main.jl -w traces        # fits + genotype statistics
#
# ── GPU (recommended when a CUDA GPU is available) ────────────────────────
#   julia -t 8 main.jl --workflow traces --cores 8 --gpu
#
# NOTE ON --gpu: the global search runs on a custom CUDA kernel (gpu_kernel.jl):
# fixed-step exponential-integrator Hodgkin-Huxley, SSE scoring inside the
# kernel, one thread per candidate in Float32, driven by a batched differential
# evolution + CMA-ES. A whole 8000-candidate generation costs ~10 ms (CPU:
# ~3-4 ms PER candidate). The main process runs the GPU stage; the --cores
# workers concurrently polish earlier fits with the exact CPU solver
# (Nelder-Mead), so GPU and CPU cores overlap. This replaces the earlier
# DiffEqGPU ensemble grid search, which was ~40x slower than the CPU — see
# report.jmd, "GPU acceleration", and analysis/gpu_vs_cpu_benchmark.jl.
#
# Thread count (-t N) controls @threads parallelism (foot-finding, profile
# likelihood, etc.).  --cores N controls distributed worker count for pmap
# (one independent trace fit per worker).  Both are useful simultaneously:
#   --cores = N_workers for pmap
#   -t N    = threads per worker (default 1 unless you set JULIA_NUM_THREADS)
#
# Human-in-the-loop parameters:
#   Run interactive_sliders.jl in Pluto, click "Export Parameters", and the
#   resulting initial_params.json is loaded automatically here.

using ArgParse, Distributed, Dates, JSON3

# Load core dependencies first so workflow files can `using .ActionPotentialModel`,
# and so worker functions (fit_trace, run_group_fit) exist in an older world than
# the functions that call them — satisfying Julia 1.12 world-age rules.
include("config.jl")
include("ActionPotential.jl")
using .ActionPotentialModel
include("conducted.jl")          # --model conducted (needs ActionPotentialModel)
include("worker_functions.jl")   # defines fit_trace / run_group_fit before callers

include("workflow_read_traces.jl")
include("workflow_group_trace.jl")
include("workflow_report.jl")
include("workflow_conducted.jl")

# ---------------------------------------------------------------------------
# Load optional user-tuned initial parameters (from interactive_sliders.jl)
# ---------------------------------------------------------------------------
function maybe_load_user_params(base_params::NamedTuple)
    json_path = joinpath(pwd(), "initial_params.json")
    isfile(json_path) || return base_params
    println("Found initial_params.json — overriding defaults with user-tuned parameters.")
    raw    = JSON3.read(read(json_path, String))
    merged = Dict{Symbol, Any}()
    for (k, v) in pairs(raw)
        k_sym = Symbol(k)
        if !startswith(String(k_sym), "_") && haskey(base_params, k_sym)
            merged[k_sym] = Float64(v)
        end
    end
    return merge(base_params, NamedTuple(merged))
end

# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------
function parse_commandline()
    s = ArgParseSettings(description="Run Action Potential modeling workflows.")
    @add_arg_table s begin
        "--workflow", "-w"
            help     = "Workflow: 'traces', 'group', or 'report'"
            required = true
        "--model", "-m"
            help     = "'conducted' (default): the recordings are conducted action potentials (see report); " *
                       "'injected': the earlier injected-pulse single-compartment fit"
            default  = "conducted"
        "--effort"
            help     = "--model conducted only: 'default' (about a minute for the 30 recordings on a GPU), " *
                       "'heavy' (3x the replicas, 2.7x the particles, about 10 minutes; steadier available " *
                       "conductance) or 'thorough' (48 posterior copies, about 22 minutes; finds the dominant " *
                       "mode on the few multimodal recordings). See the report."
            default  = "default"
        "--combine"
            help     = "--model conducted only: how the posterior copies of a recording are combined " *
                       "(default: '$(ConductedAP.DEFAULT_COMBINE)'): " *
                       "'window' (copies whose evidence is within 12 log units of the best copy's count equally), " *
                       "'mode' (copies that found the same mode count equally, modes are weighted by their evidence) or " *
                       "'evidence' (the original rule: each copy is weighted by its estimated evidence). See the report."
            default  = String(ConductedAP.DEFAULT_COMBINE)
        "--cores", "-c"
            help     = "Distributed worker processes for pmap (one trace per worker)"
            arg_type = Int
            default  = 4
        "--gpu"
            help     = "Replace the BlackBoxOptim global search with the GPU differential-evolution " *
                       "+ CMA-ES search (requires a CUDA GPU); CPU workers polish concurrently. " *
                       "See gpu_kernel.jl / report.jmd."
            action   = :store_true
        "--trajectories"
            help     = "GPU global-search budget: approximate number of candidate evaluations per trace " *
                       "(default 2_000_000 ≈ 2-3 s on an RTX-class GPU)"
            arg_type = Int
            default  = 2_000_000
    end
    return parse_args(s)
end

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
function main()
    args         = parse_commandline()
    workflow     = args["workflow"]
    cores        = args["cores"]
    use_gpu      = args["gpu"]
    num_traj     = args["trajectories"]
    model        = args["model"]
    model in ("conducted", "injected") || error("--model must be 'conducted' or 'injected'")

    if model == "conducted" && workflow in ["traces", "group"]
        gpu = ConductedAP.CUDA.functional()
        gpu || println("No CUDA GPU found: fitting on the CPU with fewer samples (use -t 8 or more).")
        effort = args["effort"]
        effort in ("default", "heavy", "thorough") || error("--effort must be 'default', 'heavy' or 'thorough'")
        combine = Symbol(args["combine"])
        combine in ConductedAP.COMBINE_RULES || error("--combine must be 'evidence', 'mode' or 'window'")
        workflow == "traces" ? main_conducted_traces(; gpu=gpu, effort=effort, combine=combine) : main_conducted_group()
        println("\nFinished.")
        return
    end

    if use_gpu
        println("GPU mode enabled — GPU global search (~$(num_traj) evaluations/trace), " *
                "CPU workers polish concurrently.")
    end

    if workflow in ["traces", "group"]
        procs_to_add = max(0, cores - 1)
        added_procs  = Int[]

        try
            if procs_to_add > 0
                println("Adding $procs_to_add distributed worker processes...")
                added_procs = addprocs(procs_to_add)
            end
            println("Workers ready: $(nprocs()) total.  Julia threads: $(Threads.nthreads())")

            @everywhere begin
                # Guards prevent double-loading on the main process; workers
                # always hit all three includes since they start with a clean slate.
                # (worker_functions.jl also `import`s ProgressMeter, so workers can
                #  deserialize progress_pmap's wrapper closure.)
                isdefined(Main, :par_0)              || include("config.jl")
                isdefined(Main, :ActionPotentialModel) || include("ActionPotential.jl")
                isdefined(Main, :fit_trace)            || include("worker_functions.jl")
            end
            println("Code loaded on all processes.")

            if workflow == "traces"
                main_read_traces(; use_gpu=use_gpu, num_trajectories=num_traj)
            elseif workflow == "group"
                main_group_trace(; use_gpu=use_gpu, num_trajectories=num_traj)
            end

        catch e
            println("\nError during execution:")
            showerror(stdout, e, catch_backtrace())
            println()
        finally
            if !isempty(added_procs)
                println("\nRemoving $(length(added_procs)) worker processes...")
                rmprocs(added_procs)
            end
        end

    elseif workflow == "report"
        println("\n--- Starting: Report Generation ---")
        main_report()
    else
        println("Unknown workflow '$workflow'. Choose: traces | group | report")
    end

    println("\nFinished.")
end

main()
