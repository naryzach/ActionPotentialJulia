# test/runtests.jl
#
# Smoke + regression tests for the HH model core (ActionPotential.jl) and its
# supporting config. These exist to catch exactly the kind of silent drift
# this audit found: report.jmd and README.md described h-gate parameters and
# solver tolerances that no longer matched config.jl/ActionPotential.jl. Encode
# the CURRENT, intended behavior here so future changes to config.jl or the
# scoring/solve internals fail loudly instead of only being caught by manually
# re-reading prose against code.
#
# Run from the project root (after `julia setup.jl` has instantiated the
# project environment):
#   julia --project=. test/runtests.jl

using Test

const _ROOT = dirname(@__DIR__)
cd(_ROOT)
include(joinpath(_ROOT, "config.jl"))
include(joinpath(_ROOT, "ActionPotential.jl"))
using .ActionPotentialModel
const APM = ActionPotentialModel
include(joinpath(_ROOT, "conducted.jl"))
const AM = ActionPotentialModel                       # name used by analysis/cable.jl
include(joinpath(_ROOT, "analysis", "cable.jl"))      # 1-D cable simulator (conducted APs with known truth)
using Random, LinearAlgebra, Statistics
const CA = ConductedAP

@testset "ActionPotentialJulia" begin

    @testset "h-gate calibration (config.jl defaults)" begin
        # Snake-muscle values: Na+ mostly INACTIVATED at rest. This is the
        # opposite of the textbook squid-axon calibration (h_inf ~ 0.75) and is
        # load-bearing — see config.jl's header comment and report.jmd
        # Critical Findings. If this test starts failing after an edit to
        # config.jl, that edit changed the model's resting behavior and
        # report.jmd / README.md's Model Description need to be updated too.
        h_inf_rest = APM.infty_h(par_0.RMP, par_0)
        @test 0.01 < h_inf_rest < 0.06

        # infty_h/infty_m/infty_n must be in [0,1] for any physiological V —
        # they're literal channel-open probabilities.
        for V in -100.0:10.0:60.0
            @test 0.0 <= APM.infty_h(V, par_0) <= 1.0
            @test 0.0 <= APM.infty_m(V, par_0) <= 1.0
            @test 0.0 <= APM.infty_n(V, par_0) <= 1.0
        end
    end

    @testset "stimulus function and its analytic integral" begin
        d, h, dim = 0.64, 54.874, 2.0
        @test APM.stim_function(-1.0, d, h, dim) == 0.0
        @test APM.stim_function(0.0, d, h, dim) == 0.0
        @test APM.stim_function(d, d, h, dim) ≈ h
        @test APM.stim_integral(0.0, d, h, dim) == 0.0
        @test APM.stim_integral(-1.0, d, h, dim) == 0.0
        # stim_integral(T) must equal a fine-step numerical quadrature of
        # stim_function over [0, T].
        T = 0.4
        n = 200_000
        dt_fine = T / n
        numerical = sum(APM.stim_function((i - 0.5) * dt_fine, d, h, dim) * dt_fine for i in 1:n)
        @test isapprox(APM.stim_integral(T, d, h, dim), numerical; rtol=1e-3)
        # Degenerate stim_d must not throw (guards NelderMead simplex excursions
        # into stim_d <= 0 during foot-fitting).
        @test APM.stim_integral(T, -0.1, h, dim) == 0.0
        @test APM.stim_function(T, -0.1, h, dim) == 0.0
    end

    @testset "smooth_max_zero approximates max(0, x)" begin
        for x in (-50.0, -1.0, -0.01, 0.0, 0.01, 1.0, 50.0)
            @test isapprox(APM.smooth_max_zero(x), max(0.0, x); atol=0.2)
        end
        # Must stay finite/non-NaN across a wide range (no overflow in exp).
        @test isfinite(APM.smooth_max_zero(1e6))
        @test isfinite(APM.smooth_max_zero(-1e6))
    end

    @testset "_score_masks / _score_from_masks match the legacy inline computation" begin
        # Regression test for the mask-caching refactor: precomputing masks
        # once (see _score_masks) must give bit-identical scores to the
        # original per-call recomputation (_score_from_trace), for arbitrary
        # inputs — not just the ones exercised by a real fit.
        time_points = collect(0.0:0.02:30.0)
        dt = 0.02
        tot_wait = 10.8
        stabil_time = 10.0
        trace_data_len = 500
        rng_Vs  = -70.0 .+ 40.0 .* sin.(0.3 .* time_points)
        exp_pad = fill(-70.0, length(time_points))

        masks = APM._score_masks(tot_wait, time_points, dt, stabil_time, trace_data_len)
        s_fast = APM._score_from_masks(rng_Vs, masks, exp_pad)
        s_legacy = APM._score_from_trace(rng_Vs, tot_wait, time_points, dt, exp_pad,
                                          stabil_time, trace_data_len)
        @test s_fast == s_legacy

        # Inf/empty short-circuits must agree too.
        @test APM._score_from_masks(Float64[], masks, exp_pad) == Inf
        @test APM._score_from_trace(Float64[], tot_wait, time_points, dt, exp_pad,
                                     stabil_time, trace_data_len) == Inf
        bad_Vs = copy(rng_Vs); bad_Vs[10] = Inf
        @test APM._score_from_masks(bad_Vs, masks, exp_pad) == Inf
    end

    @testset "estimate_rmp / detect_foot_index on a synthetic trace" begin
        dt = 0.02
        n_pre = 100                       # 2 ms flat baseline
        rmp_true = -75.0
        baseline = fill(rmp_true, n_pre)
        upstroke = collect(range(rmp_true, 40.0; length=50))
        repol    = collect(range(40.0, rmp_true; length=200))
        trace = vcat(baseline, upstroke, repol)

        rmp_est = APM.estimate_rmp(trace, dt)
        @test isapprox(rmp_est, rmp_true; atol=1.0)

        fi = APM.detect_foot_index(trace, rmp_true)
        # Foot should land at/near the end of the flat baseline, well before
        # the peak, and strictly after the very start of the trace.
        @test n_pre - 5 <= fi <= n_pre + 5
    end

    @testset "single-trace fit pipeline runs end-to-end on real data" begin
        # Fast smoke test using a REAL recording (not synthetic): find_foot!
        # then a short simulate — confirms the ODE + solver + foot-finding
        # integrate correctly together, without paying for a full multi-
        # thousand-eval optimize! call.
        csv_path = joinpath(data_folder, "Atratus_WT.csv")
        if isfile(csv_path)
            using CSV, DataFrames
            df = CSV.read(csv_path, DataFrame; header=4, missingstring="")
            trace = collect(skipmissing(df[:, 2]))
            time  = collect(skipmissing(df[:, 1]))

            ap = APM.ActionPotential(par_0, trace, time, name="smoke_WT_1")
            @test ap.params.RMP < -40.0   # a real muscle RMP, not a garbage value
            @test all(isfinite, ap.Vs)

            APM.find_foot!(ap)
            @test 0.0 <= (ap.tot_wait - ap.stabil_time) <= 2.0   # onset within the search window
            @test ap.stim_d > 0.0

            APM.update_model!(ap, ap.params)
            @test all(isfinite, ap.Vs)
            # par_0 is documented (config.jl, report.jmd) to fire on every raw
            # trace once the foot is anchored — the model should reach at
            # least a real depolarizing event above rest.
            @test maximum(ap.Vs) > ap.params.RMP + 20.0
        else
            @test_skip false   # data file not present in this checkout
        end
    end

    @testset "gpu_grid_search! respects par_bounds" begin
        # Regression test for a real bug found in this audit: gpu_grid_search!
        # used to ignore `bounds` entirely and sample ±90% of each parameter's
        # INITIAL value with no physiological floor/ceiling — unlike the CPU
        # global_optimize path, which clips to par_bounds when supplied. That
        # let the GPU Sobol grid draw numerically pathological combinations
        # (e.g. M_6 near zero) that hung the GPU solver. Skipped when no
        # functional CUDA device is present.
        cuda_ok = try
            @eval using CUDA
            CUDA.functional()
        catch
            false
        end
        if cuda_ok
            csv_path = joinpath(data_folder, "Atratus_WT.csv")
            if isfile(csv_path)
                using CSV, DataFrames
                df = CSV.read(csv_path, DataFrame; header=4, missingstring="")
                trace = collect(skipmissing(df[:, 2]))
                time  = collect(skipmissing(df[:, 1]))
                ap = APM.ActionPotential(par_0, trace, time, name="gpu_smoke_WT_1")
                APM.find_foot!(ap)
                result = APM.gpu_grid_search!(ap, opt_par_names;
                                               num_trajectories=50, range=0.9, bounds=par_bounds)
                @test isfinite(result["value"])
                for k in opt_par_names
                    lb, ub = par_bounds[k]
                    @test lb <= result["par"][k] <= ub
                end
            else
                @test_skip false
            end
        else
            @test_skip false   # no functional CUDA device in this environment
        end
    end

    @testset "extract_ap_features: sampling-rate invariant, rising-phase-only upstroke" begin
        # Regression test for the acquisition confound: the old feature was
        # max(diff(V)/dt) over the whole trace — inflated ~2x on 200 kHz traces by
        # noise/ADC quantization (and sampling rate is confounded with genotype in
        # this dataset), with the argmax landing 10-17 ms after the foot on 7 of 30
        # traces. The windowed-slope, rising-phase version must (a) give the same
        # answer for the same recording decimated 4x, (b) place the steepest point
        # within a couple of ms of the foot.
        using CSV, DataFrames
        csv_path = joinpath(data_folder, "Atratus_WT.csv")
        if isfile(csv_path)
            df = CSV.read(csv_path, DataFrame; header=4, missingstring="")
            for col in (1, 2, 9)                      # incl. CRF3605 / CRF3620, which the old code got wrong
                v = collect(skipmissing(df[:, 2col])); t = collect(skipmissing(df[:, 2col - 1]))
                ap_f = APM.ActionPotential(par_0, v, t, name="fine"); redirect_stdout(devnull) do; APM.find_foot!(ap_f); end
                ap_c = APM.ActionPotential(par_0, v[1:4:end], t[1:4:end], name="coarse")
                redirect_stdout(devnull) do; APM.find_foot!(ap_c); end
                ff = APM.extract_ap_features(ap_f; use_experimental=true)
                fc = APM.extract_ap_features(ap_c; use_experimental=true)
                @test abs(ff.max_dvdt - fc.max_dvdt) / ff.max_dvdt < 0.30
                @test 0 < ff.t_threshold_ms < 3
                @test 0 < fc.t_threshold_ms < 3
                @test ff.min_dvdt < 0                  # repolarization slope is reported and negative
            end
        else
            @test_skip false
        end
    end

    @testset "custom GPU kernel agrees with the CPU objective; DE + CMA-ES find a good fit" begin
        cuda_ok = try
            @eval using CUDA
            CUDA.functional()
        catch
            false
        end
        csv_path = joinpath(data_folder, "Atratus_WT.csv")
        if cuda_ok && isfile(csv_path)
            using CSV, DataFrames, Sobol
            df = CSV.read(csv_path, DataFrame; header=4, missingstring="")
            trace = collect(skipmissing(df[:, 2])); time = collect(skipmissing(df[:, 1]))
            ap = APM.ActionPotential(par_0, trace, time, name="gpu_kernel_WT_1")
            APM.find_foot!(ap)
            masks  = APM._score_masks(ap.tot_wait, ap.time_points, ap.dt, ap.stabil_time, length(ap.trace_data))
            static = (time_points=ap.time_points, dt=ap.dt, experimental_trace=ap.AP_val,
                      stim_d=ap.stim_d, stim_h=ap.stim_h, stim_dim=ap.stim_dim, tot_wait=ap.tot_wait,
                      stabil_time=ap.stabil_time, trace_data_len=length(ap.trace_data))

            # 1. kernel score ≈ CPU Rosenbrock23 score on in-bounds parameter sets
            lb = [par_bounds[k][1] for k in opt_par_names]; ub = [par_bounds[k][2] for k in opt_par_names]
            sq = SobolSeq(lb, ub)
            X  = hcat([next!(sq) for _ in 1:40]...)
            ctx = APM.gpu_context(ap; nsub=4)
            gs  = APM.gpu_eval!(ctx, APM.gpu_fullparams(ap.params, opt_par_names, X))
            n_cmp = 0
            for c in 1:size(X, 2)
                cs = APM._calculate_score(merge(ap.params, static, (; zip(opt_par_names, X[:, c])...)),
                                          ap.time_points, ap.dt, ap.AP_val, masks)
                if isfinite(cs) && isfinite(gs[c])
                    @test abs(gs[c] - cs) / max(cs, 1.0) < 5e-3
                    n_cmp += 1
                end
            end
            @test n_cmp >= 20

            # 2. the GPU global search + exact CPU re-score returns an in-bounds, finite, good fit
            res = APM.gpu_global_search!(ap, opt_par_names; eval_budget=800_000, range=0.9,
                                         bounds=par_bounds, verbose=false)
            @test isfinite(res["value"])
            @test res["value"] < 5_000          # WT #1's converged CPU score is ≈1.6e3
            for k in opt_par_names
                lb_k, ub_k = par_bounds[k]
                @test lb_k <= res["par"][k] <= ub_k
            end
        else
            @test_skip false   # no functional CUDA device / data file in this environment
        end
    end

    @testset "conducted AP: bounded least squares matches coordinate descent" begin
        function check()
            rng = Xoshiro(4); worst = 0.0
            for _ in 1:400
                X = randn(rng, 40, 3) .* [exp(2randn(rng)) exp(2randn(rng)) exp(2randn(rng))]
                y = X * [800rand(rng) - 100, 300rand(rng) - 50, 9rand(rng) - 1] .+ 10randn(rng, 40)
                A = X'X; b = X'y
                gain, = CA.nnls3(A[1,1], A[1,2], A[1,3], A[2,2], A[2,3], A[3,3], b[1], b[2], b[3])
                g = zeros(3); u = [CA.GMAX_NA, CA.GMAX_K, CA.GMAX_L]
                for _ in 1:3000, k in 1:3
                    g[k] = clamp(g[k] + (b[k] - dot(view(A, :, k), g)) / A[k, k], 0.0, u[k])
                end
                ref = 2dot(g, b) - dot(g, A * g)
                worst = max(worst, (ref - gain) / max(abs(ref), 1e-9))
            end
            worst
        end
        @test check() < 1e-3
    end

    @testset "conducted AP: recovers a simulated cable fiber; GPU agrees with CPU; fit() runs" begin
        p = merge(par_0, (g_Na = 160.0, g_K = 36.0, g_Leak = 0.3))
        r = cable_ap(p; RMP=-72.0, phi=0.3, T=14.0)
        i1 = findfirst(>(-71.0), r.v) - 50; i2 = argmax(r.v) + 250
        t = r.t[i1:i2]; v = r.v[i1:i2]
        pr = CA.prepare(t, v)
        @test 0.9 < pr.tau / r.tau < 1.1                             # exponential foot gives tau
        th = CA.theta_of(p; phi=0.3, tau_ratio=r.tau / pr.tau)
        o = CA.Evaluator([pr]; gpu=false)(reshape(th, :, 1), Int32[1])
        @test sqrt(o[13, 1] / pr.n) < 0.3                            # mV: noise-free fiber, true kinetics
        @test 0.95 < o[10, 1] / p.g_Na < 1.05
        k = argmin(r.iNa[i1:i2])
        @test 0.97 < -o[10, 1] * o[8, 1] / -r.iNa[i1-1+k] < 1.03     # peak Na current
        if CA.CUDA.functional()
            rng = Xoshiro(2); lb, ub = CA.prior_box(par_bounds)
            P = hcat(th, [th .+ 0.02 .* (ub .- lb) .* randn(rng, length(th)) for _ in 1:63]...)
            a = CA.Evaluator([pr]; gpu=false)(P, fill(Int32(1), 64)); b = CA.Evaluator([pr]; gpu=true)(P, fill(Int32(1), 64))
            @test median(abs.(b[13, :] .- a[13, :]) ./ max.(a[13, :], 1.0)) < 0.02
        end
        tiny = (particles=64, moves=4, rejuvenate=20, draws=4, thin=4, de_gens=40)
        f = CA.fit([pr], par_bounds; gpu=false, settings=tiny, replicas=1)[1]
        for q in CA.QUANTITIES
            x = getfield(f, q)
            @test x.lo <= x.median <= x.hi
        end
        @test 0.7 < f.I_Na.median / -r.iNa[i1-1+k] < 1.3             # tiny sampler: loose check
    end

    @testset "conducted AP: fit_chunked returns the recordings in their original order" begin
        mk(gNa) = begin
            p = merge(par_0, (g_Na = gNa, g_K = 36.0, g_Leak = 0.3))
            r = cable_ap(p; RMP=-72.0, phi=0.3, T=14.0)
            i1 = findfirst(>(-71.0), r.v) - 50; i2 = argmax(r.v) + 250
            (pr = CA.prepare(r.t[i1:i2], r.v[i1:i2]), I = -minimum(r.iNa[i1:i2]))
        end
        A = mk(160.0); B = mk(60.0)                                  # A carries far more Na current than B
        @test A.I > 1.5 * B.I
        tiny = (particles=64, moves=4, rejuvenate=20, draws=4, thin=4, de_gens=40)
        # 3 recordings in chunks of 2: chunk 1 = recordings 1 and 3, chunk 2 = recording 2
        out = CA.fit_chunked([A.pr, B.pr, A.pr], par_bounds; chunk=2, gpu=false, settings=tiny, replicas=1)
        @test length(out) == 3
        @test out[1].I_Na.median > 1.2 * out[2].I_Na.median
        @test out[3].I_Na.median > 1.2 * out[2].I_Na.median
    end

    @testset "conducted AP: combining the posterior copies (evidence, mode and window rules; window is the default)" begin
        # modes are chains of copies whose summaries lie within eps of a neighbor (single linkage, max norm)
        @test CA.copy_modes(reshape([0.0, 0.34, 0.68], :, 1), 0.47) == [1, 1, 1]       # chained although 0 and 0.68 are far apart
        @test CA.copy_modes(reshape([0.0, 0.34, 1.5], :, 1), 0.47) == [1, 1, 2]
        @test CA.copy_modes([0.0 0.0; 0.1 0.9; 0.1 0.0], 0.47) == [1, 2, 1]            # any one coordinate can separate two copies
        f = log.([10.0, 11.0, 9.5, 10.5, 100.0, 1000.0])
        feats = hcat(f, f, f)
        # evidence rule: exp(logz) normalized, whatever the modes
        logz = [0.0, -3.0, -5.0, -2.0, -1.0, -30.0]
        w, _ = CA.copy_weights(logz, feats; rule=:evidence)
        @test w ≈ exp.(logz) ./ sum(exp.(logz))
        # mode rule: four copies in mode 1 (equal weights among them), one copy alone in mode 2, one in mode 3
        w, lab = CA.copy_weights(logz, feats; rule=:mode)
        @test lab == [1, 1, 1, 1, 2, 3]
        @test sum(w) ≈ 1
        @test w[1] ≈ w[2] ≈ w[3] ≈ w[4]
        zA = log(mean(exp.([0.0, -3.0, -5.0, -2.0]))); zB = -1.0
        @test 4w[1] ≈ exp(zA) / (exp(zA) + exp(zB) + exp(-30.0)) rtol=1e-9
        @test w[5] ≈ exp(zB) / (exp(zA) + exp(zB) + exp(-30.0)) rtol=1e-9
        @test w[6] < 1e-12
        # a mode that is far better wins outright under both rules; a lone copy keeps all the weight
        w, _ = CA.copy_weights([0.0, -3.0, -5.0, -2.0, 20.0, -20.0], feats; rule=:mode); @test w[5] > 0.999
        @test CA.copy_weights([-7.0], reshape([1.0], 1, 1); rule=:mode)[1] == [1.0]
        @test_throws ErrorException CA.copy_weights(logz, feats; rule=:nonsense)
        # window rule: copies within delta (default 12) log units of the best count equally, the others not at all
        wz = [0.0, -3.0, -11.0, -13.0, -40.0, -1.0]
        w, _ = CA.copy_weights(wz, feats; rule=:window)
        @test w ≈ [1/4, 1/4, 1/4, 0, 0, 1/4]
        @test CA.copy_weights(wz, feats; rule=:window, delta=5.0)[1] ≈ [1/3, 1/3, 0, 0, 0, 1/3]
        @test CA.copy_weights([NaN, -5.0, -9.0, -Inf, -30.0, -7.0], feats; rule=:window)[1] ≈ [0, 1/3, 1/3, 0, 0, 1/3]   # failed copies get nothing
        @test CA.copy_weights([NaN, NaN, -Inf, NaN, NaN, NaN], feats; rule=:window)[1] ≈ fill(1/6, 6)                       # all failed: equal
        # fit() accepts the rule, reports the weights and modes, and can keep every copy's own draws
        p = merge(par_0, (g_Na = 160.0, g_K = 36.0, g_Leak = 0.3))
        r = cable_ap(p; RMP=-72.0, phi=0.3, T=14.0)
        i1 = findfirst(>(-71.0), r.v) - 50; i2 = argmax(r.v) + 250
        pr = CA.prepare(r.t[i1:i2], r.v[i1:i2])
        tiny = (particles=64, moves=4, rejuvenate=20, draws=4, thin=4, de_gens=40)
        fe = CA.fit([pr], par_bounds; gpu=false, settings=tiny, replicas=3, seed=3, combine=:evidence)[1]
        fm = CA.fit([pr], par_bounds; gpu=false, settings=tiny, replicas=3, seed=3, combine=:mode, keep_draws=20)[1]
        fw = CA.fit([pr], par_bounds; gpu=false, settings=tiny, replicas=3, seed=3, combine=:window)[1]
        fd = CA.fit([pr], par_bounds; gpu=false, settings=tiny, replicas=3, seed=3)[1]            # no rule named: the default
        @test fe.combine === :evidence && fm.combine === :mode && fw.combine === :window
        @test CA.DEFAULT_COMBINE === :window && fd.combine === :window && fd.replica_weights == fw.replica_weights
        @test CA.copy_weights(wz, feats)[1] == CA.copy_weights(wz, feats; rule=:window)[1]       # the helper follows the same default
        @test sum(fw.replica_weights) ≈ 1 && all(x -> x == 0 || x ≈ maximum(fw.replica_weights), fw.replica_weights)    # equal inside the window
        @test CA.floors_for(:evidence) == CA.FLOOR && CA.floors_for(:mode) == CA.FLOOR_MODE && CA.floors_for(:window) == CA.FLOOR_WINDOW
        @test length(fm.replica_weights) == 3 && sum(fm.replica_weights) ≈ 1 && length(fm.replica_modes) == 3
        @test fe.replica_draws === nothing && length(fm.replica_draws) == 3 && size(fm.replica_draws[1]) == (length(CA.QUANTITIES), 20)
        @test [c.logz for c in fe.replica_summary] == [c.logz for c in fm.replica_summary]      # same sampler copies, only the weights differ
        @test fe.replica_weights ≈ exp.([c.logz for c in fe.replica_summary] .- maximum(c.logz for c in fe.replica_summary)) ./
                                   sum(exp.([c.logz for c in fe.replica_summary] .- maximum(c.logz for c in fe.replica_summary)))
    end

end
