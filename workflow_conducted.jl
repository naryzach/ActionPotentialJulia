# workflow_conducted.jl — the `--model conducted` workflows (see conducted.jl).
#   traces: fit every recording, write per-trace results and figures, then the genotype statistics
#   group:  redo the genotype statistics from the saved fits
# Results go to Parameter_Files/Conducted/latest (and a timestamped archive); the injected-pulse
# results in Parameter_Files/Trace and Group_Trace are not touched.
using .ConductedAP
using CSV, DataFrames, Printf, Dates, Plots, Statistics, Random, Serialization

const CONDUCTED_FILES = ("Atratus_WT.csv" => "WT", "Atratus_P.csv" => "P", "Atratus_EPN.csv" => "EPN")
const CONDUCTED_QUANTITIES = (:I_Na, :g_open, :g_avail)            # what one AP determines
const QLABEL = (I_Na="peak Na current / C (uA/uF)", g_open="open Na conductance at peak current / C (mS/uF)",
                g_avail="available Na conductance g_Na h_inf(rest) / C (mS/uF)",
                peak_inward="peak inward current tau V'' - V', no fit (uA/uF)")

conducted_dir() = joinpath(output_folder, "Conducted", "latest")

function load_recordings()
    recs = NamedTuple[]
    for (file, group) in CONDUCTED_FILES
        path = joinpath(data_folder, file)
        ncol_ = length(split(readlines(path)[4], ','))
        df = CSV.read(path, DataFrame; header=4, types=fill(Float64, ncol_), missingstring="")
        for i in 1:(ncol(df) ÷ 2)
            push!(recs, (group=group, name=strip(names(df)[2i]), t=collect(skipmissing(df[:, 2i-1])),
                         v=collect(skipmissing(df[:, 2i]))))
        end
    end
    recs
end

function per_trace_table(preps, fits)
    rows = DataFrame()
    for (p, f) in zip(preps, fits)
        row = Dict{Symbol,Any}(:group => p.group, :name => p.name, :dt => p.dt_orig, :rest => p.rest,
            :amplitude => p.amplitude, :noise_mV => p.sigma, :tau_foot => p.tau, :tau_fit => p.tau * f.tau_ratio.median,
            :fit_rms_over_noise => f.resid_ratio, :peak_inward => p.peak_inward, :flags => p.flags)
        for q in ConductedAP.QUANTITIES
            v = getfield(f, q); row[q] = v.median; row[Symbol(q, "_lo")] = v.lo; row[Symbol(q, "_hi")] = v.hi
        end
        push!(rows, row; cols=:union)
    end
    lead = [:group, :name, :dt, :I_Na, :I_Na_lo, :I_Na_hi, :g_open, :g_open_lo, :g_open_hi, :g_avail, :g_avail_lo, :g_avail_hi]
    select(rows, lead, Not(lead))
end

# ---------------------------------------------------------------------------- genotype statistics
function perm_p(y, g, a, b; n=100_000, rng=Xoshiro(1))
    m = (g .== a) .| (g .== b); x = y[m]; lab = g[m]
    obs = abs(mean(x[lab .== b]) - mean(x[lab .== a])); s = copy(lab); k = 0
    for _ in 1:n; shuffle!(rng, s); k += abs(mean(x[s .== b]) - mean(x[s .== a])) >= obs - 1e-12; end
    k / n
end

# 95 % interval of the geometric-mean ratio b/a: resample fibers, and for each resampled fiber draw its
# value from its own posterior (plus the calibration floor), so measurement uncertainty is included
function ratio_ci(draws, g, a, b; floor=0.0, n=4000, rng=Xoshiro(2))
    ia = findall(==(a), g); ib = findall(==(b), g)
    one(i) = (d = draws[i]; log(max(d[rand(rng, 1:length(d))], 1e-9)) + floor * randn(rng))
    r = [mean(one(ib[rand(rng, 1:length(ib))]) for _ in ib) - mean(one(ia[rand(rng, 1:length(ia))]) for _ in ia) for _ in 1:n]
    exp.(quantile(r, [0.025, 0.975]))
end

function group_statistics(table, samples, dir; floors=ConductedAP.FLOOR)
    g = String.(table.group); fine = table.dt .< 0.01
    stats = DataFrame()
    for q in (CONDUCTED_QUANTITIES..., :peak_inward)
        y = log.(max.(table[!, q], 1e-9))
        draws = q == :peak_inward ? [[x] for x in table.peak_inward] : [getfield(s, q) for s in samples]
        floor = q == :peak_inward ? 0.0 : getfield(floors, q)
        sdw = sqrt(mean(var(y[g .== k]) for k in ("WT", "P", "EPN")))
        for b in ("P", "EPN")
            lo, hi = ratio_ci(draws, g, "WT", b; floor=floor)
            ratio = exp(mean(y[g .== b]) - mean(y[g .== "WT"]))
            m = fine
            push!(stats, (quantity=String(q), comparison="$b / WT", ratio=ratio, ci_lo=lo, ci_hi=hi, p=perm_p(y, g, "WT", b),
                          ratio_200kHz=exp(mean(y[m .& (g .== b)]) - mean(y[m .& (g .== "WT")])), p_200kHz=perm_p(y[m], g[m], "WT", b),
                          within_group_sd_log=sdw,
                          n_per_group_for_20pct=ceil(Int, 2 * (1.96 + 0.84)^2 * sdw^2 / log(0.8)^2),
                          n_per_group_for_30pct=ceil(Int, 2 * (1.96 + 0.84)^2 * sdw^2 / log(0.7)^2)))
        end
    end
    CSV.write(joinpath(dir, "group_statistics.csv"), stats)
    println("\nGenotype comparison (geometric-mean ratio to WT; 95 % interval includes measurement uncertainty)")
    @printf("%-12s %-9s %6s %15s %8s | %-22s | fibers/group to see 20%% / 30%%\n", "quantity", "", "ratio", "95% interval", "p",
            "200 kHz only: ratio, p")
    for r in eachrow(stats)
        @printf("%-12s %-9s %6.2f   %5.2f - %5.2f %8.3f | %6.2f  p=%.3f        | %d / %d\n", r.quantity, r.comparison, r.ratio,
                r.ci_lo, r.ci_hi, r.p, r.ratio_200kHz, r.p_200kHz, r.n_per_group_for_20pct, r.n_per_group_for_30pct)
    end
    # strip plot with each fiber's interval
    order = Dict("WT" => 1, "P" => 2, "EPN" => 3)
    panels = map((CONDUCTED_QUANTITIES..., :peak_inward)) do q
        x = [order[k] for k in g] .+ 0.25 .* (rand(Xoshiro(5), length(g)) .- 0.5)
        y = table[!, q]
        err = q == :peak_inward ? nothing : (y .- table[!, Symbol(q, "_lo")], table[!, Symbol(q, "_hi")] .- y)
        plt = scatter(x, y; yerror=err, group=g, legend=false, xticks=(1:3, ["WT", "P", "EPN"]), yscale=:log10,
                      title=getfield(QLABEL, q), titlefontsize=8, markersize=4)
        for k in 1:3
            m = [order[v] for v in g] .== k; gm = exp(mean(log.(y[m])))
            plot!(plt, [k - 0.3, k + 0.3], [gm, gm]; color=:black, lw=2)
        end
        plt
    end
    savefig(plot(panels...; layout=(2, 2), size=(1000, 800)), joinpath(dir, "genotype_comparison.png"))
    stats
end

function plot_fits(preps, fits, dir)
    dec = [ConductedAP.decompose(f.theta, p) for (p, f) in zip(preps, fits)]
    for group in ("WT", "P", "EPN")
        idx = findall(p -> p.group == group, preps)
        cur = map(idx) do j
            d = dec[j]; plt = plot(d.t, d.data; color=:black, alpha=0.4, lw=3, label="tau V''-V'", legend=(j == first(idx)),
                                   title=preps[j].name, titlefontsize=7, legendfontsize=6)
            plot!(plt, d.t, d.total; color=:red, label="fit"); plot!(plt, d.t, d.Na; color=:blue, ls=:dash, label="Na")
            plot!(plt, d.t, d.K; color=:green, ls=:dash, label="K"); plot!(plt, d.t, d.L; color=:gray, ls=:dot, label="leak")
            plt
        end
        vol = map(idx) do j
            d = dec[j]; plt = scatter(d.t, d.V; markersize=1.5, markerstrokewidth=0, color=:black, label="recorded",
                                      legend=(j == first(idx)), title=preps[j].name, titlefontsize=7, legendfontsize=6)
            plot!(plt, d.t, d.Vmodel; color=:red, lw=1, label="model"); plt
        end
        rows = cld(length(idx), 3)
        savefig(plot(cur...; layout=(rows, 3), size=(1200, 260rows)), joinpath(dir, "currents_$(group).png"))
        savefig(plot(vol...; layout=(rows, 3), size=(1200, 260rows)), joinpath(dir, "voltage_fits_$(group).png"))
    end
end

# ---------------------------------------------------------------------------- entry points
combine_label(c::Symbol) = c === :mode ? "mode-aware" : c === :window ? "window" : "evidence-weighted"

function main_conducted_traces(; gpu::Bool=true, seed::Int=1, effort::String="default", combine::Symbol=ConductedAP.DEFAULT_COMBINE)
    effort in ("default", "heavy", "thorough") || error("effort must be 'default', 'heavy' or 'thorough'")
    combine in ConductedAP.COMBINE_RULES || error("combine must be one of $(ConductedAP.COMBINE_RULES)")
    println("\n--- Conducted action potentials: individual recordings (", gpu ? "GPU" : "CPU", ", ", effort, " effort, ",
            combine_label(combine), " combination of the posterior copies) ---")
    preps = [ConductedAP.prepare(r.t, r.v; name=r.name, group=r.group) for r in load_recordings()]
    flagged = [(p.name, p.flags) for p in preps if !isempty(p.flags)]
    isempty(flagged) || println("Data-quality notes: ", join(("$n ($f)" for (n, f) in flagged), "; "))
    t0 = time()
    fits = if effort == "heavy"
        ConductedAP.fit_chunked(preps, par_bounds; gpu=gpu, seed=seed, settings=gpu ? ConductedAP.SETTINGS_HEAVY : nothing,
                                replicas=gpu ? ConductedAP.REPLICAS_HEAVY : 4, combine=combine)
    elseif effort == "thorough"
        ConductedAP.fit_chunked(preps, par_bounds; chunk=3, gpu=gpu, seed=seed, settings=gpu ? ConductedAP.SETTINGS_THOROUGH : nothing,
                                replicas=gpu ? ConductedAP.REPLICAS_THOROUGH : 8, combine=combine)
    else
        ConductedAP.fit(preps, par_bounds; gpu=gpu, seed=seed, combine=combine)
    end
    @printf("Fitted %d recordings in %.0f s\n", length(fits), time() - t0)
    dir = conducted_dir(); mkpath(dir)
    table = per_trace_table(preps, fits)
    CSV.write(joinpath(dir, "per_trace.csv"), table)
    write(joinpath(dir, "effort.txt"), @sprintf("%s effort, %s combination of the copies, seed %d, %s, %.0f s, %s\n", effort,
                                                combine_label(combine), seed, gpu ? "GPU" : "CPU",
                                                time() - t0, Dates.format(now(), "yyyy-mm-dd HH:MM")))      # what produced these results
    write(joinpath(dir, "combine.txt"), String(combine))          # read back by the group workflow (it needs the matching interval floors)
    samples = [(I_Na=Float32.(f.samples_I_Na), g_open=Float32.(f.samples_g_open), g_avail=Float32.(f.samples_g_avail)) for f in fits]
    serialize(joinpath(dir, "posterior.jls"), samples)
    println("\nPer recording (median, 90 % interval):")
    @printf("%-4s %-26s %-22s %-22s %-22s %s\n", "", "", "peak I_Na (uA/uF)", "open g_Na at peak", "available g_Na h", "fit/noise")
    for r in eachrow(table)
        @printf("%-4s %-26s %5.0f (%4.0f - %4.0f)    %5.1f (%4.1f - %5.1f)    %5.1f (%4.1f - %5.1f)     %.2f\n", r.group, r.name,
                r.I_Na, r.I_Na_lo, r.I_Na_hi, r.g_open, r.g_open_lo, r.g_open_hi, r.g_avail, r.g_avail_lo, r.g_avail_hi,
                r.fit_rms_over_noise)
    end
    plot_fits(preps, fits, dir)
    group_statistics(table, samples, dir; floors=ConductedAP.floors_for(combine))
    archive = joinpath(output_folder, "Conducted", "archive_" * Dates.format(now(), "yyyy-mm-dd_HHMMSS"))
    cp(dir, archive; force=true)
    println("\nResults in ", dir)
end

function main_conducted_group()
    dir = conducted_dir()
    isfile(joinpath(dir, "per_trace.csv")) || error("no fits yet: run  julia --project=. main.jl -w traces  first")
    # the fits were made with one rule for combining the posterior copies; the interval floors depend on it.
    # (A result set without combine.txt predates the option and was made with the evidence rule, whatever the default is now.)
    combine = isfile(joinpath(dir, "combine.txt")) ? Symbol(strip(read(joinpath(dir, "combine.txt"), String))) : :evidence
    group_statistics(CSV.read(joinpath(dir, "per_trace.csv"), DataFrame), deserialize(joinpath(dir, "posterior.jls")), dir;
                     floors=ConductedAP.floors_for(combine))
end
