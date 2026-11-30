# foot_diagnostic.jl — GPU-free check of RMP, foot detection, and stimulus
# alignment. Mirrors estimate_rmp / detect_foot_index / anchored find_foot!
# from ActionPotential.jl so we can validate without the heavy module load.
using CSV, DataFrames, Statistics, Optim, Printf

const data_folder = joinpath(dirname(@__DIR__), "Cleaned_Data")  # analysis/ -> repo root
stim_integral(T, d, h, dim) = (T <= 0.0 || d <= 0.0) ? 0.0 : h*d/(dim+1)*(T/d)^(dim+1)

# Walk back from the peak to the last sample at/below threshold.
function detect_foot_index(tr::Vector{Float64}, RMP::Float64; frac=0.05)
    isempty(tr) && return 1
    pk = argmax(tr); pk <= 1 && return 1
    thr = RMP + frac*(tr[pk]-RMP)
    fi = pk
    while fi > 1 && tr[fi-1] > thr; fi -= 1; end
    return fi
end

function estimate_rmp(tr::Vector{Float64}, dt::Float64)
    n2 = min(round(Int, 2.0/dt), length(tr))
    rough = quantile(tr[1:n2], 0.10)
    fi = detect_foot_index(tr, rough)
    return fi > 1 ? mean(tr[1:fi-1]) : rough
end

function analyze(file)
    fp  = joinpath(data_folder, file)
    hdr = length(split(readlines(fp)[4], ','))
    df  = CSV.read(fp, DataFrame; header=4, types=[Float64 for _ in 1:hdr], missingstring="")
    println("\n=== $file ===")
    for i in 1:Int(ncol(df)/2)
        trace = collect(skipmissing(df[:, 2i]))
        time  = collect(skipmissing(df[:, 2i-1]))
        dt    = round(time[2]-time[1], digits=3)
        stabil_time, sim_time = 10.0, 30.0
        t_sim = collect(0:dt:sim_time)

        RMP   = estimate_rmp(trace, dt)
        s_idx = round(Int, stabil_time/dt) + 1
        AP_val = fill(RMP, length(t_sim))
        e_idx  = min(s_idx + length(trace) - 1, length(AP_val))
        AP_val[s_idx:e_idx] = trace[1:(e_idx-s_idx+1)]

        peak_v   = maximum(trace)
        foot_loc = detect_foot_index(trace, RMP)
        foot_t   = stabil_time + (foot_loc-1)*dt

        # anchored find_foot!: onset = foot, optimise (d, dim) constant-charge
        d0,h0,dim0 = 0.64,54.874,2.0; const_integral = h0*d0/(dim0+1)
        tot_wait = foot_t; si = round(Int, tot_wait/dt)+1
        function objective(shape)
            sd, sdim = shape
            (sd<=0 || sd>2.0 || sdim<1.0) && return Inf
            h = const_integral*(sdim+1)/sd
            (!isfinite(h) || h<0) && return Inf
            ei = si + round(Int, sd/dt); ei > length(AP_val) && return Inf
            ew = @view AP_val[si:ei]; n = length(ew); acc = 0.0
            for k in 1:n
                model = stim_integral(k*dt, sd, h, sdim)+RMP
                denom = abs(ew[k]) > 1e-6 ? ew[k] : 1e-6
                acc += ((model - ew[k])/denom)^2
            end
            return h*acc/n
        end
        best = nothing
        for k in 1:10
            r = optimize(objective, [(k/10)*1.0, dim0], NelderMead())
            (best===nothing || Optim.minimum(r) < Optim.minimum(best)) && (best = r)
        end
        sd, sdim = Optim.minimizer(best); sh = const_integral*(sdim+1)/sd
        @printf("trace %2d: RMP=%6.2f peak=%6.2f | foot@%.3f || onset=%.3f stim_d=%.3f (off=%.3f) dim=%.2f h=%.1f  Δ=%+.3f\n",
                i, RMP, peak_v, foot_t, tot_wait, sd, tot_wait+sd, sdim, sh, tot_wait-foot_t)
    end
end

for f in ["Atratus_WT.csv", "Atratus_P.csv", "Atratus_EPN.csv"]
    analyze(f)
end
