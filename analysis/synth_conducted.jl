# analysis/synth_conducted.jl — random conducted APs with known truth, cut and noised like the data.
# Requires cable.jl, conduction_common.jl, AM, Random in scope.

const QSTEP_ADC = 0.30518
const PHYS_H = (H_1 = 0.9, H_3 = -18.0, H_4 = 45.0, H_5 = -7.0, H_6 = 110.0)

jitter(rng, x, f) = x * exp(f * randn(rng))

# draw parameters: kinetics around the model defaults (or a less inactivated h-gate), conductances
# log-uniform, rate multiplier phi (temperature) and rest potential
function draw_case(rng; jit=0.10, rest_range=(-80.0, -65.0))
    h = rand(rng) < 0.5 ? NamedTuple() : PHYS_H
    p0 = merge(par_0, h)
    kin = (M_1 = jitter(rng, p0.M_1, jit), M_2 = p0.M_2 + 3randn(rng), M_6 = jitter(rng, p0.M_6, jit), M_7 = p0.M_7 + 3randn(rng),
           H_1 = jitter(rng, p0.H_1, jit), H_3 = jitter(rng, p0.H_3, jit/2), H_4 = p0.H_4 + 3randn(rng), H_5 = jitter(rng, p0.H_5, jit), H_6 = p0.H_6 + 4randn(rng),
           N_1 = jitter(rng, p0.N_1, jit), N_2 = p0.N_2 + 4randn(rng), N_6 = jitter(rng, p0.N_6, jit/2), N_7 = p0.N_7 + 3randn(rng))
    g = (g_Na = exp(rand(rng) * log(320 / 40) + log(40)), g_K = exp(rand(rng) * log(80 / 20) + log(20)),
         g_Leak = exp(rand(rng) * log(1.5 / 0.1) + log(0.1)))
    phi = exp(rand(rng) * log(0.6 / 0.15) + log(0.15))
    rest = rest_range[1] + (rest_range[2] - rest_range[1]) * rand(rng)
    (p = merge(par_0, kin, g), kin = kin, g = g, phi = phi, rest = rest, h = isempty(h) ? "default" : "phys")
end

# simulate; keep only APs resembling the recordings (peak > 0 mV, max dV/dt and foot tau in range)
function make_case(rng; sigma=0.4, tries=40, rest_range=(-80.0, -65.0))
    for _ in 1:tries
        c = draw_case(rng; rest_range=rest_range)
        r = cable_ap(c.p; RMP=c.rest, phi=c.phi, T=14.0)
        maximum(r.v) < 0 && continue
        i1 = max(1, something(findfirst(>(c.rest + 1.0), r.v), 1) - 50)
        i2 = min(length(r.v), argmax(r.v) + 250)
        t = r.t[i1:i2]; v = r.v[i1:i2]; it = r.iion[i1:i2]
        s = round.((v .+ sigma .* randn(rng, length(v))) ./ QSTEP_ADC) .* QSTEP_ADC
        f = foot_fit(t, s); f === nothing && continue
        q = conducted(t, s; m=3); q === nothing && continue
        (0.07 <= f.tau <= 0.45 && 80 <= q.max_dvdt <= 700) || continue
        ipk = argmax(v)
        return (; c..., t=t, v=s, vclean=v, itrue=it, tau_foot=f.tau, I_in_true=-minimum(it[1:ipk]),
                I_Na_true=-minimum(r.iNa[i1:i2]), g_open_true=r.gopen[i1 - 1 + argmin(r.iNa[i1:i2])],   # g open at peak current
                tau_true=r.tau,
                max_dvdt=q.max_dvdt, sigma=sigma)
    end
    nothing
end

# true available conductance g_Na * h_inf(rest) and peak I_Na of a simulated case
truth_gNah(c) = c.g.g_Na * AM.infty_h(c.rest, c.p)
