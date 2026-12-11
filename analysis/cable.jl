# analysis/cable.jl — 1-D cable (conducted action potential) simulator for validation.
#
#   dV_j/dt = kappa (V_{j+1} - 2 V_j + V_{j-1}) - I_ion(V_j, m_j, h_j, n_j) / C  + stimulus (first compartments)
#
# kappa = axial coupling (1/ms). Same HH rate functions as the fitting model (ActionPotential.jl),
# Rush-Larsen gates; leak reversal set so the resting current is zero at RMP. Records compartment
# `rec`, returning V on a 0.02 ms grid and the TRUE ionic current per capacitance there.
model_rates(v, p) = (AM.alpha_n(v, p), AM.beta_n(v, p), AM.alpha_m(v, p), AM.beta_m(v, p), AM.alpha_h(v, p), AM.beta_h(v, p))
# the original Hodgkin-Huxley (squid axon, 6.3 C) rate laws, shifted by p.shift mV: a different functional
# form for activation from the fitting model's
_xx(x) = abs(x) < 1e-6 ? 1.0 : x / (1 - exp(-x))
squid_rates(v0, p) = (v = v0 - p.shift; (0.1 * _xx((v + 55) / 10), 0.125 * exp(-(v + 65) / 80), _xx((v + 40) / 10),
                                       4 * exp(-(v + 65) / 18), 0.07 * exp(-(v + 65) / 20), 1 / (1 + exp(-(v + 35) / 10))))

function cable_ap(p; RMP=-70.0, kappa=120.0, ncomp=160, rec=90, T=8.0, dt=0.001, stim_n=8, stim_amp=400.0, stim_dur=0.3, C=1.0, phi=1.0,
                  stim2=0.0,                  # stim2 > 0: a second stimulus at that time (paired pulse)
                  rates=model_rates, mexp=3)  # other rate laws / activation exponent (robustness tests)
    E_Na = AM.nernst(1, 145, 9.6); E_K = AM.nernst(1, 5.4, 143)
    V = fill(RMP, ncomp)
    an0, bn0, am0, bm0, ah0, bh0 = rates(RMP, p)
    n0 = an0 / (an0 + bn0); m0 = am0 / (am0 + bm0); h0 = ah0 / (ah0 + bh0)
    n = fill(n0, ncomp); m = fill(m0, ncomp); h = fill(h0, ncomp)
    I_rest = p.g_Na * m0^mexp * h0 * (RMP - E_Na) + p.g_K * n0^4 * (RMP - E_K)   # balanced by the leak at rest
    nsteps = round(Int, T / dt); every = round(Int, 0.02 / dt)
    tout = Float64[]; vout = Float64[]; iout = Float64[]
    gopen = Float64[]; iNa = Float64[]                                # open Na conductance and Na current at `rec`
    Vn = similar(V)
    # takes the state as arguments: a closure over V would box it (V and Vn are swapped below)
    iion(v, mj, hj, nj) = p.g_Na * mj^mexp * hj * (v - E_Na) + p.g_K * nj^4 * (v - E_K) + p.g_Leak * (v - RMP) - I_rest
    cross = [NaN, NaN]; probe = (rec - 15, rec + 15); level = RMP + 30      # wave speed at the recording site
    for s in 0:nsteps
        for k in 1:2
            isnan(cross[k]) && V[probe[k]] > level && (cross[k] = s * dt)
        end
        if s % every == 0
            push!(tout, s * dt); push!(vout, V[rec]); push!(iout, iion(V[rec], m[rec], h[rec], n[rec]) / C)
            push!(gopen, p.g_Na * m[rec]^mexp * h[rec] / C); push!(iNa, p.g_Na * m[rec]^mexp * h[rec] * (V[rec] - E_Na) / C)
        end
        t = s * dt
        @inbounds for j in 1:ncomp
            vl = j == 1 ? V[1] : V[j-1]; vr = j == ncomp ? V[ncomp] : V[j+1]
            stim = (j <= stim_n && (t < stim_dur || (stim2 > 0 && stim2 <= t < stim2 + stim_dur))) ? stim_amp : 0.0
            Vn[j] = V[j] + dt * (kappa * (vr - 2V[j] + vl) - iion(V[j], m[j], h[j], n[j]) / C + stim)
        end
        @inbounds for j in 1:ncomp
            v = V[j]
            an, bn, am, bm, ah, bh = rates(v, p)
            n[j] = an / (an + bn) + (n[j] - an / (an + bn)) * exp(-phi * dt * (an + bn))
            m[j] = am / (am + bm) + (m[j] - am / (am + bm)) * exp(-phi * dt * (am + bm))
            h[j] = ah / (ah + bh) + (h[j] - ah / (ah + bh)) * exp(-phi * dt * (ah + bh))
        end
        V, Vn = Vn, V
    end
    speed = 30 / (cross[2] - cross[1])                                       # compartments per ms
    (t=tout, v=vout, iion=iout, gopen=gopen, iNa=iNa, tau=kappa / speed^2)    # tau of  C V' = tau C V'' - I
end
