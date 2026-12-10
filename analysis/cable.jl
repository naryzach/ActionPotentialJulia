# analysis/cable.jl — 1-D cable (conducted action potential) simulator for validation.
#
#   dV_j/dt = kappa (V_{j+1} - 2 V_j + V_{j-1}) - I_ion(V_j, m_j, h_j, n_j) / C  + stimulus (first compartments)
#
# kappa = axial coupling (1/ms). Same HH rate functions as the fitting model (ActionPotential.jl),
# Rush-Larsen gates; leak reversal set so the resting current is zero at RMP. Records compartment
# `rec`, returning V on a 0.02 ms grid and the TRUE ionic current per capacitance there.
function cable_ap(p; RMP=-70.0, kappa=120.0, ncomp=160, rec=90, T=8.0, dt=0.001, stim_n=8, stim_amp=400.0, stim_dur=0.3, C=1.0, phi=1.0)
    E_Na = AM.nernst(1, 145, 9.6); E_K = AM.nernst(1, 5.4, 143)
    V = fill(RMP, ncomp)
    n0 = AM.infty_n(RMP, p); m0 = AM.infty_m(RMP, p); h0 = AM.infty_h(RMP, p)
    n = fill(n0, ncomp); m = fill(m0, ncomp); h = fill(h0, ncomp)
    I_rest = p.g_Na * m0^3 * h0 * (RMP - E_Na) + p.g_K * n0^4 * (RMP - E_K)   # balanced by the leak at rest
    nsteps = round(Int, T / dt); every = round(Int, 0.02 / dt)
    tout = Float64[]; vout = Float64[]; iout = Float64[]
    Vn = similar(V)
    # takes the state as arguments: a closure over V would box it (V and Vn are swapped below)
    iion(v, mj, hj, nj) = p.g_Na * mj^3 * hj * (v - E_Na) + p.g_K * nj^4 * (v - E_K) + p.g_Leak * (v - RMP) - I_rest
    for s in 0:nsteps
        if s % every == 0
            push!(tout, s * dt); push!(vout, V[rec]); push!(iout, iion(V[rec], m[rec], h[rec], n[rec]) / C)
        end
        t = s * dt
        @inbounds for j in 1:ncomp
            vl = j == 1 ? V[1] : V[j-1]; vr = j == ncomp ? V[ncomp] : V[j+1]
            stim = (j <= stim_n && t < stim_dur) ? stim_amp : 0.0
            Vn[j] = V[j] + dt * (kappa * (vr - 2V[j] + vl) - iion(V[j], m[j], h[j], n[j]) / C + stim)
        end
        @inbounds for j in 1:ncomp
            v = V[j]
            an = AM.alpha_n(v, p); bn = AM.beta_n(v, p); am = AM.alpha_m(v, p); bm = AM.beta_m(v, p); ah = AM.alpha_h(v, p); bh = AM.beta_h(v, p)
            n[j] = an / (an + bn) + (n[j] - an / (an + bn)) * exp(-phi * dt * (an + bn))
            m[j] = am / (am + bm) + (m[j] - am / (am + bm)) * exp(-phi * dt * (am + bm))
            h[j] = ah / (ah + bh) + (h[j] - ah / (ah + bh)) * exp(-phi * dt * (ah + bh))
        end
        V, Vn = Vn, V
    end
    (t=tout, v=vout, iion=iout)
end
