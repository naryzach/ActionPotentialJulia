# ActionPotentialJulia

High-performance Hodgkin-Huxley fitting of *Thamnophis* muscle action potentials in Julia,
with the goal of extracting ion channel parameters — particularly maximum sodium conductance ($\bar{g}_{Na}$) —
from individual electrophysiology recordings.

## Scientific Goal

TTX-resistant garter snakes (*Thamnophis sirtalis*) carry amino acid substitutions in the skeletal-muscle
Nav1.4 sodium channel that reduce tetrodotoxin binding.  Three genotypes are studied:

| Label | Mutation | TTX resistance |
|-------|----------|---------------|
| WT    | Wild type | Sensitive |
| P     | Single point mutant | Moderate |
| EPN   | Triple point mutant | High |

The goal is to determine whether the HH parameters extracted from an AP trace — especially $\bar{g}_{Na}$ —
are different enough across genotypes to (a) classify an unknown recording and (b) diagnose the molecular
phenotype of a muscle cell from its AP alone.

## Project Structure

```
ActionPotentialJulia/
├── ActionPotential.jl       # Core HH model, ODE solver, optimizer, feature extraction
├── action_potential_plots.jl# Visualization module
├── config.jl                # Default parameters, physiological bounds, file paths
├── main.jl                  # CLI entry point
├── workflow_read_traces.jl  # Individual-trace fitting workflow
├── workflow_group_trace.jl  # Multi-start group analysis workflow
├── workflow_report.jl       # PDF report generation (Weave.jl)
├── interactive_sliders.jl   # Pluto.jl notebook for interactive parameter tuning
├── report.jmd               # Weave source for the full analysis report
└── Cleaned_Data/
    ├── Atratus_WT.csv
    ├── Atratus_P.csv
    └── Atratus_EPN.csv
```

## Two models

`main.jl` takes `--model` (or `-m`):

| model | what it assumes | commands |
|---|---|---|
| `conducted` (default) | the recordings are **conducted** action potentials (their feet are exponential): the wave equation `tau V'' - V' = I_ion/C` replaces any stimulus, and each fiber gets a posterior with intervals | `julia -t 8 --project=. main.jl -w traces` (fits and genotype statistics; GPU used automatically, CPU fallback), `-w group` (statistics only) |
| `injected` | the earlier single-compartment fit with an injected current pulse | `julia -t 8 --project=. main.jl -m injected -w traces --cores 8 --gpu` |

Conducted-model results are written to `Parameter_Files/Conducted/latest/`. One action potential
determines peak Na current, the open Na conductance at that instant and `g_Na h_inf(rest)`, but not
`g_Na` itself (see the report). `--effort heavy` (about 10 minutes instead of one) samples three times
as many replicas and 2.7 times as many particles: peak current and open conductance then repeat to a few
percent and `g_Na h_inf(rest)` is steadier. Two or three recordings have a posterior with several modes,
of which only about one posterior copy in ten finds the dominant one; `--effort thorough` (48 copies,
about 22 minutes on an RTX 5070 Ti) finds it.

`--combine` chooses how the posterior copies of a recording are merged into one posterior:
`window` (the default: copies whose evidence is within 12 log units of the highest count equally),
`mode` (copies that found the same mode count equally and the modes are weighted by their evidence) or
`evidence` (the original rule: each copy is weighted by its estimated evidence). The evidence
estimates of copies that found the same mode scatter by several log units, so the original rule gives most
of the weight to one or two copies and the result changes from seed to seed. In simulation the three rules
are equally accurate and calibrated, and `mode` and `window` repeat better. On the real recordings, two
independent 48-copy runs differ by more than 15% in available conductance for 7 of the 30 recordings under
`evidence`, 2 under `mode` and 3 under `window`. None of the rules determines the available conductance of
the three recordings for which it is not determined (see the report, section "Combination of the posterior copies"). In the saved
thorough fits (seed 1) `window` gives 8.2 mS/µF for CRF3112, the value of its poorly fitting mode, against 186
with `evidence`. Peak current and open conductance change by at most 9% on every recording. Intervals use the matching
calibration floors (`ConductedAP.floors_for`); `-w group` reads the rule back from `combine.txt` in the
results folder (a folder without that file was made with `evidence`). Results from before 2026-12-19 and
the analysis scripts that quote them use `evidence`; the earlier thorough results are kept in
`Parameter_Files/Conducted/latest_thorough_evidence_2026-12-18`.
The Quick Start below describes the `injected` workflows.

## Quick Start

### 1. Interactive parameter tuning (recommended first step)

Open the Pluto notebook to explore how HH parameters affect the simulated AP shape and
to set physiologically sensible starting conditions:

```bash
julia --project=. -e 'using Pluto; Pluto.run(notebook="interactive_sliders.jl")'
```

Adjust sliders in real time.  The right panel shows steady-state gating curves and time
constants alongside the simulated AP — watch $h_\infty(\text{RMP})$: for this preparation it
should sit *low* (~0.03, mostly **inactivated** at rest — see Model Description below), not
at the textbook squid-axon value of ~0.7–0.8, which makes the membrane fire spontaneously.
Click **Export Parameters** to save your parameter set to `initial_params.json`; the workflows
will load it automatically.

### 2. Fit individual traces

```bash
julia --project=. main.jl --workflow traces --cores 8
```

Outputs (in `Parameter_Files/Trace/latest/`):
- `*_trace_parameters.csv` — fitted parameters + AP features for each trace
- `*_trace_N_fit.png` — overlay plots of model vs experimental trace

### 3. Group-level analysis

```bash
julia --project=. main.jl --workflow group --cores 8
```

Outputs (in `Parameter_Files/Group_Trace/latest/`):
- `All_sim_data.csv` — all fitted parameters from 25 × N_traces optimization runs
- `boxplot_*.png` — parameter distributions by genotype group
- `statistical_summary.txt` — linear mixed-effects model results

### 4. Generate the report

```bash
julia --project=. main.jl --workflow report
```

Produces a PDF in `Notebook/` (requires the traces and group workflows to have been run first).

## Model Description

The Hodgkin-Huxley ODE system uses the following rate functions (absolute voltage convention):

```
alpha_m(V) = M_1 · softplus(V − M_2)        beta_m(V) = exp((V + M_7) / M_6)
alpha_h(V) = H_1 · exp((V + H_6) / H_3)     beta_h(V) = 1 / (1 + exp((V + H_4) / H_5))
alpha_n(V) = N_1 · softplus(V − N_2)         beta_n(V) = exp((V + N_7) / N_6)
```

Default h-gate parameters use the snake-muscle values from the original R analysis:
- $h_\infty(-70\,\text{mV}) \approx 0.03$ (Na channels ≈ 97% **inactivated** at rest — deliberately *not* the textbook
  squid-axon value of ~0.75, which makes the membrane fire spontaneously; see `config.jl` and report.jmd *Critical
  Findings* for why)

## Optimization Pipeline

1. **Foot finding** — constant-charge method fits the AP upstroke foot (stimulus shape) before the main optimization.
2. **Global search** — BlackBoxOptim (Differential Evolution, 20 000 evals by default; the profile-likelihood analysis
   showed no benefit from the original 500 000) within physiological bounds.
3. **Local refinement** — Nelder-Mead with a bounds-penalty term (5 000 iterations).
4. **Profile likelihood** — `profile_likelihood_gNa()` sweeps $\bar{g}_{Na}$ to confirm identifiability.

## Key API

```julia
include("config.jl")
include("ActionPotential.jl")
using .ActionPotentialModel

# Create and fit an AP object
ap = ActionPotential(par_0, trace, time; name="my_trace")
result = optimize!(ap, opt_par_names; bounds=par_bounds)

# Extract features
feats = extract_ap_features(ap)
# feats.max_dvdt  — max upstroke rate (proxy for peak I_Na)
# feats.V_peak    — peak depolarization
# feats.APD50     — action potential duration at 50% repolarization

# Test g_Na identifiability
profile = profile_likelihood_gNa(ap, opt_par_names; n_points=25, bounds=par_bounds)
```

## Dependencies

Run everything from the repository root. Install all dependencies into the project environment with:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Key packages: `DifferentialEquations`, `BlackBoxOptim`, `Optim`, `MixedModels`,
`Sobol`, `Plots`, `StatsPlots`, `Pluto`, `PlutoUI`, `Weave`, `JSON3`, `CUDA`, `DiffEqGPU`,
`ProgressMeter`. See `setup.jl` for the full list.

## References

1. Hodgkin & Huxley (1952) *J Physiol* 117:500–544
2. Brodie & Brodie (1990) *Evolution* 44:651–659
3. Geffeney et al. (2005) *Science* 307:1640–1642
4. Feldman et al. (2010) *J Evol Biol* 23:2624–2634
