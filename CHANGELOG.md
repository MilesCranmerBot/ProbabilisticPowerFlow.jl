# CHANGELOG

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog],
and this project adheres to [Semantic Versioning].

## [Unreleased]

### Added

- Backend interface: `ComponentRef`, `SolveInfo`, `AbstractPFBackend` with `init_state`,
  `set_injections!`, `solve!` and `extract`, plus the optional `supports_warmstart` and
  `linearize`.
- `PowerModelsBackend`, an AC power flow backend on PowerModels.jl, loaded as a package
  extension.
- `solver_kwargs` on `PowerModelsBackend`, passing keywords such as `abstol` and
  `maxiters` on to a NonlinearSolve.jl algorithm.
- A NonlinearSolve.jl algorithm on `PowerModelsBackend` keeps one solver cache per state
  and reuses it for every solve.
- Quantities of interest: `VoltageMagnitude`, `VoltageAngle`, `BranchActivePower`,
  `BranchReactivePower` and `ViolationEvent`.
- `UncertaintyModel` from germ variables, assignments and a Copulas.jl copula, with
  `IdentityTransform` and `AffineTransform`.
- `PPFProblem`, `solve` as a method of `CommonSolve.solve`, and `MonteCarlo` sampling.
- `LatinHypercube` sampling, and `QuasiMC` for any QuasiMonteCarlo.jl sampler, loaded
  as a package extension.
- Warm starts with `warmstart = :chain` or `:sorted`, and parallel solves with an
  OhMyThreads.jl `scheduler`, as keywords of `solve`.
- `PPFResult` with diverged samples kept as `FailedSample`, and the statistics
  `mean`, `std`, `quantile` and `violation_probability`.
- `DesignPointSampling` for rare `ViolationEvent`s, also two-sided ones. Samples in
  standard normal space around a design point for each finite bound, found by an HL-RF
  search.
- `AdaptiveDesignPointSampling` for rare `ViolationEvent`s, also two-sided ones. Adapts a
  proposal around each design point with AMIS from ImportanceSamplers.jl.
- `standard_error` and `effective_sample_size` to judge the precision of an estimate.
- `running_estimate`, for convergence plots and accuracy against cost curves.
- `failure_probability`, the estimated probability that a power flow fails. A weighted
  result sums the weights of its failed draws. The true violation probability lies between
  `violation_probability` and `violation_probability + failure_probability`.
- Compact one-line and tree displays for models, problems, results and backends.
- `TemporalModel` for the uncertainty over a horizon of timesteps, from `GermProcess`es with
  one marginal per timestep, a copula for the dependence in time and one for the dependence
  in space. `MonteCarlo`, `LatinHypercube` and `QuasiMC` solve one power flow per timestep.
- `OverHorizon`, a quantity of interest that reduces the values at all timesteps to one,
  such as the highest voltage of a day.
- `qoi_paths`, the values at every timestep, stored with `paths = true` in `solve`.
- `EmpiricalMarginal`, a marginal distribution from measured values.
- `AbstractUncertaintyModel`, the supertype of `UncertaintyModel` and `TemporalModel`.
- `ReactiveLimits` keeps the reactive power of a generator within its limits. Pass it as
  `controls` to `PowerModelsBackend`. The limits are solved inside the Newton iterations with
  `NormalMap`, without an outer loop.
- `GeneratorReactivePower`, a quantity of interest for generators with `ReactiveLimits`.
- `SwitchedShunt`, a shunt that holds the voltage at its bus in discrete steps, and
  `ShuntSusceptance` to read the step it ended on.
- Performance benchmarks in `benchmark/`, run with AirspeedVelocity.jl locally and on
  pull requests.

### Changed

- `PPFProblem` rejects quantities of interest that do not match its uncertainty model.
- Copulas.jl 1.0 or later is required.

### Fixed

- `mean`, `violation_probability` and `standard_error` of a weighted result divided by
  the number of converged samples, which made them too high when power flows failed. They
  now divide by the number of draws, with `yᵢ = 0` for a failed draw. `weights` now has one
  entry per draw, failed or not.

<!-- Links -->

[keep a changelog]: https://keepachangelog.com/en/1.1.0/
[semantic versioning]: https://semver.org/spec/v2.0.0.html

<!-- Versions -->

[unreleased]: https://github.com/langestefan/ProbabilisticPowerFlow.jl/compare/v0.1.0...HEAD
