# Line loading over a day, with loads that depend on each other in time and space.
#
# Two models have the same marginals at every timestep and differ only in how the timesteps
# depend on each other. Any single timestep looks the same in both, the day does not.
#
# Run from the repository root:
#
#     julia --project=examples examples/line_loading_day.jl

using ProbabilisticPowerFlow
using PowerModels: PowerModels
using Distributions: Normal
using Copulas: GaussianCopula, IndependentCopula
using Random: Xoshiro
using Statistics: mean, std

PowerModels.silence()

case = joinpath(pkgdir(PowerModels), "test", "data", "matpower", "case5.m")
backend = PowerModelsBackend(case)

# 1. A daily load curve in timesteps of 15 minutes, with a morning and an evening peak.
T = 96
hours = (0:(T - 1)) ./ 4
morning = @. 0.25 * exp(-((hours - 8) / 1.5)^2 / 2)
evening = @. 0.5 * exp(-((hours - 18.5) / 2.5)^2 / 2)
curve = 0.5 .+ morning .+ evening

# 2. Two loads that follow the curve with a peak of 5.1 per unit. At each timestep they are
#    Normal with a standard deviation of 10 percent.
mu = 5.1 .* curve
load1 = GermProcess("load1", Normal.(mu, 0.1 .* mu))
load2 = GermProcess("load2", Normal.(mu, 0.1 .* mu))

# loads 1 and 2 of case5 are at buses 2 and 3
assignments = [
    Assignment("load1", ComponentRef(ComponentField.Pd, 1)),
    Assignment("load2", ComponentRef(ComponentField.Pd, 2)),
]

# 3. The loads have a correlation of 0.8 at each timestep. In time they are independent, or
#    neighbouring timesteps have a correlation of 0.98 that fades with the distance.
space = GaussianCopula([1.0 0.8; 0.8 1.0])
ar1 = GaussianCopula([0.98^abs(s - t) for s in 1:T, t in 1:T])

model_independent = TemporalModel([load1, load2], assignments; time = IndependentCopula(T), space)
model_ar1 = TemporalModel([load1, load2], assignments; time = ar1, space)

# 4. One value per day: the highest flow on line 1-2, whether it exceeds the limit of
#    4 per unit, and the energy in per unit hours.
flow = BranchActivePower(1, 2)
limit = 4.0
energy(p) = sum(p) / 4

highest = OverHorizon(maximum, flow)
overload = ViolationEvent(highest, -Inf, limit)
transported = OverHorizon(energy, flow)
qois = [highest, overload, transported]

# 5. Simulate 1000 days with each model. Each timestep starts from the solution of the one
#    before it, and the flow at every timestep is stored.
prob_independent = PPFProblem(backend, model_independent, qois)
prob_ar1 = PPFProblem(backend, model_ar1, qois)

method = MonteCarlo(n = 1000)
independent = solve(prob_independent, method; rng = Xoshiro(1), warmstart = :chain, paths = true)
dependent = solve(prob_ar1, method; rng = Xoshiro(1), warmstart = :chain, paths = true)
display(dependent)

# 6. A single timestep has the same overload probability in both models.
println("\noverload in the worst timestep")
println("  independent  ", maximum(mean(qoi_paths(independent, flow) .> limit; dims = 2)))
println("  AR1          ", maximum(mean(qoi_paths(dependent, flow) .> limit; dims = 2)))

# 7. The day as a whole does not.
println("\noverload at some point in the day")
println("  independent  ", violation_probability(independent, overload))
println("  AR1          ", violation_probability(dependent, overload))

println("\nstandard deviation of the daily energy")
println("  independent  ", round(std(independent, transported); digits = 2))
println("  AR1          ", round(std(dependent, transported); digits = 2))
