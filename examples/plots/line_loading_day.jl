# Plots of the line loading over a day, for the two models of `examples/line_loading_day.jl`.
#
# Run from the repository root. The first run needs `Pkg.instantiate()` in this environment.
#
#     julia --project=examples/plots examples/plots/line_loading_day.jl

using CairoMakie
using Statistics: quantile

# solves both models, which gives `independent`, `dependent`, `flow`, `limit` and `hours`
include(joinpath(@__DIR__, "..", "line_loading_day.jl"))

# 1. The flow in per unit, one row per timestep and one column per simulated day.
flow_ind = qoi_paths(independent, flow)
flow_ar1 = qoi_paths(dependent, flow)

# 2. The distribution at each timestep: the median, and the bands that hold the middle 50
#    and 90 percent of the days.
level(F, p) = [quantile(row, p) for row in eachrow(F)]

# 3. The share of days with an overload at each timestep, and the share that had one so far.
now_ind = vec(mean(flow_ind .> limit; dims = 2))
now_ar1 = vec(mean(flow_ar1 .> limit; dims = 2))
sofar_ind = vec(mean(accumulate(max, flow_ind; dims = 1) .> limit; dims = 2))
sofar_ar1 = vec(mean(accumulate(max, flow_ar1; dims = 1) .> limit; dims = 2))

# 4. Styling. Blue is the independent model and orange the AR1 model in every panel.
blue, orange, ink, gray = "#257de0", "#f47230", "#191919", "#666666"
set_theme!(
    fontsize = 15,
    Axis = (
        xticks = 0:6:24, limits = ((0, 24), nothing), xgridvisible = false,
        ygridcolor = "#e6e6e6", topspinevisible = false, rightspinevisible = false,
        titlealign = :left,
    ),
)
fig = Figure(size = (1100, 850))

# 5. Top row: the distribution of the flow over time, with three simulated days on top.
ax1 = Axis(fig[1, 1]; title = "Independent timesteps", ylabel = "flow on line 1–2 (per unit)")
band!(ax1, hours, level(flow_ind, 0.05), level(flow_ind, 0.95); color = (blue, 0.2))
band!(ax1, hours, level(flow_ind, 0.25), level(flow_ind, 0.75); color = (blue, 0.35))
lines!(ax1, hours, level(flow_ind, 0.5); color = blue, linewidth = 3)
series!(ax1, hours, flow_ind[:, 1:3]'; solid_color = (ink, 0.75), linewidth = 1)
hlines!(ax1, limit; color = gray, linestyle = :dash)
text!(ax1, 0.3, limit; text = "limit", color = gray, align = (:left, :bottom))

ax2 = Axis(fig[1, 2]; title = "AR1 timesteps")
band!(ax2, hours, level(flow_ar1, 0.05), level(flow_ar1, 0.95); color = (orange, 0.2))
band!(ax2, hours, level(flow_ar1, 0.25), level(flow_ar1, 0.75); color = (orange, 0.35))
lines!(ax2, hours, level(flow_ar1, 0.5); color = orange, linewidth = 3)
series!(ax2, hours, flow_ar1[:, 1:3]'; solid_color = (ink, 0.75), linewidth = 1)
hlines!(ax2, limit; color = gray, linestyle = :dash)
text!(ax2, 0.3, limit; text = "limit", color = gray, align = (:left, :bottom))
linkyaxes!(ax1, ax2)

Legend(
    fig[2, 1:2],
    [
        PolyElement(color = (gray, 0.2)), PolyElement(color = (gray, 0.5)),
        LineElement(color = gray, linewidth = 3), LineElement(color = ink, linewidth = 1),
    ],
    ["middle 90% of days", "middle 50% of days", "median", "three simulated days"];
    orientation = :horizontal, framevisible = false,
)

# 6. Bottom row: the same overload risk at each moment, but not over the day.
ax3 = Axis(
    fig[3, 1]; title = "Overload at this moment", xlabel = "hour of day", ylabel = "share of days (%)",
)
lines!(ax3, hours, 100 .* now_ind; color = blue, linewidth = 2, label = "independent")
lines!(ax3, hours, 100 .* now_ar1; color = orange, linewidth = 2, label = "AR1")
axislegend(ax3; position = :lt, framevisible = false)

ax4 = Axis(fig[3, 2]; title = "Overload so far today", xlabel = "hour of day")
lines!(ax4, hours, 100 .* sofar_ind; color = blue, linewidth = 2, label = "independent")
lines!(ax4, hours, 100 .* sofar_ar1; color = orange, linewidth = 2, label = "AR1")
axislegend(ax4; position = :lt, framevisible = false)
linkyaxes!(ax3, ax4)

file = joinpath(@__DIR__, "line_loading_day.png")
save(file, fig)
println("\nsaved $(file)")
