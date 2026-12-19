# Twisted bilayer graphene swept over the twist angle, 2° to 0.01°: the Fourier components of the relaxation,
# the rotation and the dilation of u = u1 - u2 with one amplitude per C3 star, and the energies against the angle.
# The number of shells follows the angle (N_shell θ ≳ 4 for the domain walls, which converges the energies to about
# 1e-7 meV per monolayer cell), so the smallest angles use 400 shells on an 810² grid; the whole sweep takes about a
# second with 8 threads (an AMD Ryzen 9 9950X3D, 16 cores).
# Run from the repository root with `julia -t auto --project=examples examples/bilayer_sweep.jl`. The figures and the
# data are written to output/: bilayer_sweep_modes.png, bilayer_sweep_energies.png and bilayer_sweep.txt.

using MoireRelax, Printf, CairoMakie

# graphene (Carr et al., Phys. Rev. B 98, 224102 (2018)), in meV per monolayer cell: the Lamé constants (λ + μ is the
# 2D bulk modulus, μ the shear modulus) and the stacking potential (Carr's coefficients halved, see the README)
const μ, λ = 47352.0, 69518.0 - 47352.0
const V = StackingPotential(4.064 / 2, -0.374 / 2, -0.095 / 2, 0, 0)
const V_AB = first(V(minimum_stacking(V)))             # the stacking energy of the AB domains

nshell(θ) = max(20, ceil(Int, 4 / θ))                   # shells that resolve the walls at the angle θ (degrees)
padrows(u, n) = vcat(u, zeros(ComplexF64, n - size(u, 1), size(u, 2)))   # a solution of fewer shells on n modes

# relaxations at the angles θs (degrees, downward), each started from the extrapolation of the last three solutions;
# a new workspace (and grid) at each angle, whose FFTs are planned in about a millisecond
function sweep(θs)
    K = 2layer_compliances(λ, μ)                        # compliances of u = u1 - u2: the two layers in series
    C = fill(stiffness(V), 1, 1)                        # interface stiffness, preconditions the solver
    sols, E_el, E_V = Matrix{ComplexF64}[], Float64[], Float64[]
    for (i, θ) in enumerate(θs)
        ws = WorkspaceC3(nshell(θ), 1)
        moire = MoireGeometry(moire_matrix(θ), ws)
        potential!(dVdu, u) = stacking_energy!(Interface(V), dVdu, u, moire, ws)
        n, prev = size(ws.bvecs, 2), max(1, i - 3):i-1
        u0 = extrapolate(θ, θs[prev], [padrows(sols[j], n) for j in prev])
        res = relax_moire(potential!, K, C, moire, ws; u0, label = @sprintf("θ = %.3f°  %3d shells", θ, nshell(θ)))
        push!(sols, res.u)
        push!(E_el, res.E_el)
        push!(E_V, res.E_V)
    end
    return sols, E_el, E_V
end

### Sweep: the angles downward

θs = [2.0:-0.05:0.1; [0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.015, 0.01]]
sols, E_el, E_V = @time sweep(θs)
bvecs = WorkspaceC3(5, 1).bvecs                        # the 15 stars of the first 5 shells, the first stars of every
nstar = size(bvecs, 2)                                  # workspace (by shell): their amplitudes are plotted
# the amplitudes are real here (a pure twist of a symmetric bilayer); columns: the angles
u_perp = [real(sols[i][k, 2]) for k in 1:nstar, i in eachindex(θs)]   # rotation, u⊥ = L (ẑ⋅∇×u)_g
u_para = [real(sols[i][k, 1]) for k in 1:nstar, i in eachindex(θs)]   # dilation, u∥ = L (∇⋅u)_g

out = mkpath("output")
open(joinpath(out, "bilayer_sweep.txt"), "w") do io
    stars = join(("($(b[1]),$(b[2]))" for b in eachcol(bvecs)), " ")
    println(io, "# theta(deg) E_el E_V (meV per monolayer cell), then u_perp and u_para of the stars ", stars)
    for i in eachindex(θs)
        println(io, join((θs[i], E_el[i], E_V[i], u_perp[:, i]..., u_para[:, i]...), " "))
    end
end

### Figure 1: the Fourier components against the angle. Mirror pairs of stars, e.g. (3,1) and (3,2), have the same
### rotation and opposite dilations, so each pair gets one curve, and the dilation panel shows its first star (the stars
### that are their own mirror image do not dilate). With sharp walls, the rotation of the (n, 0) stars reaches 2/3.

# the stars grouped by their rotation: one group per mirror pair or self-mirrored star
groups = Vector{Int}[]
for k in 1:nstar
    j = findfirst(g -> maximum(abs, u_perp[g[1], :] - u_perp[k, :]) <= 1e-6 * maximum(abs, u_perp), groups)
    j === nothing ? push!(groups, [k]) : push!(groups[j], k)
end
star(k) = "($(bvecs[1, k]),$(bvecs[2, k]))"

# labels as LaTeX strings: the parts between $ are math, the rest text; a title without math needs \text{}
labels = (xlabelsize = 21, ylabelsize = 21, xticklabelsize = 17, yticklabelsize = 17, titlesize = 20)
xlabel = L"$\theta$ ($^\circ$)"
colors = resample_cmap(:viridis, length(groups) + 1)[1:end-1]
fig = Figure(size = (1150, 480), fontsize = 16)
ax1 = Axis(fig[1, 1]; title = L"rotation, one amplitude per star $\mathbf{g}$", xlabel,
           ylabel = L"$u_\perp = L (\hat{z} \cdot \nabla \times \mathbf{u})_\mathbf{g}$",
           yticks = ([0, 1/3, 2/3], [L"0", L"1/3", L"2/3"]), labels...)
ax2 = Axis(fig[1, 2]; title = L"\text{dilation}", xlabel,
           ylabel = L"$u_\parallel = L (\nabla \cdot \mathbf{u})_\mathbf{g}$", labels...)
hlines!(ax1, [2 / 3]; color = :gray, linestyle = :dash)
for (i, g) in enumerate(groups)
    lab = join(star.(g), ", ")
    lines!(ax1, θs, u_perp[g[1], :]; color = colors[i], linewidth = 2, label = L"%$lab")
    maximum(abs, u_para[g[1], :]) > 1e-6 * maximum(abs, u_para) &&
        lines!(ax2, θs, u_para[g[1], :]; color = colors[i], linewidth = 2)
end
axislegend(ax1, L"$\mathbf{g} = n_1 \mathbf{g}_1 + n_2 \mathbf{g}_2$"; position = :rt, nbanks = 2, labelsize = 15)
resize_to_layout!(fig)
save(joinpath(out, "bilayer_sweep_modes.png"), fig; px_per_unit = 2)
println("stars with one curve each (mirror pairs together): ", join((join(star.(g), " & ") for g in groups), "; "))

### Figure 2: the energies against the angle, and the energies of the walls divided by the angle. At small angles both
### energies go as θ, the wall length per area, so the ratios approach the energies per wall length as θ → 0; E_el/θ
### approaches its limit linearly in θ

fig2 = Figure(size = (1150, 480), fontsize = 16)
ax3 = Axis(fig2[1, 1]; title = L"\text{energies per monolayer cell}", xlabel, ylabel = L"\text{meV/cell}", labels...)
lines!(ax3, θs, E_el .+ E_V; color = :black, linewidth = 2, label = L"$E = E_\mathrm{el} + \bar{V}$")
lines!(ax3, θs, E_el; linewidth = 2, label = L"$E_\mathrm{el}$")
lines!(ax3, θs, E_V; linewidth = 2, label = L"$\bar{V}$")
hlines!(ax3, [V_AB]; color = :gray, linestyle = :dash, label = L"$V_\mathrm{AB}$")
axislegend(ax3; position = :rb, labelsize = 15)
ax4 = Axis(fig2[1, 2]; title = L"\text{energies of the walls, divided by the angle}", xlabel,
           ylabel = L"\text{meV/cell per degree}", labels...)
lines!(ax4, θs, E_el ./ θs; linewidth = 2, label = L"$E_\mathrm{el} / \theta$")
lines!(ax4, θs, (E_V .- V_AB) ./ θs; linewidth = 2, label = L"$(\bar{V} - V_\mathrm{AB}) / \theta$")
axislegend(ax4; position = :rt, labelsize = 15)
resize_to_layout!(fig2)
save(joinpath(out, "bilayer_sweep_energies.png"), fig2; px_per_unit = 2)
println("figures and data saved in ", out, ": bilayer_sweep_modes.png, bilayer_sweep_energies.png, bilayer_sweep.txt")
