# Graphene on hBN, a heterobilayer: two different layers with a lattice mismatch, relaxed with C3 symmetry from 2° down
# to no twist. The sine terms of its stacking potential make one stacking much lower than all others, and as the moiré
# grows, the layers strain toward each other around it, taking up most of the mismatch there, while the rest of the cell
# takes up the remainder. The script prints, for each angle, the energies and the relative dilation of the layers at the
# lowest stacking, and draws the stacking energy and the relative dilation at the smallest angle.
# Run from the repository root with `julia -t auto --project=examples examples/heterobilayer.jl`. The figure is written
# to output/heterobilayer_<θ>.png and the data to output/heterobilayer.txt.

using MoireRelax, StaticArrays, Printf, CairoMakie

# hBN (layer 1) on graphene (layer 2), in meV per monolayer cell with lengths in a = 2.48 Å:
# - the Lamé constants of each layer, from density-functional theory: Table II of Ref. [2] of the README
#   (De Beule et al., arXiv:2605.17805), in meV per cell of each monolayer;
# - the lattice mismatch ϵ0 = (2.513 - 2.466) / 2.513 of the lattice constants of hBN and graphene in the same table;
# - the stacking potential: the ACFDT-RPA fit of Zhou et al., Phys. Rev. B 92, 155438 (2015), Table III (Ref. [8] of
#   the README), in the D3 form: their coefficients (mJ/m²) times the cell area √3 a²/2 (1 mJ/m² = 0.332448 meV per
#   cell) and halved, V1 = (c1 - i c4)/2, V2 = c2/2, V3 = (c3 - i c5)/2, with ϕ = 0 moved from their lowest stacking
#   (AB) to AA, which multiplies V1 by exp(-2πi/3) and V3 by exp(2πi/3). The sine terms p1, p3 of a heterobilayer make
#   the two Bernal-like stackings differ.
const μ1, λ1 = 37791.3, 22620.5
const μ2, λ2 = 44701.8, 26756.3
const V = StackingPotential(0.757933, -0.124335, 0.059354, 1.857993, -0.035982)
const ϵ0 = 0.0187
const a_nm = 0.248                                      # the length unit in nm

# relaxations at the angles θs (degrees, downward) with N_shell shells, each started from the extrapolation of the
# last three solutions; returns the solutions and their energies
function relax_angles(θs; N_shell = 30)
    ws = WorkspaceC3(N_shell, 1)                        # one field, u = u1 - u2
    K = layer_compliances(λ1, μ1) + layer_compliances(λ2, μ2)   # compliances of u: the two layers in series
    C = fill(stiffness(V), 1, 1)                        # curvature of V at its lowest stacking, for the solver
    sols, results = Matrix{ComplexF64}[], NamedTuple[]
    for θ in θs
        moire = MoireGeometry(moire_matrix(θ, ϵ0), ws)
        potential!(dVdu, u) = stacking_energy!(Interface(V), dVdu, u, moire, ws)
        prev = max(1, length(sols) - 2):length(sols)
        res = relax_moire(potential!, K, C, moire, ws; u0 = extrapolate(θ, θs[prev], sols[prev]),
                          label = @sprintf("θ = %.2f°  L = %5.1f nm", θ, moire.L * a_nm))
        # on the grid: V at the relaxed stacking ϕ0 + u, and the relative dilation ∇⋅u of the layers
        D = to_grid!(ws, res.u, moire)
        Vr = [first(V(ϕ0 + SA[real(w), imag(w)])) for (ϕ0, w) in zip(ws.ϕ0, view(D, :, :, 1))]
        dil = real.(scalar_to_grid!(ws, res.u[:, 1] ./ moire.L, moire))
        dil_low = dil[argmin(Vr)]                       # at the lowest stacking
        @printf("    relative dilation: %+.2f%% at the lowest stacking (mismatch %.2f%%), up to %+.2f%%\n",
                100dil_low, 100ϵ0, 100 * maximum(dil))
        push!(sols, res.u)
        push!(results, (; θ, L = moire.L, E_el = res.E_el, E_V = res.E_V, dil_low))
    end
    return sols, results
end

# the stacking energy and the relative dilation of the solution u at the angle θ, at the Cartesian points xs × ys
# (units of the moiré period L)
function relaxed_fields(θ, u, xs, ys; N_shell = 30)
    ws = WorkspaceC3(N_shell, 1, 192)                   # the same modes on a finer grid, for smooth maps
    moire = MoireGeometry(moire_matrix(θ, ϵ0), ws)
    D = to_grid!(ws, u, moire)[:, :, 1]                 # u = u_x + i u_y (units a) on the grid of the moiré cell
    Vr = [first(V(ϕ0 + SA[real(w), imag(w)])) for (ϕ0, w) in zip(ws.ϕ0, D)]   # V at the relaxed stacking ϕ0 + u
    dil = 100 .* real.(scalar_to_grid!(ws, u[:, 1] ./ moire.L, moire))      # ∇⋅u (%)
    return moire, grid_to_points(Vr, ws, moire, xs, ys), grid_to_points(dil, ws, moire, xs, ys)
end

θs = [2.0, 1.5, 1.0, 0.75, 0.5, 0.25, 0.0]
sols, results = relax_angles(θs)
out = mkpath("output")
open(joinpath(out, "heterobilayer.txt"), "w") do io
    println(io, "# hBN on graphene, mismatch $ϵ0: theta (deg), L (a), E_el, E_V (meV per monolayer cell), ",
            "div u at the lowest stacking")
    for r in results
        println(io, join((r.θ, r.L, r.E_el, r.E_V, r.dil_low), " "))
    end
end

### Figure: the stacking energy and the relative dilation at the smallest angle

θ = θs[end]
xs = ys = range(-1.1, 1.1, 221)
moire, Vxy, dilxy = relaxed_fields(θ, sols[end], xs, ys)
fig = Figure(size = (1050, 520), fontsize = 16)
lim = (-1.1, 1.1, -1.1, 1.1)
labels = (xlabelsize = 21, ylabelsize = 21, xticklabelsize = 17, yticklabelsize = 17, titlesize = 20)
ax1 = Axis(fig[1, 1]; title = L"stacking energy $V[\mathbf{\phi}(\mathbf{r})]$", xlabel = L"x / L", ylabel = L"y / L",
           limits = lim, labels...)
Colorbar(fig[1, 2], heatmap!(ax1, xs, ys, Vxy; colormap = :viridis); label = L"$V$ (meV/cell)", labelsize = 21,
         ticklabelsize = 17)
m = maximum(abs, dilxy)                                 # a diverging map centered on zero
ax2 = Axis(fig[1, 3]; title = L"relative dilation $\nabla \cdot (\mathbf{u}_1 - \mathbf{u}_2)$", xlabel = L"x / L",
           limits = lim, yticklabelsvisible = false, labels...)
Colorbar(fig[1, 4], heatmap!(ax2, xs, ys, dilxy; colormap = :balance, colorrange = (-m, m)); label = L"\%",
         labelsize = 21, ticklabelsize = 17)
A = 2π * inv(transpose(moire.G))                        # the moiré lattice vectors (columns, units of L)
cell = [Point2f(A * s) for s in ([0, 0], [1, 0], [0, 1], [-1, 1], [0, 0])]   # a moiré cell, AA at its corners
for ax in (ax1, ax2)
    lines!(ax, cell; color = :white, linewidth = 1.5, linestyle = :dash)
end
for c in (1, 3)
    colsize!(fig.layout, c, Aspect(1, 1.0))
end
θstr, Lstr = @sprintf("%g", θ), @sprintf("%.1f", moire.L * a_nm)      # θ = 0°, not 0.00°
Label(fig[0, 1:4], L"hBN on graphene, $\theta = %$θstr^\circ$, $L = %$Lstr$ nm"; fontsize = 22, tellwidth = false)
resize_to_layout!(fig)
file = joinpath(out, @sprintf("heterobilayer_%.2f.png", θ))
save(file, fig; px_per_unit = 2)
println("figure saved as ", file, ", data in ", joinpath(out, "heterobilayer.txt"))
