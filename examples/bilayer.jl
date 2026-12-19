# Twisted bilayer graphene: relaxation of the relative displacement u = u1 - u2 at a few twist angles, with C3 symmetry,
# and a figure of the relaxed moiré at the smallest angle: the stacking energy, the displacement and the local twist.
# Run from the repository root with `julia -t auto --project=examples examples/bilayer.jl` (examples/Project.toml has
# CairoMakie; see the README). The figure is written to output/bilayer_<θ>.png, in the folder the script is run from.

using MoireRelax, StaticArrays, Printf, CairoMakie

# graphene (Carr et al., Phys. Rev. B 98, 224102 (2018)), in meV per monolayer cell: the Lamé constants (λ + μ is the
# 2D bulk modulus, μ the shear modulus) and the stacking potential (Carr's coefficients halved, see the README)
const μ, λ = 47352.0, 69518.0 - 47352.0
const V = StackingPotential(4.064 / 2, -0.374 / 2, -0.095 / 2, 0, 0)

# relaxations at the angles θs (degrees, downward) with N_shell shells, each started from the extrapolation of the
# last three solutions; returns the solutions u and the energies E = E_el + E_V
function relax_angles(θs; N_shell = 30)
    ws = WorkspaceC3(N_shell, 1)                        # one field, u = u1 - u2: the same workspace at every angle
    K = 2layer_compliances(λ, μ)                        # compliances of u: the two layers in series
    C = fill(stiffness(V), 1, 1)                        # curvature of V at its minimum (AB): preconditions the solver
    sols, Es = Matrix{ComplexF64}[], Float64[]
    for θ in θs
        moire = MoireGeometry(moire_matrix(θ), ws)
        potential!(dVdu, u) = stacking_energy!(Interface(V), dVdu, u, moire, ws)
        prev = max(1, length(sols) - 2):length(sols)
        u0 = extrapolate(θ, θs[prev], sols[prev])
        res = relax_moire(potential!, K, C, moire, ws; u0, label = @sprintf("θ = %.2f°", θ))
        umax = maximum(abs, to_grid!(ws, res.u, moire))  # largest |u1 - u2| on the grid (units of a)
        @printf("    max |u1 - u2| = %.3f a   (%.1f%% of the AB-BA distance a/√3)\n", umax, 100umax * sqrt(3))
        push!(sols, res.u)
        push!(Es, res.E_el + res.E_V)
    end
    return sols, Es
end

# the stacking energy, the displacement u_x + i u_y (units a) and the local twist angle of the solution u at the angle
# θ, at the Cartesian points xs × ys (units of the moiré period L)
function relaxed_fields(θ, u, xs, ys; N_shell = 30)
    ws = WorkspaceC3(N_shell, 1, 192)                   # the same modes on a finer grid, for smooth maps
    moire = MoireGeometry(moire_matrix(θ), ws)
    D = to_grid!(ws, u, moire)[:, :, 1]                 # u on the grid of the moiré cell
    Vr = [first(V(ϕ0 + SA[real(w), imag(w)])) for (ϕ0, w) in zip(ws.ϕ0, D)]   # V at the relaxed stacking ϕ0 + u
    twist = θ .+ rad2deg.(scalar_to_grid!(ws, u[:, 2] ./ (2moire.L), moire)) # θ + ½ ẑ⋅∇×u
    return moire, (grid_to_points(F, ws, moire, xs, ys) for F in (Vr, D, twist))...
end

θs = [1.2, 1.0, 0.8, 0.6]
sols, Es = relax_angles(θs)
θ = θs[end]
xs = ys = range(-1.1, 1.1, 221)
moire, Vxy, uxy, twistxy = relaxed_fields(θ, sols[end], xs, ys)

### Figure

# labels as LaTeX strings: the parts between $ are math, the rest text (Makie renders both with MathTeXEngine)
fig = Figure(size = (1500, 520), fontsize = 16)
lim = (-1.1, 1.1, -1.1, 1.1)                            # the heatmaps fill the axes (the arrows at the edge are clipped)
labels = (xlabelsize = 21, ylabelsize = 21, xticklabelsize = 17, yticklabelsize = 17, titlesize = 20)
ax1 = Axis(fig[1, 1]; title = L"stacking energy $V[\mathbf{\phi}(\mathbf{r})]$", xlabel = L"x / L", ylabel = L"y / L",
           limits = lim, labels...)
Colorbar(fig[1, 2], heatmap!(ax1, xs, ys, Vxy; colormap = :viridis); label = L"$V$ (meV/cell)", labelsize = 21,
         ticklabelsize = 17)
ax2 = Axis(fig[1, 3]; title = L"displacement $\mathbf{u} = \mathbf{u}_1 - \mathbf{u}_2$", xlabel = L"x / L",
           limits = lim, yticklabelsvisible = false, labels...)
Colorbar(fig[1, 4], heatmap!(ax2, xs, ys, abs.(uxy); colormap = :magma); label = L"$|\mathbf{u}|$ ($a$)",
         labelsize = 21, ticklabelsize = 17)
sub = 5:8:length(xs)                                    # arrows on a coarse subgrid, centered on their points,
umax = maximum(abs, uxy)                                # the longest 0.07 L (a bit less than their spacing)
arrows2d!(ax2, xs[sub], ys[sub], real.(uxy[sub, sub]), imag.(uxy[sub, sub]); align = :center,
          lengthscale = 0.07 / umax, minshaftlength = 0, shaftwidth = 1.5, tipwidth = 5, tiplength = 6, color = :black)
ax3 = Axis(fig[1, 5]; title = L"local twist angle $\theta + \frac{1}{2} \hat{z} \cdot \nabla \times \mathbf{u}$",
           xlabel = L"x / L", limits = lim, yticklabelsvisible = false, labels...)
Colorbar(fig[1, 6], heatmap!(ax3, xs, ys, twistxy; colormap = :viridis); label = L"$\theta_\mathrm{loc}$ ($^\circ$)",
         labelsize = 21, ticklabelsize = 17)
# a moiré cell, the rhombus of the lattice vectors L1 and L2 - L1, and its stackings: at r = s1 L1 + s2 L2 the rigid
# disregistry is s1 a1 + s2 a2 (cell_coordinates), so AA is at the corners, AB at s = (1/3, 1/3) and BA at (-1/3, 2/3)
A = 2π * inv(transpose(moire.G))                        # the moiré lattice vectors L1, L2 (columns, units of L)
cell = [Point2f(A * s) for s in ([0, 0], [1, 0], [0, 1], [-1, 1], [0, 0])]
for ax in (ax1, ax2, ax3)
    lines!(ax, cell; color = :white, linewidth = 1.5, linestyle = :dash)
    for (name, s) in (("AA", [0, 0]), ("AB", [1, 1] / 3), ("BA", [-1, 2] / 3))
        text!(ax, Point2f(A * s); text = name, align = (:center, :center), fontsize = 16, font = :bold,
              color = :white, strokecolor = :black, strokewidth = 1)
    end
end
for c in (1, 3, 5)
    colsize!(fig.layout, c, Aspect(1, 1.0))             # square axes that fill their cells: the colorbars match them
end
θstr, Lstr, Estr = @sprintf("%.2f", θ), @sprintf("%.1f", moire.L), @sprintf("%.3f", Es[end])
Label(fig[0, 1:6], L"twisted bilayer graphene, $\theta = %$θstr^\circ$, $L = %$Lstr$ $a$, $E = %$Estr$ meV/cell";
      fontsize = 22, tellwidth = false)                 # over all columns, centered
resize_to_layout!(fig)                                  # the figure takes the size of its content
file = joinpath(mkpath("output"), @sprintf("bilayer_%.2f.png", θ))
save(file, fig; px_per_unit = 2)
println("figure saved as ", file)
