# Examples

Scripts that use MoireRelax on complete problems. `Project.toml` in this folder is their environment: run
`julia --project=examples -e 'using Pkg; Pkg.instantiate()'` once from the repository root, then a script, e.g.
`julia -t auto --project=examples examples/bilayer.jl`. They write their figures and data to `output/`.

| Script | Contents |
|---|---|
| `bilayer.jl` | a twisted bilayer at a few angles, with a figure of the relaxed moiré (CairoMakie) |
| `bilayer_sweep.jl` | the same swept from 2° to 0.01°, with the shells following the angle: the Fourier components of the relaxation and the energies against the angle |
| `trilayer.jl` | an alternating-twist trilayer, relaxed layer by layer |
| `trilayer_field.jl` | a twisted homotrilayer with the twist angles θ and −nθ in a perpendicular electric field: angle and field sweeps, its polarization, and the sliding of the outer layers, with figures of the local energies and polarization, of the net polarization against the field and of the sliding ([below](#twisted-trilayers-in-a-field)) |

## Twisted trilayers in a field

`trilayer_field.jl` relaxes three identical layers whose interfaces are twisted by $\theta$ (layers 1 and 2) and
$-n\theta$ (layers 2 and 3), with $n$ an integer ($n = 1$: the alternating twist of `trilayer.jl`). With $\phi_0$ the
rigid disregistry of the first interface, the local stackings are

$$\phi_{12} = \phi_0 + u_1 - u_2, \qquad \phi_{23} = -n\phi_0 + u_2 - u_3, \qquad
\phi_{13} = \phi_{12} + \phi_{23} = (1 - n)\phi_0 + u_1 - u_3,$$

so that the trilayer is periodic in the moiré cell of the first interface (the cell of the second fits $n^2$ times in
it). In a perpendicular field $E$ (V/nm), the energy per monolayer cell is

$$E_\mathrm{tot} = E_\mathrm{el} + \big\langle V_1(\phi_{12}) + V_1(\phi_{23}) + V_2(\phi_{13}) \big\rangle - E \langle P \rangle,
\qquad P = P_1(\phi_{12}) + P_1(\phi_{23}) + P_2(\phi_{13}),$$

with the stacking energies $V_1$ of neighboring layers and $V_2$ of the outer pair, and $P$ the out-of-plane dipole per
cell of the interfaces (e Å), which couples to the field as in D. Bennett,
[Phys. Rev. B **105**, 235445](https://doi.org/10.1103/PhysRevB.105.235445) (2022). All four are D3 series, with the
coefficients `[c1, c2, c3, p1, p3]` of `VdV_fast` (`docs/reference.md`, Geometry and stacking potential), so that the
field only changes the coefficients, to $V_1 - 100 E P_1$ and $V_2 - 100 E P_2$ (meV/cell; 1 V/nm times 1 e Å is
100 meV). Each relaxation also returns $\langle P\rangle$.

**Fields.** The energy does not depend on the center of mass $u_1 + u_2 + u_3$, which relaxes for free. The two fields
are $u_a = u_1 - u_3$ and $u_s = u_1 - 2u_2 + u_3$, with $u_1 - u_2 = (u_a + u_s)/2$ and $u_2 - u_3 = (u_a - u_s)/2$,
and $E_\mathrm{el} = E_1[u_a]/2 + E_1[u_s]/6$, with $E_1$ the elastic energy of one layer: the compliances are
$2/(\lambda + 2\mu)$, $2/\mu$ for $u_a$ and $6/(\lambda + 2\mu)$, $6/\mu$ for $u_s$ (`model`). The preconditioner
couples each field to the stiffness $k$ of $V_1 - 100 E P_1$ at its minimum.

**Polarization.** The dipole of an R-stacked interface is odd in $\phi$,
$P_1(\phi) = -2\sum_n \big[p_1 \sin(b_n \cdot \phi) + p_3 \sin(2b_n \cdot \phi)\big]$, so that its AB and BA stackings
have opposite dipoles: at AB, $\phi = (a_1 + a_2)/3$, $P_1 = -3\sqrt3\,(p_1 - p_3)$. The script takes the DFT fit of
Bennett for 3R MoS2 (Table II of his supplementary information), $p_0 = \varphi_1 f_1 + \varphi_3 f_3$ with
$\varphi_1 = 0.134 \times 10^{-2}$ and $\varphi_3 = -0.0288 \times 10^{-2}$ e Å. His odd stars $f_1$ and $f_3$ (his
Eq. 4) are $\sum_n \sin(b_n \cdot \phi)$ and $\sum_n \sin(2b_n \cdot \phi)$, so that $p_1 = -\varphi_1/2$ and
$p_3 = -\varphi_3/2$, and $P_1 = 0.0042$ e Å at AB (0.77 pC/m for $a = 3.18$ Å). The field keeps the C3 symmetry, so
that the angle and field sweeps can run on a `WorkspaceC3`.

**Sliding.** A shift $\delta$ of layer 1 against layer 3, added to $u_a$, moves $\phi_{12}$ and $\phi_{23}$ by
$\delta/2$ each. Where the first interface has the stacking AA ($\phi_{12} = 0$), the second then has the stacking
$\Delta = (n + 1)\delta/2$, the configuration of the trilayer: for $n = 1$, $\Delta = 0$ is AtA and
$\Delta = (a_1 + a_2)/3$ is AtB (`δ_of`, `config_coordinates`; with $n = -1$, $\Delta$ does not depend on $\delta$).
`shift_scan`, `shift_map` and `shift_sweep` relax at fixed configurations, each from the solution of the previous one,
on a `Workspace`, since a shift breaks the C3 symmetry. The relaxation is stationary in $u$, so the derivative of the
relaxed energy with respect to $\delta$ is the mean force $\langle \partial V/\partial u_a \rangle$ (`mean_force`),
which `shift_minimize` takes as the gradient of an LBFGS in $\delta$. Each of its evaluations is a relaxation, which
needs a tighter tolerance than the outer one.

**Field sweeps.** `field_sweep` follows the fields `Es` at one angle, each from the previous state: a poling path, or
a hysteresis loop `loop_path(Emax, ΔE)`, from 0 to `Emax`, down to `-Emax` and up to `Emax` again (passes 1, 2 and 3).
At the fields in `probes`, it also relaxes from a cold start and from `n_kick` random kicks of the state (of size
`seed` in the scaled variables of LBFGS; on a `WorkspaceC3` they keep the C3 symmetry), saves these states, and reports
any of them that is lower than the branch; `follow = :lowest` goes on from the lowest.

**Tolerance.** The runs use `atol = 1e-7`, the absolute gradient in the scaled variables of LBFGS. Their energies are
within $3 \times 10^{-12}$ meV/cell of those at `atol = 1e-9`; tighter values often end on the energy instead, which no
longer changes in double precision, and `relax_moire` then reports that the relaxation did not converge.

**Parameters.** The runs at the end of the script relax R-stacked MoS2 with $n = 2$, with the Lamé constants
($\mu = G$, $\lambda = K - G$) and the stacking energy of 0° MoS2 in Table I of Carr et al.,
[Phys. Rev. B **98**, 224102](https://doi.org/10.1103/PhysRevB.98.224102) (2018), and the dipole of Bennett
(Polarization). The set of graphene of the other examples, without polarization, is there as comments.
The runs take about 20 s with two threads.

**Figures.** After the runs, the script draws three figures from their files (CairoMakie), into the same folder:

- `maps_<θ>_E<E>.png` (`figure_maps(0.5, 1.0)`, the last state of the field sweep): over the moiré, the local
  stacking energy $V_1(\phi_{12}) + V_1(\phi_{23}) + V_2(\phi_{13})$, the elastic energy density of the three layers,
  the electric energy $-EP$ and the polarization $P$, with their means $\langle V\rangle$, $E_\mathrm{el}$,
  $-E\langle P\rangle$ and $\langle P\rangle$ in the title. `local_maps` computes them on a grid of 192 points with the
  modes of the run. The elastic energy density of a layer is $\frac{\lambda + \mu}{2}(\nabla\cdot u)^2 +
  \frac{\mu}{2}|\gamma|^2$, with $\gamma = (\partial_x + i\partial_y)(u_x + iu_y)$ its shear strain, so that a rotation
  costs nothing; the strains are fourth-order differences on the grid, and the mean of the map agrees with
  $E_\mathrm{el}$ to about $10^{-5}$.
- `field_<θ>.png` (`figure_field`): along the field sweep, $\langle P\rangle$ in units of the dipole $P_\mathrm{AB}$ of
  an AB interface, and the changes of the elastic, stacking and electric energies and of their sum from $E = 0$. The
  energy `E_V` of the runs is the mean of $V - EP$, so that the stacking energy is `E_V` $+ E\langle P\rangle$.
- `sliding_<θ>.png` (`figure_sliding`): the relaxed energy over the configurations $\Delta = t_1 a_1 + t_2 a_2$ of the
  shift map, with the mean force as arrows, its lowest point and the minimum of `shift_minimize`, and $\langle P\rangle$
  over the same configurations.

**Files.** JLD2, in `output/trilayer_field/RtMoS2_n2/` (`folder`), and in its subfolder `C3/` for the runs with
`symmetry = :C3`:

| File | Written by | Contents |
|---|---|---|
| `params_<N_shell>.jld2` | every run | `n`, `μ`, `λ`, `V1g`, `V2g`, `Pg1`, `Pg2`, `E`, `N_shell`, `bvecs`, `symmetry` (and `δ`) |
| `u_<θ>_<N_shell>.jld2`, or `u_<θ>_E<E>_<N_shell>.jld2` in a field | `run_sweep` | `θ`, `n`, `E`, `E_el`, `E_V` and the solution: `ua_para`, `ua_perp`, `us_para`, `us_perp` (per mode), `δ`, `converged`, and `P` ($\langle P\rangle$) |
| `u_<θ>_E<E>_p<pass>_<N_shell>.jld2`, and `…_p<pass>_<name>_<N_shell>.jld2` for the probes | `field_sweep` | the same, with `pass` and `name` (`branch`, `cold`, `kick1`, …) |
| `loop_<θ>_<N_shell>.jld2` | `field_sweep` | `Es`, `pass`, `P`, `E_el`, `E_V` along the path, and the probes |
| `u_<θ>_<t>_<N_shell>.jld2`, `shift_<θ>_<N_shell>.jld2` | `shift_scan`, `shift_sweep` | each state (with `t`), and the energies `E` at the shifts `ts` |
| `shiftmap_<θ>_<N_shell>.jld2` | `shift_map` | `t1s`, `t2s`, and on them the energies `Emap`, the polarizations `Pmap` and the mean forces `Fmap` (meV/cell/$a$) |
| `u_<θ>_dmin_<N_shell>.jld2` | `shift_minimize` | the state at the minimum, with its configuration `t` |
