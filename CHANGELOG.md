# Changes

## 0.2.2

Simpler code, with the same speed and the same results:

- `sincos2pi` calls Base's own polynomial kernels of the sine and cosine (`Base.Math.sin_kernel`, `cos_kernel`)
  instead of a copy of openlibm's kernels with their coefficients: seven lines, with the same accuracy (within 2 ulp)
  and speed. It keeps the grid loops vectorized, which makes relaxations 13 to 23% faster on one thread and up to 16%
  faster on 8 (measured again, on the test computer of the reference).
- `minimize_lbfgs`: its LBFGS loop is restructured (the two-loop recursion over the stored pairs, the line search's
  functions as local closures, the accepted step evaluated only when the line search did not just evaluate it) and
  takes the same steps as before, to the last bit. With keywords for `Optim.Options`, Optim now runs directly on
  `only_fg!(fg!)` (one more evaluation, at `x0`).
- the kernels of the LBFGS objective index the solver's vector through its complex view, as `transform!` does, and
  skip the bounds checks, which makes them 40% faster on one thread
- the grid loops write the forces in the chunk loops themselves, and `Workspace` stores the FFT positions of its modes
  as a 1 × n matrix, as `WorkspaceC3` stores its 3 × n, so that one indexing serves both
- smaller simplifications: `transform!` is one plain loop, `extrapolate` names the Lagrange weight of each point, the
  wavevector of reciprocal coordinates is computed by one function (`MoireGeometry` and the check of the modes)
- `check_modes(moire, ws)`, `before_fft(fft_threads)` and `default_fft_threads(Ns)` are declared public, so that
  packages building on MoireRelax use them instead of copies (reference, Building on MoireRelax); `relax_moire`'s
  check of the geometry is `check_modes`, with the same `DimensionMismatch`
- the comments in the code and the reference rewritten to be self-contained, with the speedup of each optimization
  measured again
- a new example, `examples/trilayer_field.jl` (pull request #14), described in `examples/README.md`: a twisted
  trilayer of R-stacked MoS2 in a perpendicular electric field, with its polarization, field sweeps and the sliding of
  the outer layers; the environment of the examples gains JLD2

## 0.2.1

Faster grid loops and LBFGS, the same results (from pull request #13, on 0.2). A 400-shell relaxation of twisted
bilayer graphene takes about 30% less time with 8 threads and 20% less with one (on the test computer of the
reference):

- `sincos2pi`: the sine and cosine of $2\pi s$ without branches (an exact reduction of $s$ and openlibm's kernels,
  within 2 ulp), used by `harmonics`, so that the grid loops of `stacking_energy!` vectorize
- the grid loops run over chunks of consecutive points (at most 512, at least one per thread while a chunk keeps
  64), each a `@simd ivdep` loop
- `minimize_lbfgs` runs Optim's LBFGS iterations (its defaults, Hager–Zhang line search, restarts and stopping rules)
  in a loop of its own without Optim's copies of every vector, and returns an `LBFGSResult` on which Optim's
  accessors work; with keywords for `Optim.Options`, Optim runs as before
- LineSearches is a direct dependency (it came with Optim already)

## 0.2.0

Faster threaded evaluation, FFT plans in about a millisecond, a simpler way to pass the stacking potential, and
updated documentation and examples. Breaking:

- `ws.N` is the tuple `(N1, N2)` for every workspace (it was a number for some): scripts that used it as a number
  need `ws.N[1]` or `prod(ws.N)`.
- `relax_moire` throws a `DimensionMismatch` for a geometry that is not on the modes of the workspace (a geometry of
  another workspace with as many modes, e.g. another supercell, gave wrong energies without an error).
- `to_grid!`, `scalar_to_grid!`, `from_grid!` and `stacking_energy!` take `Workspace` and `WorkspaceC3` only.

Other changes:

- defaults: `FFTW.ESTIMATE` plans (was `MEASURE`), threaded FFTs on grids of at least 180 points per direction (up
  to 8 threads, `fft_threads`), and LBFGS history `m = 5` (was 10)
- threaded FFTs are safe while other relaxations run: Polyester's tasks are put to sleep only when all of them could
  first be reserved
- new: `StackingPotential`, `Interface` and `layer_compliances`; `transfer_modes` expands a C3 solution to its stars;
  workspaces and geometries print a one-line summary; the internals that MoireRelaxBuckling uses are declared
  `public` (Julia 1.11 and later)
- dependencies: PolyesterWeave and ThreadingUtilities (already dependencies of Polyester) are direct ones; an
  environment that loads MoireRelax from its folder needs `Pkg.resolve()` once
- E_el and E_V separately can differ from earlier runs by a few 1e-7 meV/cell (the total by about 1e-12): different
  iterates that meet the same convergence criterion

## 0.1.0

The first public version.
