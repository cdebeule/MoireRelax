# Utilities for scripts: extrapolate, print_params, coef_rows, field_synthesizer

"""
    extrapolate(x, xn, un)

The Lagrange extrapolation to `x` of the solutions `un` at the points `xn` (e.g. the last solutions of a sweep over the
angle, as the start of the next); `ComplexF64[]` (start from zero) without points.
"""
function extrapolate(x, xn, un)
    isempty(un) && return ComplexF64[]
    # the Lagrange basis polynomial of the point i at x: 1 at xn[i], 0 at the other points
    weight(i) = prod((x - xn[j]) / (xn[i] - xn[j]) for j in eachindex(xn) if j != i; init = 1.0)
    return sum(weight(i) * un[i] for i in eachindex(xn))
end

"""
    print_params(title, rows)

Prints a box of parameters: each row is `(name, value)` or `(name, value, unit)`.
"""
function print_params(title, rows)
    println("|=================================================|")
    @printf("|%s|\n", rpad(lpad(title, (49 + length(title)) ÷ 2, '='), 49, '='))
    println("|=================================================|")
    for row in rows
        @printf("| %-9s:%24s %-12s |\n", row[1], row[2], length(row) > 2 ? row[3] : "")
    end
    println("|=================================================|")
end

"""
    coef_rows(Vg, tag, unit = "meV/cell")

The rows of `print_params` for the coefficients `[c1, c2, c3, p1, p3]` of a stacking potential, named `c1tag`, ….
"""
coef_rows(Vg, tag, unit = "meV/cell") = [(name * tag, v, unit) for (name, v) in zip(("c1", "c2", "c3", "p1", "p3"), Vg)]

"""
    field_synthesizer(moire, xs, ys)

The function ``c \\mapsto 2\\,\\mathrm{Re} \\sum_g c_g e^{i g \\cdot r}`` of a real field from its coefficients `c` on
the modes of `moire` (one per pair ±g), on the grid `xs` × `ys` (units L), for plots.
"""
function field_synthesizer(moire::MoireGeometry, xs, ys)
    Ex, Ey = cis.(real.(moire.g) .* xs'), cis.(imag.(moire.g) .* ys')         # e^{i gx x}, e^{i gy y}: modes × grid
    return c -> 2real.(transpose(Ex) * (c .* Ey))
end
