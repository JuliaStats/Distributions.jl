# Various algorithms for computing quantile

function quantile_bisect(d::ContinuousUnivariateDistribution, p::Real, lx::T, rx::T) where {T<:Real}
    rx < lx && throw(ArgumentError("empty bracketing interval [$lx, $rx]"))

    # In some special cases, e.g. #1501, rx == lx`
    # If the distribution is degenerate the check below can fail, hence we skip it
    if rx == lx
        # Returns `lx` of the same type as `(lx + rx) / 2`
        # For specific types such as `Float64` it is more performant than `oftype((lx + rx) / 2, lx)`
        return middle(lx)
    end

    # Rely on Roots' default tolerances for the bracketing solver. Unlike the previous
    # hand-rolled bisection, ITP uses a relative `xrtol = eps`, so it converges even for
    # brackets far from zero where an absolute tolerance is below the floating-point spacing
    # (#1611).
    x = find_zero(x -> cdf(d, x) - p, (lx, rx), ITP())

    # The quantile is the smallest `x` with `cdf(d, x) ≥ p`. The solver returns a point near
    # where `cdf(d, x) - p` changes sign, or any point where it is exactly zero, which can be
    # anywhere in a stretch where the cdf is flat at level `p` (#2125).
    return _smallest_reaching(d, p, x, oftype(x, lx))
end

# The `y` of the type of `x` where `cdf(d, y) ≥ p` starts to hold, `cdf(d, prevfloat(y)) < p ≤
# cdf(d, y)`, searched from `x`: first at the adjacent floating-point number, then in steps that
# double, then by bisection. For a monotone cdf this is the smallest `y` with `cdf(d, y) ≥ p`.
# The solver's bounds can be off by rounding, so the search may pass them. For `p = 0`, which
# every point reaches, the lower bound is the answer, as `minimum(d)` is for `quantile(d, 0)`.
function _smallest_reaching(d::ContinuousUnivariateDistribution, p::Real, x::Real, lo::Real)
    p <= 0 && return lo
    reaches(y) = cdf(d, y) >= p
    step = iszero(x) ? eps(one(x)) : 2 * eps(x)
    if reaches(x)
        b = x
        a = max(prevfloat(b), lo)
        while reaches(a)
            b = a
            b <= lo && (lo = oftype(b, -Inf))
            a = max(b - step, lo)
            step += step
        end
    else
        a = x
        b = nextfloat(a)
        while !reaches(b)
            isinf(b) && throw(ArgumentError("cdf(d, x) < $p for every x"))
            a = b
            b = a + step
            step += step
        end
    end
    # here `cdf(d, a) < p ≤ cdf(d, b)`
    while true
        m = _middle(a, b)
        (m <= a || m >= b) && return b
        if reaches(m)
            b = m
        else
            a = m
        end
    end
end

# A point between `a < b` that splits the floating-point numbers between them roughly in half, so
# that bisection ends within about as many steps as the type has bits, as in Roots' `Bisection`:
# zero if `a` and `b` have opposite signs, otherwise their midpoint in the order of the bits,
# or, for other floating-point types, their geometric mean while they are far apart.
function _middle(a::T, b::T) where {T<:Base.IEEEFloat}
    a < 0 < b && return zero(T)
    u, v = reinterpret(Unsigned, abs(a)), reinterpret(Unsigned, abs(b))
    m = reinterpret(T, (u >> 1) + (v >> 1) + (u & v & one(u)))
    return a < 0 ? -m : m
end
function _middle(a::T, b::T) where {T<:AbstractFloat}
    a < 0 < b && return zero(T)
    isinf(a) && return -floatmax(T)
    isinf(b) && return floatmax(T)
    iszero(a) && return nextfloat(a)
    iszero(b) && return prevfloat(b)
    x, y = minmax(abs(a), abs(b))
    y > 4 * x && return copysign(sqrt(x) * sqrt(y), a)
    return a / 2 + b / 2
end
function _middle(a::Real, b::Real)
    a < 0 < b && return zero(a)
    return a / 2 + b / 2
end

function quantile_bisect(d::ContinuousUnivariateDistribution, p::Real, lx::Real, rx::Real)
    return quantile_bisect(d, p, promote(lx, rx)...)
end

quantile_bisect(d::ContinuousUnivariateDistribution, p::Real) =
    quantile_bisect(d, p, minimum(d), maximum(d))

# if starting at mode, Newton is convergent for any unimodal continuous distribution, see:
#   Göknur Giner, Gordon K. Smyth (2014)
#   A Monotonically Convergent Newton Iteration for the Quantiles of any Unimodal
#   Distribution, with Application to the Inverse Gaussian Distribution
#   http://www.statsci.org/smyth/pubs/qinvgaussPreprint.pdf

function quantile_newton(d::ContinuousUnivariateDistribution, p::Real, xs::Real=mode(d))
    x = xs + (p - cdf(d, xs)) / pdf(d, xs)
    T = typeof(x)
    F(x) = cdf(d, x) - p
    f(x) = pdf(d, x)
    if 0 < p < 1
        # Newton's method with an ITP bracketing fallback: Roots switches to ITP whenever the
        # iteration brackets the root (sign change of `F`), which resolves the oscillation/stalling
        # observed for extreme quantiles (#2061, #1898). Roots' default tolerances are used.
        return find_zero((F, f), x, Newton(), ITP())
    elseif p == 0
        return T(minimum(d))
    elseif p == 1
        return T(maximum(d))
    else
        return T(NaN)
    end
end

function cquantile_newton(d::ContinuousUnivariateDistribution, p::Real, xs::Real=mode(d))
    x = xs + (ccdf(d, xs)-p) / pdf(d, xs)
    T = typeof(x)
    F(x) = ccdf(d, x) - p
    f(x) = -pdf(d, x)
    if 0 < p < 1
        return find_zero((F, f), x, Newton(), ITP())
    elseif p == 1
        return T(minimum(d))
    elseif p == 0
        return T(maximum(d))
    else
        return T(NaN)
    end
end

function invlogcdf_newton(d::ContinuousUnivariateDistribution, lp::Real, xs::Real=mode(d))
    T = typeof(lp - logpdf(d,xs))
    F(x) = logcdf(d, x) - lp
    f(x) = exp(logpdf(d, x) - logcdf(d, x))
    if -Inf < lp < 0
        x0 = T(xs)
        x = lp < logcdf(d,x0) ?
            x0 - exp(lp - logpdf(d,x0) + logexpm1(max(logcdf(d,x0)-lp,0))) :
            x0 + exp(lp - logpdf(d,x0) + log1mexp(min(logcdf(d,x0)-lp,0)))
        return find_zero((F, f), x, Newton(), ITP())
    elseif lp == -Inf
        return T(minimum(d))
    elseif lp == 0
        return T(maximum(d))
    else
        return T(NaN)
    end
end

function invlogccdf_newton(d::ContinuousUnivariateDistribution, lp::Real, xs::Real=mode(d))
    T = typeof(lp - logpdf(d,xs))
    F(x) = logccdf(d, x) - lp
    f(x) = -exp(logpdf(d, x) - logccdf(d, x))
    if -Inf < lp < 0
        x0 = T(xs)
        x = lp < logccdf(d,x0) ?
            x0 + exp(lp - logpdf(d,x0) + logexpm1(max(logccdf(d,x0)-lp,0))) :
            x0 - exp(lp - logpdf(d,x0) + log1mexp(min(logccdf(d,x0)-lp,0)))
        return find_zero((F, f), x, Newton(), ITP())
    elseif lp == -Inf
        return T(maximum(d))
    elseif lp == 0
        return T(minimum(d))
    else
        return T(NaN)
    end
end

# A macro: specify that the quantile (and friends) of distribution D
# is computed using the newton method
macro quantile_newton(D)
    esc(quote
        quantile(d::$D, p::Real) = quantile_newton(d,p)
        cquantile(d::$D, p::Real) = cquantile_newton(d,p)
        invlogcdf(d::$D, lp::Real) = invlogcdf_newton(d,lp)
        invlogccdf(d::$D, lp::Real) = invlogccdf_newton(d,lp)
    end)
end
