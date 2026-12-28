"""
    truncated(d0::UnivariateDistribution; [lower::Real], [upper::Real])
    truncated(d0::UnivariateDistribution, lower::Real, upper::Real)

A _truncated distribution_ `d` of a distribution `d0` to the interval
``[l, u]=```[lower, upper]` has the probability density (mass) function:

```math
f(x; d_0, l, u) = \\frac{f_{d_0}(x)}{P_{Z \\sim d_0}(l \\le Z \\le u)}, \\quad x \\in [l, u],
```
where ``f_{d_0}(x)`` is the probability density (mass) function of ``d_0``.

The function throws an error if ``l > u``.

```julia
truncated(d0; lower=l)           # d0 left-truncated to the interval [l, Inf)
truncated(d0; upper=u)           # d0 right-truncated to the interval (-Inf, u]
truncated(d0; lower=l, upper=u)  # d0 truncated to the interval [l, u]
truncated(d0, l, u)              # d0 truncated to the interval [l, u]
```

The function falls back to constructing a [`Truncated`](@ref) wrapper.

# Implementation

To implement a specialized truncated form for distributions of type `D`, one or more of the
following methods should be implemented:
- `truncated(d0::D, l::T, u::T) where {T <: Real}`: interval-truncated
- `truncated(d0::D, ::Nothing, u::Real)`: right-truncated
- `truncated(d0::D, l::Real, u::Nothing)`: left-truncated
"""
function truncated end
function truncated(d::UnivariateDistribution, l::Real, u::Real)
    return truncated(d, promote(l, u)...)
end
function truncated(
    d::UnivariateDistribution;
    lower::Union{Real,Nothing}=nothing,
    upper::Union{Real,Nothing}=nothing,
)
    return truncated(d, lower, upper)
end
function truncated(d::UnivariateDistribution, ::Nothing, u::Real)
    # (log)tp = (log) P(X ≤ u) where X ~ d
    loguccdf = logccdf(d, u)
    logucdf = logtp = _logucdf(d, u, loguccdf)
    ucdf = tp = exp(logucdf)

    u, args... = promote(
        u, oftype(logucdf, -Inf), zero(logucdf), logucdf, loguccdf, zero(ucdf), ucdf, tp, logtp,
    )
    Truncated(d, nothing, u, args...)
end
function truncated(d::UnivariateDistribution, l::Real, ::Nothing)
    # (log)tp = (log) P(X ≥ l) where X ~ d
    loglcdf = _logcdf_noninclusive(d, l)
    loglccdf = logtp = _loglccdf(d, l, loglcdf)
    lcdf = exp(loglcdf)
    tp = exp(logtp)

    l, args... = promote(
        l, loglcdf, loglccdf, zero(loglcdf), oftype(loglcdf, -Inf), lcdf, one(lcdf), tp, logtp,
    )
    Truncated(d, l, nothing, args...)
end
truncated(d::UnivariateDistribution, ::Nothing, ::Nothing) = d
function truncated(d::UnivariateDistribution, l::T, u::T) where {T <: Real}
    l <= u || error("the lower bound must be less or equal than the upper bound")

    loglcdf = _logcdf_noninclusive(d, l)
    loglccdf = _loglccdf(d, l, loglcdf)
    lcdf = exp(loglcdf)

    loguccdf = logccdf(d, u)
    logucdf = _logucdf(d, u, loguccdf)
    ucdf = exp(logucdf)

    # (log)tp = (log) P(l ≤ X ≤ u) where X ~ d
    # If `l` is above the median, P(X ≤ u) - P(X < l) cancels
    logtp = if loglcdf < -logtwo
        logsubexp(loglcdf, logucdf)
    else
        logsubexp(loglccdf, loguccdf)
    end
    tp = exp(logtp)

    Truncated(d, promote(l, u, loglcdf, loglccdf, logucdf, loguccdf, lcdf, ucdf, tp, logtp)...)
end

# log P(X ≥ l) and log P(X ≤ u) where X ~ d, given the log of the complementary probability.
# The complement is inaccurate if that probability is close to one, and its derivatives can be NaN if
# it is zero. Usually neither is the case, and each bound requires only one evaluation of `d`.
function _loglccdf(d::UnivariateDistribution, l::Real, loglcdf::Real)
    return -Inf < loglcdf < -logtwo ? log1mexp(loglcdf) : _logccdf_inclusive(d, l)
end
function _logucdf(d::UnivariateDistribution, u::Real, loguccdf::Real)
    return -Inf < loguccdf < -logtwo ? log1mexp(loguccdf) : logcdf(d, u)
end

"""
    Truncated

Generic wrapper for a truncated distribution.

The *truncated normal distribution* is a particularly important one in the family of truncated distributions.
Unlike the general case, truncated normal distributions support `mean`, `mode`, `modes`, `var`, `std`, and `entropy`.
"""
struct Truncated{D<:UnivariateDistribution, S<:ValueSupport, T<: Real, TL<:Union{T,Nothing}, TU<:Union{T,Nothing}} <: UnivariateDistribution{S}
    untruncated::D      # the original distribution (untruncated)
    lower::TL     # lower bound
    upper::TU     # upper bound
    loglcdf::T    # log-cdf of lower bound (exclusive): log P(X < lower)
    loglccdf::T   # log-ccdf of lower bound (inclusive): log P(X ≥ lower)
    logucdf::T    # log-cdf of upper bound (inclusive): log P(X ≤ upper)
    loguccdf::T   # log-ccdf of upper bound (exclusive): log P(X > upper)
    lcdf::T       # cdf of lower bound (exclusive): P(X < lower)
    ucdf::T       # cdf of upper bound (inclusive): P(X ≤ upper)

    tp::T         # the probability of the truncated part, i.e. ucdf - lcdf
    logtp::T      # log(tp), i.e. log(ucdf - lcdf)

    function Truncated(
            d::UnivariateDistribution, l::TL, u::TU,
            loglcdf::T, loglccdf::T, logucdf::T, loguccdf::T,
            lcdf::T, ucdf::T, tp::T, logtp::T,
        ) where {T <: Real, TL <: Union{T,Nothing}, TU <: Union{T,Nothing}}
        new{typeof(d), value_support(typeof(d)), T, TL, TU}(
            d, l, u, loglcdf, loglccdf, logucdf, loguccdf, lcdf, ucdf, tp, logtp,
        )
    end
end

const LeftTruncated{D<:UnivariateDistribution,S<:ValueSupport,T<:Real} = Truncated{D,S,T,T,Nothing}
const RightTruncated{D<:UnivariateDistribution,S<:ValueSupport,T<:Real} = Truncated{D,S,T,Nothing,T}

### Constructors of `Truncated` are deprecated - users should call `truncated`
@deprecate Truncated(d::UnivariateDistribution, l::Real, u::Real) truncated(d, l, u)
@deprecate(
    Truncated(d::UnivariateDistribution, l::T, u::T, lcdf::T, ucdf::T, tp::T, logtp::T) where {T <: Real},
    Truncated(
        d,
        promote(
            l, u,
            log(lcdf), _loglccdf(d, l, log(lcdf)), log(ucdf), logccdf(d, u),
            lcdf, ucdf, tp, logtp,
        )...,
    ),
)

function truncated(d::Truncated, l::T, u::T) where {T<:Real}
    return truncated(
        d.untruncated,
        d.lower === nothing ? l : max(l, d.lower),
        d.upper === nothing ? u : min(u, d.upper),
    )
end
function truncated(d::Truncated, ::Nothing, u::Real)
    return truncated(d.untruncated, d.lower, d.upper === nothing ? u : min(u, d.upper))
end
function truncated(d::Truncated, l::Real, ::Nothing)
    return truncated(d.untruncated, d.lower === nothing ? l : max(l, d.lower), d.upper)
end

namedparams(d::Truncated) = (; d.untruncated, d.lower, d.upper)
partype(d::Truncated{<:UnivariateDistribution,<:ValueSupport,T}) where {T<:Real} = promote_type(partype(d.untruncated), T)

Base.eltype(::Type{<:Truncated{D}}) where {D<:UnivariateDistribution} = eltype(D)
Base.eltype(d::Truncated) = eltype(d.untruncated)

### range and support

islowerbounded(d::RightTruncated) = islowerbounded(d.untruncated)
islowerbounded(d::Truncated) = islowerbounded(d.untruncated) || isfinite(d.lower)

isupperbounded(d::LeftTruncated) = isupperbounded(d.untruncated)
isupperbounded(d::Truncated) = isupperbounded(d.untruncated) || isfinite(d.upper)

minimum(d::RightTruncated) = minimum(d.untruncated)
minimum(d::Truncated) = max(minimum(d.untruncated), d.lower)

maximum(d::LeftTruncated) = maximum(d.untruncated)
maximum(d::Truncated) = min(maximum(d.untruncated), d.upper)

function insupport(d::Truncated{<:UnivariateDistribution,<:Union{Discrete,Continuous}}, x::Real)
    return _in_closed_interval(x, d.lower, d.upper) && insupport(d.untruncated, x)
end

### evaluation

# The functions below evaluate differences of probabilities of the untruncated distribution. These
# cancel if both probabilities are close to one, so the lower tails P(X ≤ x) are used below the
# median and the upper tails P(X > x) above it.

# whether P(X < lower) ≥ 1/2 and whether P(X ≤ upper) < 1/2, for X ~ d.untruncated
_lower_above_median(d::Truncated) = d.loglcdf >= -logtwo
_upper_below_median(d::Truncated) = d.logucdf < -logtwo

# log(1 - exp(a - b)) for log probabilities a ≤ b (up to rounding), and -Inf if a == b == -Inf.
# In contrast to `logsubexp(a, b) - b`, results close to zero are accurate even if a and b are large.
function _log1mexp_ratio(a::Real, b::Real)
    a == b && return oftype(a - b, -Inf)
    return log1mexp(min(a - b, zero(a - b)))
end

# clamp `x` to the support, converting a bound to the type of `x` only where it replaces `x`
# (the bound of a discrete distribution may be infinite or lie between two support points)
function _clamp_to_support(d::Truncated, x)
    min_x, max_x = extrema(d)
    return x < min_x ? oftype(x, min_x) : x > max_x ? oftype(x, max_x) : x
end

# `invlogcdf(d0, lp)` and `invlogccdf(d0, lp)`, but based on `quantile` and `cquantile` unless `exp(lp)`
# underflows since these support more number types (e.g. dual numbers)
function _invlogcdf(d0::UnivariateDistribution, lp::AbstractFloat)
    p = exp(lp)
    return p >= floatmin(p) ? quantile(d0, p) : invlogcdf(d0, lp)
end
_invlogcdf(d0::UnivariateDistribution, lp::Real) = quantile(d0, exp(lp))
function _invlogccdf(d0::UnivariateDistribution, lp::AbstractFloat)
    p = exp(lp)
    return p >= floatmin(p) ? cquantile(d0, p) : invlogccdf(d0, lp)
end
_invlogccdf(d0::UnivariateDistribution, lp::Real) = cquantile(d0, exp(lp))

# whether to compute the quantile of p from the upper tail, given whether p ≥ 1/2
function _quantile_from_upper_tail(d::Truncated, upper_half::Bool)
    return _lower_above_median(d) || (upper_half && !_upper_below_median(d))
end

# quantile of p = 1 - q
function _quantile(d::Truncated, p::Real, q::Real)
    _tp_underflows(d) && return _quantile_log(d, log(p), log(q))
    d0 = d.untruncated
    x = if _quantile_from_upper_tail(d, p >= 1//2)
        # P(X > x) = P(X > upper) + q P(lower ≤ X ≤ upper)
        cquantile(d0, exp(d.loguccdf) + q * d.tp)
    else
        # P(X ≤ x) = P(X < lower) + p P(lower ≤ X ≤ upper)
        quantile(d0, d.lcdf + p * d.tp)
    end
    return _clamp_to_support(d, x)
end
function _quantile_log(d::Truncated, logp::Real, logq::Real)
    d0 = d.untruncated
    x = if _quantile_from_upper_tail(d, logp >= -logtwo)
        _invlogccdf(d0, logaddexp(d.loguccdf, logq + d.logtp))
    else
        _invlogcdf(d0, logaddexp(d.loglcdf, logp + d.logtp))
    end
    return _clamp_to_support(d, x)
end

# the probabilities are promoted with `logtp` first, so that e.g. a `Float32` probability does
# not limit the precision of a `Float64` distribution's quantile
function quantile(d::Truncated, p::Real)
    p, _ = promote(p, d.logtp)
    return _quantile(d, p, 1 - p)
end
function cquantile(d::Truncated, q::Real)
    q, _ = promote(q, d.logtp)
    return _quantile(d, 1 - q, q)
end
function invlogcdf(d::Truncated, lp::Real)
    lp, _ = promote(lp, d.logtp)
    return _quantile_log(d, lp, log1mexp(lp))
end
function invlogccdf(d::Truncated, lq::Real)
    lq, _ = promote(lq, d.logtp)
    return _quantile_log(d, log1mexp(lq), lq)
end

function logpdf(d::Truncated, x::Real)
    result = logpdf(d.untruncated, x) - d.logtp
    return _in_closed_interval(x, d.lower, d.upper) ? result : oftype(result, -Inf)
end

# whether P(lower ≤ X ≤ upper) is so small that probabilities of subsets can underflow, and the
# computations have to be performed with log probabilities
_tp_underflows(d::Truncated) = d.tp < sqrt(floatmin(typeof(d.tp)))

function cdf(d::Truncated, x::Real)
    _tp_underflows(d) && return exp(logcdf(d, x))
    d0 = d.untruncated
    result = if _lower_above_median(d)
        # P(lower ≤ X ≤ x) = P(X ≥ lower) - P(X > x)
        (exp(d.loglccdf) - ccdf(d0, x)) / d.tp
    else
        # P(lower ≤ X ≤ x) = P(X ≤ x) - P(X < lower)
        (cdf(d0, x) - d.lcdf) / d.tp
    end
    result = clamp(result, 0, 1)
    # Special cases for values outside of the support to avoid e.g. NaN issues with `Binomial`
    return if d.lower !== nothing && x < d.lower
        zero(result)
    elseif d.upper !== nothing && x >= d.upper
        one(result)
    else
        result
    end
end

function logcdf(d::Truncated, x::Real)
    result = _logcdf(d, x)
    # next to a bound, rounding can leave the log probability slightly above zero
    result = min(result, zero(result))
    # Special cases for values outside of the support to avoid e.g. NaN issues with `Binomial`
    return if d.lower !== nothing && x < d.lower
        oftype(result, -Inf)
    elseif d.upper !== nothing && x >= d.upper
        zero(result)
    else
        result
    end
end

# `logcdf` without the special cases; the terms of a missing bound are zero and hence omitted
_logcdf(d::RightTruncated, x::Real) = logcdf(d.untruncated, x) - d.logtp
function _logcdf(d::Truncated, x::Real)
    d0 = d.untruncated
    return if _lower_above_median(d)
        # (P(X ≥ lower) - P(X > x)) / (P(X ≥ lower) - P(X > upper))
        result = _log1mexp_ratio(logccdf(d0, x), d.loglccdf)
        d.upper === nothing ? result : result - _log1mexp_ratio(d.loguccdf, d.loglccdf)
    else
        # (P(X ≤ x) - P(X < lower)) / P(lower ≤ X ≤ upper)
        logcdf_x = logcdf(d0, x)
        (logcdf_x - d.logtp) + _log1mexp_ratio(d.loglcdf, logcdf_x)
    end
end

# Whether P(X > x | lower ≤ X ≤ upper) is exactly one. At the lower bound, this holds only if the
# distribution has no mass there. As in `_logcdf_noninclusive`, only discrete distributions are
# assumed to have mass at single points.
_ccdf_is_one(d::Truncated, x::Real) = x <= d.lower
function _ccdf_is_one(d::Truncated{<:DiscreteUnivariateDistribution}, x::Real)
    return x < d.lower || (x == d.lower && !insupport(d.untruncated, x))
end

function ccdf(d::Truncated, x::Real)
    _tp_underflows(d) && return exp(logccdf(d, x))
    d0 = d.untruncated
    result = if _upper_below_median(d)
        # P(x < X ≤ upper) = P(X ≤ upper) - P(X ≤ x)
        (d.ucdf - cdf(d0, x)) / d.tp
    else
        # P(x < X ≤ upper) = P(X > x) - P(X > upper)
        (ccdf(d0, x) - exp(d.loguccdf)) / d.tp
    end
    result = clamp(result, 0, 1)
    # Special cases for values outside of the support to avoid e.g. NaN issues with `Binomial`
    return if d.lower !== nothing && _ccdf_is_one(d, x)
        one(result)
    elseif d.upper !== nothing && x >= d.upper
        zero(result)
    else
        result
    end
end

function logccdf(d::Truncated, x::Real)
    result = _logccdf(d, x)
    # next to a bound, rounding can leave the log probability slightly above zero
    result = min(result, zero(result))
    # Special cases for values outside of the support to avoid e.g. NaN issues with `Binomial`
    return if d.lower !== nothing && _ccdf_is_one(d, x)
        zero(result)
    elseif d.upper !== nothing && x >= d.upper
        oftype(result, -Inf)
    else
        result
    end
end

# `logccdf` without the special cases; the terms of a missing bound are zero and hence omitted
_logccdf(d::LeftTruncated, x::Real) = logccdf(d.untruncated, x) - d.logtp
function _logccdf(d::Truncated, x::Real)
    d0 = d.untruncated
    return if _upper_below_median(d)
        # (P(X ≤ upper) - P(X ≤ x)) / (P(X ≤ upper) - P(X < lower))
        result = _log1mexp_ratio(logcdf(d0, x), d.logucdf)
        d.lower === nothing ? result : result - _log1mexp_ratio(d.loglcdf, d.logucdf)
    else
        # (P(X > x) - P(X > upper)) / P(lower ≤ X ≤ upper)
        logccdf_x = logccdf(d0, x)
        (logccdf_x - d.logtp) + _log1mexp_ratio(d.loguccdf, logccdf_x)
    end
end

## random number generation

function rand(rng::AbstractRNG, d::Truncated)
    if d.tp > 0.25
        while true
            r = rand(rng, d.untruncated)
            if _in_closed_interval(r, d.lower, d.upper)
                return r
            end
        end
    else
        return quantile(d, rand(rng))
    end
end

## show

show(io::IO, d::Truncated) = _showcall(io, "truncated", d.untruncated, d.lower, d.upper)

function _showname(io::IO, d::Truncated)
    print(io, "Truncated ")
    _showname(io, d.untruncated)
end

function _showparams(io::IO, d::Truncated)
    _showparams(io, d.untruncated)
    _showsection(io, "Truncation", _bounds(d.lower, d.upper))
end


### specialized truncated distributions

include(joinpath("truncated", "normal.jl"))
include(joinpath("truncated", "exponential.jl"))
include(joinpath("truncated", "uniform.jl"))
include(joinpath("truncated", "loguniform.jl"))
include(joinpath("truncated", "discrete_uniform.jl"))

#### Utilities

# utilities to handle closed intervals represented with possibly `nothing` bounds
_in_closed_interval(x::Real, l::Real, u::Real) = l ≤ x ≤ u
_in_closed_interval(x::Real, ::Nothing, u::Real) = x ≤ u
_in_closed_interval(x::Real, l::Real, ::Nothing) = x ≥ l
