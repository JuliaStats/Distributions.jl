"""
    ContinuousBernoulli(λ)

The *continuous Bernoulli distribution* with parameter `λ ∈ (0, 1)` extends the
Bernoulli distribution to observations in the unit interval. Its probability
density function is

```math
f(x; \\lambda) = C(\\lambda) \\, \\lambda^x (1 - \\lambda)^{1 - x}, \\quad x \\in [0, 1],
```

where the normalization constant is

```math
C(\\lambda) = \\begin{cases}
    \\frac{2 \\operatorname{atanh}(1 - 2\\lambda)}{1 - 2\\lambda} & \\lambda \\neq \\tfrac{1}{2}, \\\\
    2 & \\lambda = \\tfrac{1}{2}.
\\end{cases}
```

With the natural parameter ``\\theta = \\operatorname{logit}(\\lambda)``, the density can
be written as

```math
f(x; \\theta) = \\frac{\\theta/2}{\\sinh(\\theta/2)} e^{\\theta (x - 1/2)}, \\quad x \\in [0, 1].
```

For ``\\lambda = \\tfrac{1}{2}`` the distribution is `Uniform(0, 1)`.

The cumulative distribution function is

```math
F(x; \\theta) = \\frac{e^{\\theta x} - 1}{e^{\\theta} - 1}, \\quad x \\in [0, 1],
```

with inverse

```math
F^{-1}(p; \\theta) = \\frac{\\log(1 + p (e^{\\theta} - 1))}{\\theta}.
```

The mean, variance and entropy are (with ``\\operatorname{logit}(\\lambda) = \\theta``)

```math
\\mathbb{E}[X] = \\frac{1}{2} + \\frac{1}{2 \\tanh(\\theta/2)} - \\frac{1}{\\theta}, \\qquad
\\operatorname{Var}(X) = \\frac{1}{\\theta^2} - \\frac{1}{4 \\sinh^2(\\theta/2)},
```

```math
H(X) = 1 + \\log\\!\\left(\\frac{\\sinh(\\theta / 2)}{\\theta / 2}\\right)
       - \\frac{\\theta}{2 \\tanh(\\theta / 2)}.
```

where the continuous limits ``\\mathbb{E}[X] = \\tfrac{1}{2}``,
``\\operatorname{Var}(X) = \\tfrac{1}{12}`` and ``H(X) = 0`` are taken as
``\\theta \\to 0`` (``\\lambda \\to \\tfrac{1}{2}``). All of these expressions are
evaluated through Taylor series near ``\\theta = 0`` to avoid catastrophic
cancellation. The support is ``[0, 1]`` and the mode is ``0`` for
``\\lambda < \\tfrac{1}{2}``, ``1`` for ``\\lambda > \\tfrac{1}{2}``, and every point
of ``[0, 1]`` for ``\\lambda = \\tfrac{1}{2}``.

```julia
ContinuousBernoulli()        # ContinuousBernoulli(0.5), i.e. Uniform(0, 1)
ContinuousBernoulli(0.3)     # continuous Bernoulli distribution with parameter 0.3

params(d)                    # Get the parameter, i.e. (λ,)
```

External links

- [Continuous Bernoulli distribution on Wikipedia](https://en.wikipedia.org/wiki/Continuous_Bernoulli_distribution)

References

- Loaiza-Ganem, G., & Cunningham, J. P. (2019). The Continuous Bernoulli: Fixing
  a Pervasive Error in Variational Autoencoders. Advances in Neural Information
  Processing Systems 32. [arXiv:1907.06845](https://arxiv.org/abs/1907.06845)
"""
struct ContinuousBernoulli{T<:Real} <: ContinuousUnivariateDistribution
    λ::T

    ContinuousBernoulli{T}(λ::Real) where {T<:Real} = new{T}(λ)
end

function ContinuousBernoulli(λ::Real; check_args::Bool=true)
    @check_args ContinuousBernoulli (λ, zero(λ) < λ < one(λ))
    return ContinuousBernoulli{typeof(λ)}(λ)
end

ContinuousBernoulli(λ::Integer; check_args::Bool=true) =
    ContinuousBernoulli(float(λ); check_args=check_args)
ContinuousBernoulli() = ContinuousBernoulli{Float64}(0.5)

@distr_support ContinuousBernoulli 0.0 1.0

#### Conversions

convert(::Type{ContinuousBernoulli{T}}, λ::Real) where {T<:Real} =
    ContinuousBernoulli(T(λ))
Base.convert(::Type{ContinuousBernoulli{T}}, d::ContinuousBernoulli) where {T<:Real} =
    ContinuousBernoulli{T}(T(d.λ))
Base.convert(::Type{ContinuousBernoulli{T}}, d::ContinuousBernoulli{T}) where {T<:Real} = d

#### Parameters

namedparams(d::ContinuousBernoulli) = (; d.λ)
partype(::ContinuousBernoulli{T}) where {T<:Real} = T

# Natural parameter θ = logit(λ). The `asinh` form stays accurate near λ = 1/2
# (where it is smooth and vanishes) and for λ close to 0 or 1.
function _cb_natural(λ::Real)
    λf = float(λ)
    half = one(λf) / 2
    return 2 * asinh((λf - half) / sqrt(λf * (one(λf) - λf)))
end

# For z = θ/2 and |z| ≤ 1/4:
#   sinh(z)/z = 1 + z² R(z),   R(z) = Σ_{n≥1} z^(2n-2) / (2n+1)!
#   cosh(z) - sinh(z)/z = z² D(z),   D(z) = Σ_{n≥1} 2n z^(2n-2) / (2n+1)!
# A fixed number of terms is used so that the loop is safe for dual numbers.
function _cb_series(z::T) where {T}
    z² = z * z
    q = one(z) / 6
    R = q
    D = 2 * q
    nmax = cld(precision(one(z)), 3) + 4
    for n in 2:nmax
        q = q * z² / ((2n) * (2n + 1))
        R += q
        D += (2n) * q
    end
    return R, D
end

# S(u) = (exp(u) - 1) / u
function _cb_S(u::T) where {T}
    if abs(u) < one(u) / 2
        t = u / 2
        s = one(u) + t
        nmax = cld(precision(one(u)), 2) + 4
        for n in 2:nmax
            t = t * u / (n + 1)
            s += t
        end
        return s
    else
        return expm1(u) / u
    end
end

# log((exp(u) - 1) / u)
function _cb_logS(u::T) where {T}
    if abs(u) < one(u) / 2
        t = u / 2
        s = t
        nmax = cld(precision(one(u)), 2) + 4
        for n in 2:nmax
            t = t * u / (n + 1)
            s += t
        end
        return log1p(s)
    elseif u > zero(u)
        return u + log1p(-exp(-u)) - log(u)
    else
        return log(expm1(u) / u)
    end
end

# log A(θ), where A(θ) = (θ/2)/sinh(θ/2) is the normalizing factor in natural form.
function _cb_logA(θ::T) where {T}
    a = abs(θ)
    if a < one(a) / 2
        z = a / 2
        R, _ = _cb_series(z)
        return -log1p(z * z * R)
    else
        return log(a) - a / 2 - log(-expm1(-a))
    end
end

### Statistics

function mean(d::ContinuousBernoulli)
    θ = _cb_natural(d.λ)
    a = abs(θ)
    if a < one(a) / 2
        z = θ / 2
        R, D = _cb_series(z)
        z² = z * z
        return one(z) / 2 + z * D / (2 * (1 + z² * R))
    elseif θ > zero(θ)
        return 1 + inv(expm1(θ)) - inv(θ)
    else
        return inv(a) - inv(expm1(a))
    end
end

function var(d::ContinuousBernoulli)
    θ = _cb_natural(d.λ)
    a = abs(θ)
    if a < one(a) / 2
        z = θ / 2
        R, _ = _cb_series(z)
        z² = z * z
        return (2 * R + z² * R * R) / (4 * (1 + z² * R)^2)
    else
        return -expm1(2 * _cb_logA(θ)) / (θ * θ)
    end
end

function entropy(d::ContinuousBernoulli)
    θ = _cb_natural(d.λ)
    a = abs(θ)
    if a < one(a) / 2
        z = a / 2
        R, D = _cb_series(z)
        z² = z * z
        return log1p(z² * R) - z² * D / (1 + z² * R)
    else
        return 1 - log(a) + log(-expm1(-a)) + a * exp(-a) / expm1(-a)
    end
end

function mode(d::ContinuousBernoulli)
    λ = d.λ
    half = one(λ) / 2
    if λ < half
        return zero(λ)
    elseif λ > half
        return one(λ)
    else
        return half
    end
end

function modes(d::ContinuousBernoulli)
    λ = d.λ
    half = one(λ) / 2
    if λ == half
        return typeof(λ)[]
    else
        return [mode(d)]
    end
end

### Evaluation

function logpdf(d::ContinuousBernoulli, x::Real)
    T = float(promote_type(partype(d), typeof(x)))
    if isnan(x)
        return T(NaN)
    elseif x < 0 || x > 1
        return T(-Inf)
    end
    xf = convert(T, x)
    θ = convert(T, _cb_natural(d.λ))
    return θ * (xf - one(T) / 2) + _cb_logA(θ)
end

# `pdf`: Uses fallback `exp(logpdf(_))` method

function cdf(d::ContinuousBernoulli, x::Real)
    T = float(promote_type(partype(d), typeof(x)))
    if isnan(x)
        return T(NaN)
    elseif x <= 0
        return zero(T)
    elseif x >= 1
        return one(T)
    end
    xf = convert(T, x)
    θ = convert(T, _cb_natural(d.λ))
    a = abs(θ)
    if a < one(a) / 2
        return xf * _cb_S(θ * xf) / _cb_S(θ)
    end
    z = a * xf
    w = a * (one(T) - xf)
    p0 = -expm1(-z)
    den = -expm1(-a)
    if θ > zero(T)
        return exp(-w) * p0 / den
    else
        return p0 / den
    end
end

function ccdf(d::ContinuousBernoulli, x::Real)
    T = float(promote_type(partype(d), typeof(x)))
    if isnan(x)
        return T(NaN)
    elseif x <= 0
        return one(T)
    elseif x >= 1
        return zero(T)
    end
    xf = convert(T, x)
    θ = convert(T, _cb_natural(d.λ))
    a = abs(θ)
    if a < one(a) / 2
        return (one(T) - xf) * exp(θ * xf) * _cb_S(θ * (one(T) - xf)) / _cb_S(θ)
    end
    z = a * xf
    w = a * (one(T) - xf)
    q0 = -expm1(-w)
    den = -expm1(-a)
    if θ > zero(T)
        return q0 / den
    else
        return exp(-z) * q0 / den
    end
end

function logcdf(d::ContinuousBernoulli, x::Real)
    T = float(promote_type(partype(d), typeof(x)))
    if isnan(x)
        return T(NaN)
    elseif x <= 0
        return T(-Inf)
    elseif x >= 1
        return zero(T)
    end
    xf = convert(T, x)
    θ = convert(T, _cb_natural(d.λ))
    a = abs(θ)
    if a < one(a) / 2
        return log(xf) + _cb_logS(θ * xf) - _cb_logS(θ)
    end
    z = a * xf
    w = a * (one(T) - xf)
    logden = log(-expm1(-a))
    if θ > zero(T)
        return -w + log1mexp(-z) - logden
    else
        return log1mexp(-z) - logden
    end
end

function logccdf(d::ContinuousBernoulli, x::Real)
    T = float(promote_type(partype(d), typeof(x)))
    if isnan(x)
        return T(NaN)
    elseif x <= 0
        return zero(T)
    elseif x >= 1
        return T(-Inf)
    end
    xf = convert(T, x)
    θ = convert(T, _cb_natural(d.λ))
    a = abs(θ)
    if a < one(a) / 2
        return log1p(-xf) + θ * xf + _cb_logS(θ * (one(T) - xf)) - _cb_logS(θ)
    end
    z = a * xf
    w = a * (one(T) - xf)
    logden = log(-expm1(-a))
    if θ > zero(T)
        return log1mexp(-w) - logden
    else
        return -z + log1mexp(-w) - logden
    end
end

# Lower-tail quantile for θ near zero, using
#   x = log1p(θ v)/θ = Σ_{n≥1} (-1)^{n+1} θ^{n-1} v^n / n,  v = p S(θ).
function _cb_quantile_lower_small(θ::T, p::T) where {T}
    v = p * _cb_S(θ)
    t = v
    s = t
    θv = θ * v
    nmax = cld(precision(one(v)), 4) + 8
    for n in 1:(nmax - 1)
        t = -t * θv * n / (n + 1)
        s += t
    end
    return s
end

function _cb_quantile_lower(θ::T, p::T) where {T}
    a = abs(θ)
    if a < one(a) / 2
        return _cb_quantile_lower_small(θ, p)
    elseif θ > zero(T)
        return logaddexp(zero(T), log(p) + logexpm1(θ)) / θ
    else
        return -log1p(p * expm1(-a)) / a
    end
end

function _cb_invlogcdf_lower(θ::T, lp::T) where {T}
    a = abs(θ)
    if a < one(a) / 2
        return _cb_quantile_lower_small(θ, exp(lp))
    elseif θ > zero(T)
        return logaddexp(zero(T), lp + logexpm1(θ)) / θ
    else
        return -log1mexp(lp + log1mexp(-a)) / a
    end
end

function quantile(d::ContinuousBernoulli, p::Real)
    T = float(promote_type(partype(d), typeof(p)))
    if isnan(p) || p < 0 || p > 1
        return T(NaN)
    elseif p <= 0
        return zero(T)
    elseif p >= 1
        return one(T)
    end
    pT = convert(T, p)
    θ = convert(T, _cb_natural(d.λ))
    if pT <= one(T) / 2
        return _cb_quantile_lower(θ, pT)
    else
        return one(T) - _cb_quantile_lower(-θ, one(T) - pT)
    end
end

function cquantile(d::ContinuousBernoulli, p::Real)
    T = float(promote_type(partype(d), typeof(p)))
    if isnan(p) || p < 0 || p > 1
        return T(NaN)
    elseif p <= 0
        return one(T)
    elseif p >= 1
        return zero(T)
    end
    pT = convert(T, p)
    θ = convert(T, _cb_natural(d.λ))
    if pT <= one(T) / 2
        return one(T) - _cb_quantile_lower(-θ, pT)
    else
        return _cb_quantile_lower(θ, one(T) - pT)
    end
end

function invlogcdf(d::ContinuousBernoulli, lp::Real)
    T = float(promote_type(partype(d), typeof(lp)))
    if isnan(lp) || lp > 0
        return T(NaN)
    elseif lp == 0
        return one(T)
    elseif lp == -Inf
        return zero(T)
    end
    lpT = convert(T, lp)
    θ = convert(T, _cb_natural(d.λ))
    if lpT > -log(one(T) * 2)
        return one(T) - _cb_invlogcdf_lower(-θ, log1mexp(lpT))
    else
        return _cb_invlogcdf_lower(θ, lpT)
    end
end

function invlogccdf(d::ContinuousBernoulli, lq::Real)
    T = float(promote_type(partype(d), typeof(lq)))
    if isnan(lq) || lq > 0
        return T(NaN)
    elseif lq == 0
        return zero(T)
    elseif lq == -Inf
        return one(T)
    end
    lqT = convert(T, lq)
    θ = convert(T, _cb_natural(d.λ))
    if lqT > -log(one(T) * 2)
        return _cb_invlogcdf_lower(θ, log1mexp(lqT))
    elseif abs(θ) < one(abs(θ)) / 2
        return one(T) - _cb_quantile_lower_small(-θ, exp(lqT))
    else
        return logaddexp(θ + log1mexp(lqT), lqT) / θ
    end
end

### Gradients

function gradlogpdf(d::ContinuousBernoulli, x::Real)
    T = float(promote_type(partype(d), typeof(x)))
    if isnan(x)
        return T(NaN)
    elseif x < 0 || x > 1
        return zero(T)
    else
        return convert(T, _cb_natural(d.λ))
    end
end

### Sampling

# `rand`: Uses fallback inversion sampling method
