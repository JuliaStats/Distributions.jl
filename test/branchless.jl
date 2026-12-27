using Distributions
using Distributions.SpecialFunctions: SpecialFunctions
using Distributions.StatsFuns: StatsFuns
using Random
using Test

module _BranchlessTest
    using Distributions
    using Distributions.SpecialFunctions: SpecialFunctions
    using Distributions.StatsFuns: StatsFuns
    using Random

    # Mirrors Reactant.TracedRNumber{Bool}: cannot be used in `if`, `? :`, `&&`, or `||`.
    struct NonBool
        val::Bool
    end

    Base.:&(a::NonBool, b::NonBool) = NonBool(a.val & b.val)
    Base.:&(a::NonBool, b::Bool) = NonBool(a.val & b)
    Base.:&(a::Bool, b::NonBool) = NonBool(a & b.val)
    Base.:|(a::NonBool, b::NonBool) = NonBool(a.val | b.val)
    Base.:|(a::NonBool, b::Bool) = NonBool(a.val | b)
    Base.:|(a::Bool, b::NonBool) = NonBool(a | b.val)
    Base.:!(a::NonBool) = NonBool(!a.val)
    Base.ifelse(c::NonBool, a, b) = c.val ? a : b
    Base.ifelse(c::NonBool, a::Real, b::Real) = TracedReal(c.val ? a : b)
    Base.ifelse(c::NonBool, a::Bool, b::Bool) = NonBool(c.val ? a : b)
    Base.ifelse(c::NonBool, a::NonBool, b::Bool) = NonBool(c.val ? a.val : b)
    Base.ifelse(c::NonBool, a::Bool, b::NonBool) = NonBool(c.val ? a : b.val)
    Base.ifelse(c::NonBool, a::NonBool, b::NonBool) = NonBool(c.val ? a.val : b.val)

    struct TracedReal <: Real
        val::Float64
    end

    TracedReal(x::Real) = TracedReal(Float64(x))
    TracedReal(x::TracedReal) = x
    Base.promote_rule(::Type{TracedReal}, ::Type{<:Real}) = TracedReal
    Base.float(::Type{TracedReal}) = TracedReal
    Base.float(x::TracedReal) = x
    Base.zero(::Type{TracedReal}) = TracedReal(0.0)
    Base.one(::Type{TracedReal}) = TracedReal(1.0)
    Base.oneunit(::Type{TracedReal}) = TracedReal(1.0)
    Base.oftype(::TracedReal, x::Real) = TracedReal(Float64(x))
    Base.oftype(::TracedReal, x::TracedReal) = x
    Base.convert(::Type{TracedReal}, x::Real) = TracedReal(Float64(x))
    Base.convert(::Type{TracedReal}, x::TracedReal) = x
    Base.AbstractFloat(x::TracedReal) = x.val

    Base.:<(a::TracedReal, b::TracedReal) = NonBool(a.val < b.val)
    Base.:<=(a::TracedReal, b::TracedReal) = NonBool(a.val <= b.val)
    Base.:(==)(a::TracedReal, b::TracedReal) = NonBool(a.val == b.val)
    Base.isinf(a::TracedReal) = NonBool(isinf(a.val))
    Base.isnan(a::TracedReal) = NonBool(isnan(a.val))
    Base.isfinite(a::TracedReal) = NonBool(isfinite(a.val))
    Base.min(a::TracedReal, b::TracedReal) = TracedReal(min(a.val, b.val))
    Base.max(a::TracedReal, b::TracedReal) = TracedReal(max(a.val, b.val))
    Base.clamp(x::TracedReal, lo::Real, hi::Real) = TracedReal(clamp(x.val, Float64(lo), Float64(hi)))
    Base.clamp(x::TracedReal, lo::TracedReal, hi::TracedReal) = TracedReal(clamp(x.val, lo.val, hi.val))

    for op in (:+, :-, :*, :/, :^)
        @eval Base.$op(a::TracedReal, b::TracedReal) = TracedReal($op(a.val, b.val))
    end
    Base.:^(a::TracedReal, b::Integer) = TracedReal(a.val^b)
    Base.:^(a::TracedReal, b::Rational) = TracedReal(a.val^b)
    Base.muladd(a::TracedReal, b::TracedReal, c::TracedReal) = TracedReal(muladd(a.val, b.val, c.val))

    for op in (:-, :abs, :abs2, :inv, :sqrt, :exp, :expm1, :log, :log1p, :sin, :asin, :cos, :tan)
        @eval Base.$op(a::TracedReal) = TracedReal($op(a.val))
    end

    StatsFuns.logit(x::TracedReal) = TracedReal(StatsFuns.logit(x.val))
    StatsFuns.log1pexp(x::TracedReal) = TracedReal(StatsFuns.log1pexp(x.val))
    StatsFuns.log1mexp(x::TracedReal) = TracedReal(StatsFuns.log1mexp(x.val))
    StatsFuns.logsubexp(x::TracedReal, y::TracedReal) = TracedReal(StatsFuns.logsubexp(x.val, y.val))
    StatsFuns.logsubexp(x::TracedReal, y::Real) = TracedReal(StatsFuns.logsubexp(x.val, Float64(y)))
    StatsFuns.logsubexp(x::Real, y::TracedReal) = TracedReal(StatsFuns.logsubexp(Float64(x), y.val))
    StatsFuns.xlogy(x::TracedReal, y::TracedReal) = TracedReal(StatsFuns.xlogy(x.val, y.val))
    StatsFuns.xlog1py(x::TracedReal, y::TracedReal) = TracedReal(StatsFuns.xlog1py(x.val, y.val))
    SpecialFunctions.erf(x::TracedReal) = TracedReal(SpecialFunctions.erf(x.val))
    SpecialFunctions.erfc(x::TracedReal) = TracedReal(SpecialFunctions.erfc(x.val))
    for fn in (:normpdf, :normlogpdf, :normcdf, :normccdf, :normlogcdf, :normlogccdf)
        @eval StatsFuns.$fn(z::TracedReal) = TracedReal(StatsFuns.$fn(z.val))
        @eval StatsFuns.$fn(μ::Real, σ::Real, x::TracedReal) = TracedReal(StatsFuns.$fn(Float64(μ), Float64(σ), x.val))
        @eval StatsFuns.$fn(μ::TracedReal, σ::TracedReal, x::TracedReal) = TracedReal(StatsFuns.$fn(μ.val, σ.val, x.val))
    end

    Distributions._arg_checkable(::TracedReal) = false

    struct TracedRNG <: AbstractRNG
        u::Float64
    end
    Random.rand(rng::TracedRNG) = TracedReal(rng.u)
end

@testset "Branchless scalar evaluations and _arg_checkable" begin
    TracedReal = _BranchlessTest.TracedReal
    NonBool = _BranchlessTest.NonBool
    TracedRNG = _BranchlessTest.TracedRNG

    # Sanity check: NonBool truly forbids control-flow branching
    @test_throws TypeError (TracedReal(1.0) < TracedReal(2.0) ? 1 : 0)

    function check_branchless(f, d, xs)
        for x in xs
            ref = f(d, x)
            got = f(d, TracedReal(x))
            if ref isa Bool
                @test got isa NonBool
                @test got.val === ref
            else
                @test got isa TracedReal
                if isnan(ref)
                    @test isnan(got.val)
                else
                    @test got.val ≈ ref atol=1e-12 rtol=1e-12
                end
            end
        end
    end

    # Continuous univariate distributions converted to branchless ifelse
    cases = [
        (Uniform(1.0, 3.0), (insupport, pdf, logpdf), [-1.0, 1.0, 2.0, 3.0, 5.0]),
        (Exponential(2.0), (insupport, pdf, logpdf, gradlogpdf), [-1.0, 0.0, 1.5, Inf]),
        (LogNormal(0.5, 1.2), (insupport, pdf, logpdf, gradlogpdf), [-1.0, 0.0, 0.5, 2.0]),
        (LogitNormal(0.2, 0.8), (insupport, pdf, logpdf, gradlogpdf), [-0.5, 0.0, 0.3, 1.0, 1.5]),
        (LogLogistic(1.5, 2.0), (insupport, pdf, logpdf), [-1.0, 0.0, 1.0, 3.0]),
        (LogUniform(1.0, 4.0), (insupport, pdf), [0.5, 1.0, 2.0, 4.0, 5.0]),
        (Pareto(2.0, 1.5), (insupport, pdf, logpdf), [0.5, 1.5, 2.5]),
        (Weibull(2.0, 1.5), (insupport, pdf, logpdf, gradlogpdf), [-1.0, 0.0, 1.0, Inf, NaN]),
        (Rayleigh(2.0), (insupport, pdf, logpdf, logccdf, ccdf), [-1.0, 0.0, 1.5, NaN]),
        (Frechet(2.0, 1.5), (insupport, logpdf, gradlogpdf), [-1.0, 0.0, 1.5]),
        (Levy(1.0, 2.0), (insupport, pdf, logpdf, cdf, ccdf), [0.5, 1.0, 2.5]),
        (Arcsine(1.0, 3.0), (insupport, pdf, logpdf, cdf, gradlogpdf), [0.5, 1.0, 2.0, 3.0, 3.5]),
        (Kumaraswamy(2.0, 3.0), (insupport, logpdf, ccdf, logccdf, gradlogpdf), [-0.2, 0.0, 0.4, 1.0, 1.2]),
        (SymTriangularDist(1.0, 2.0), (insupport, cdf, ccdf, logcdf, logccdf), [-1.5, 0.5, 1.0, 1.5, 3.5]),
        (SymTriangularDist(1.0, 2.0), (quantile, cquantile), [0.1, 0.5, 0.9]),
        (SymTriangularDist(1.0, 2.0), (invlogcdf, invlogccdf), [-2.0, -0.7, -0.2]),
        (TriangularDist(0.0, 3.0, 1.0), (insupport, pdf, logpdf, cdf), [-0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 3.5]),
        (TriangularDist(0.0, 3.0, 1.0), (quantile,), [0.1, 0.33, 0.7, 0.9]),
    ]

    for (d, fns, xs) in cases
        for f in fns
            check_branchless(f, d, xs)
        end
    end

    # Truncated distributions (two-sided, lower-only, upper-only)
    for td in (
        truncated(Normal(0.0, 1.0), -1.0, 1.0),
        truncated(Normal(0.0, 1.0); lower=-1.0),
        truncated(Normal(0.0, 1.0); upper=1.0),
    )
        for f in (insupport, pdf, logpdf, cdf, logcdf, ccdf, logccdf)
            check_branchless(f, td, [-2.0, -1.0, 0.0, 1.0, 2.0])
        end
    end

    # truncated(d, l, u) respects _arg_checkable on non-checkable bounds
    td_traced = truncated(Normal(0.0, 1.0), TracedReal(-1.0), TracedReal(1.0))
    @test td_traced isa Truncated
    @test td_traced.lower === TracedReal(-1.0)
    @test td_traced.upper === TracedReal(1.0)

    # Branchless TriangularDist sampling
    d_tri = TriangularDist(0.0, 3.0, 1.0)
    for u in (0.1, 0.33, 0.7)
        got = rand(TracedRNG(u), d_tri)
        @test got isa TracedReal
        @test got.val ≈ quantile(d_tri, u) atol=1e-12
    end
end
