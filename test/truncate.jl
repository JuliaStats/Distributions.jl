# Testing discrete univariate distributions

module TestTruncate

using Distributions
using ForwardDiff: Dual, ForwardDiff
using StatsFuns
import JSON
using Test
using ..Main: fdm

function verify_and_test_drive(jsonfile, selected, n_tsamples::Int,lower::Int,upper::Int)
    R = JSON.parsefile(jsonfile)
    for dct in R
        ex = dct["expr"]
        dsym = Symbol(dct["dtype"])
        if dsym in [:Skellam, :NormalInverseGaussian]
            continue
        end

        dname = string(dsym)

        dsymt = Symbol("truncated($(dct["dtype"]),$lower,$upper")
        dnamet = string(dsym)

        # test whether it is included in the selected list
        # or all are selected (when selected is empty)
        if !isempty(selected) && !(dname in selected)
            continue
        end

        # perform testing
        d0 = eval(Meta.parse(ex))
        if minimum(d0) > lower || maximum(d0) < upper
            continue
        end

        println("    testing truncated(", ex, ", ", lower, ", ", upper, ")")
        d = truncated(d0,lower,upper)
        if d0 isa Uniform
            @test d isa Uniform
            @test minimum(d) == lower
            @test maximum(d) == upper
        elseif d0 isa DiscreteUniform
            @test d isa DiscreteUniform
            @test minimum(d) == lower
            @test maximum(d) == upper
        else
            @test d isa Truncated
            verify_and_test(d, dct, n_tsamples)
        end
    end
end


_parse_x(d::DiscreteUnivariateDistribution, x) = round(Int, x)
_parse_x(d::ContinuousUnivariateDistribution, x) = Float64(x)

_json_value(x::Number) = x

_json_value(x::AbstractString) =
    x == "inf" ? Inf :
    x == "-inf" ? -Inf :
    x == "nan" ? NaN :
    error("Invalid numerical value: $x")

function verify_and_test(d::UnivariateDistribution, dct::AbstractDict, n_tsamples::Int)
    # verify stats
    @test minimum(d) ≈ max(_json_value(dct["minimum"]),d.lower)
    @test maximum(d) ≈ min(_json_value(dct["maximum"]),d.upper)
    @test extrema(d) == (minimum(d), maximum(d))
    @test d == deepcopy(d)

    # verify logpdf and cdf at certain points
    pts = dct["points"]
    for pt in pts
        x = _parse_x(d, pt["x"])
        lp = d.lower <= x <= d.upper ? Float64(pt["logpdf"]) - d.logtp : -Inf
        cf = x < d.lower ? 0.0 : x >= d.upper ? 1.0 : (Float64(pt["cdf"]) - d.lcdf)/d.tp
        if !isa(d, Distributions.Truncated{Distributions.StudentizedRange{Float64},Distributions.Continuous})
            @test logpdf(d, x) ≈ lp atol=sqrt(eps())
        end
        @test cdf(d, x) ≈ cf atol=sqrt(eps())
        # NOTE: some distributions use pdf() in StatsFuns.jl which have no generic support yet
        if !any(T -> d isa T, [Distributions.Truncated{Distributions.NoncentralChisq{Float64},Distributions.Continuous, Float64},
                           Distributions.Truncated{Distributions.NoncentralF{Float64},Distributions.Continuous, Float64},
                           Distributions.Truncated{Distributions.NoncentralT{Float64},Distributions.Continuous, Float64},
                           Distributions.Truncated{Distributions.StudentizedRange{Float64},Distributions.Continuous, Float64},
                           Distributions.Truncated{Distributions.Rician{Float64},Distributions.Continuous, Float64},
                           Distributions.Truncated{Distributions.Hypergeometric,Distributions.Discrete, Float64}])
            @test isapprox(logpdf(d, Dual(float(x))), lp, atol=sqrt(eps()))
        end
        # NOTE: this test is disabled as StatsFuns.jl doesn't have generic support for cdf()
        # @test isapprox(cdf(d, Dual(x))   , cf, atol=sqrt(eps()))
    end

    # test if truncated quantile function can be evaluated consistently for different types at certain points
    @test isapprox(quantile(d, 0), quantile(d, Float32(0)))
    @test isapprox(quantile(d, 1), quantile(d, Float32(1.0)))
    @test isapprox(quantile(d, Float64(0.3)), quantile(d, Float32(0.3)))
    @test isapprox(quantile(d, Float64(0.7)), quantile(d, Float32(0.7)))

    try
        m = mgf(d,0.0)
        @test m == 1.0
        m = mgf(d,Dual(0.0))
        @test m == 1.0
    catch e
        isa(e, MethodError) || throw(e)
    end
    try
        c = cf(d,0.0)
        @test c == 1.0
        c = cf(d,Dual(0.0))
        @test c == 1.0
        # test some extra values: should all be well-defined
        for t in (0.1,-0.1,1.0,-1.0)
            @test !isnan(cf(d,t))
            @test !isnan(cf(d,Dual(t)))
        end
    catch e
        isa(e, MethodError) || throw(e)
    end

    # generic testing
    if isa(d, Cosine)
        n_tsamples = floor(Int, n_tsamples / 10)
    end
end

# default methods
for (μ, lower, upper) in [(0, -1, 1), (1, 2, 4)]
    d = truncated(Normal(μ, 1), lower, upper)
    @test d.untruncated === Normal(μ, 1)
    @test d.lower == lower
    @test d.upper == upper
    @test truncated(Normal(μ, 1); lower=lower, upper=upper) === d
end
for bound in (-2, 1)
    d = @test_deprecated Distributions.Truncated(Normal(), Float64(bound), Inf)
    @test truncated(Normal(); lower=bound, upper=Inf) == d

    d_nothing = truncated(Normal(); lower=bound)
    @test truncated(Normal(); lower=bound, upper=nothing) == d_nothing
    @test extrema(d_nothing) == promote(bound, Inf)

    d = @test_deprecated Distributions.Truncated(Normal(), -Inf, Float64(bound))
    @test truncated(Normal(); lower=-Inf, upper=bound) == d

    d_nothing = truncated(Normal(); upper=bound)
    @test truncated(Normal(); lower=nothing, upper=bound) == d_nothing
    @test extrema(d_nothing) == promote(-Inf, bound)
end
@test truncated(Normal()) === Normal()

## main

for c in ["discrete",
          "continuous"]

    title = string(uppercase(c[1]), c[2:end])
    println("    [$title]")
    println("    ------------")
    jsonfile = joinpath(@__DIR__, "ref", "$(c)_test.ref.json")
    verify_and_test_drive(jsonfile, ARGS, 10^6,3,5)
    println()
end

## automatic differentiation

f = x -> logpdf(truncated(Normal(x[1], x[2]), x[3], x[4]), mean(x))
at = [0.0, 1.0, 0.0, 1.0]
@test isapprox(ForwardDiff.gradient(f, at), fdm(f, at), atol=1e-6)

    @testset "errors" begin
        @test_throws ErrorException truncated(Normal(), 1, 0)
        @test_throws DomainError truncated(Uniform(), 1, 2)
        @test_throws ErrorException truncated(Exponential(), 3, 1)
    end

    @testset "#1328" begin
        dist = Poisson(2.0)
        dist_zeroinflated = MixtureModel([Dirac(0.0), dist], [0.4, 0.6])
        dist_zerotruncated = truncated(dist; lower=1)
        dist_zeromodified = MixtureModel([Dirac(0.0), dist_zerotruncated], [0.4, 0.6])

        @test logsumexp(logpdf(dist, x) for x in 0:1000) ≈ 0 atol=1e-15
        @test logsumexp(logpdf(dist_zeroinflated, x) for x in 0:1000) ≈ 0 atol=1e-15
        @test logsumexp(logpdf(dist_zerotruncated, x) for x in 0:1000) ≈ 0 atol=1e-15
        @test logsumexp(logpdf(dist_zeromodified, x) for x in 0:1000) ≈ 0 atol=1e-15
    end
end

@testset "show" begin
    # the display is tested in test/show.jl
    @test repr(truncated(Normal(), 2.0, 3.0)) == "truncated(Normal(0.0, 1.0), 2.0, 3.0)"
end

@testset "sampling with small mass (#1548)" begin
    d = truncated(Beta(10, 100); lower=0.5)
    x = rand(d, 10_000)
    @test mean(x) ≈ 0.5 atol=0.05
end

@testset "quantile examples (#1726)" begin
  d_narrow = truncated(Normal(0, 0.01), -1, 1.2)

  # prior to patch #1727 this was offering either ±Inf
  @test quantile(d_narrow, 1) ≤ d_narrow.upper && quantile(d_narrow, 1) ≈ d_narrow.upper
  @test quantile(d_narrow, 0) ≥ d_narrow.lower && quantile(d_narrow, 0) ≈ d_narrow.lower

  @test isa(quantile(d_narrow, ForwardDiff.Dual(0., 0.)), ForwardDiff.Dual)

  d = truncated(Normal(0, 2), 0, 1)

  # prior to patch #1727 this was offering 1.0000000000000002 > 1.
  @test quantile(d, 1) ≤ d.upper && quantile(d, 1) ≈ d.upper

  @test isa(quantile(d, ForwardDiff.Dual(1.,0.)), ForwardDiff.Dual)
end

using Random: MersenneTwister
using SpecialFunctions: erfc
using StatsFuns: normccdf

@testset "cdf outside of [0, 1] (#1854)" begin
    dist = truncated(Normal(2.5, 0.2); lower=0.0)
    @test @inferred(cdf(dist, 3.741058503233821e-17)) === 0.0
    @test @inferred(ccdf(dist, 3.741058503233821e-17)) === 1.0
    @test @inferred(cdf(dist, 1.4354474178676617e-18)) === 0.0
    @test @inferred(ccdf(dist, 1.4354474178676617e-18)) === 1.0
    @test @inferred(cdf(dist, 8.834854780587132e-18)) === 0.0
    @test @inferred(ccdf(dist, 8.834854780587132e-18)) === 1.0

    μ, σ, lower, upper = 2.122039143928797, 0.07327367710864985, 1.9521656132878236, 2.8274429454898398
    dist = truncated(Normal(μ, σ); lower = lower, upper = upper)
    @test @inferred(cdf(dist, 2.82)) === 1.0
    # P(X > 2.82 | lower ≤ X ≤ upper) is about 5.2e-22, not zero: the upper tail is evaluated from
    # P(X > x), which does not round to zero the way 1 - P(X ≤ x) does
    ccdf_ref = setprecision(BigFloat, 256) do
        Q(x) = erfc((big(x) - big(μ)) / (big(σ) * sqrt(big(2)))) / 2
        (Q(2.82) - Q(upper)) / (Q(lower) - Q(upper))
    end
    @test @inferred(ccdf(dist, 2.82)) ≈ Float64(ccdf_ref) rtol=1e-12
end

@testset "ccdf at the lower bound" begin
    # A distribution without mass at the lower bound has P(X > lower | lower ≤ X ≤ upper) = 1.
    # The ratio of the two tail probabilities that gives the values above the bound equals one
    # only up to rounding there: it can fall short of one, and its logarithm can exceed zero.
    # The values at the bound are therefore exact.
    @testset "$d" for d in (
        truncated(Normal(); lower=-30.0), truncated(Normal(); lower=-1.0),
        truncated(Normal(); lower=1.0), truncated(Normal(); lower=3.0),
        truncated(Normal(); lower=10.0), truncated(Normal(); lower=30.0),
        truncated(Normal(), 8.0, 9.0),
        truncated(Normal(), -1.0, 2.0), truncated(Normal(), -0.3, 0.1),
        truncated(Normal(), 20.0, 40.0), truncated(LogNormal(), 5.0, 50.0),
        truncated(Beta(2.0, 5.0), 0.2, 0.7), truncated(TDist(3.0), 4.0, 6.0),
        truncated(Cauchy(); lower=100.0), truncated(Normal(0.0f0, 1.0f0); lower=3.0f0),
        # discrete distributions whose lower bound is not a point of their support
        truncated(Poisson(2.0); lower=1.5), truncated(Binomial(10, 0.3), 2.5, 7.5),
    )
        l = d.lower
        @test @inferred(ccdf(d, l)) == 1
        @test @inferred(logccdf(d, l)) == 0
        @test ccdf(d, prevfloat(l)) == 1
        @test logccdf(d, prevfloat(l)) == 0
        # next to the bounds the values stay probabilities
        xs = if d.untruncated isa DiscreteUnivariateDistribution
            float.(minimum(d):min(maximum(d), minimum(d) + 10))
        else
            ks = (1, 2, 5, 17, 100, 10_000)
            u = d.upper
            vcat([nextfloat(l, k) for k in ks], u === nothing ? typeof(l)[] : [prevfloat(u, k) for k in ks])
        end
        for x in xs
            @test 0 <= ccdf(d, x) <= 1
            @test 0 <= cdf(d, x) <= 1
            @test logccdf(d, x) <= 0
            @test logcdf(d, x) <= 0
        end
    end

    # a discrete distribution keeps its mass at the lower bound out of the strict upper tail
    p = Poisson(2.0)
    d = truncated(p; lower=2)
    ref = ccdf(p, 2) / ccdf(p, 1)
    @test ref < 1
    @test ccdf(d, 2) ≈ ref
    @test logccdf(d, 2) ≈ log(ref)
    @test ccdf(d, 1) === 1.0
    @test logccdf(d, 1) === 0.0
end

@testset "distribution functions, quantiles and samples in deep tails" begin
    # Far in a tail, P(X ≤ bound) rounds to one or underflows, so cdf, ccdf, their logarithms,
    # quantile and rand have to work from log probabilities and, above the median, from the upper
    # tail P(X > x) of the untruncated distribution. The references are the closed forms of the
    # tails in BigFloat.
    setprecision(BigFloat, 2048) do
        Q(z) = erfc(z / sqrt(big(2))) / 2                    # P(Z > z) for a standard normal Z
        # P(X > x) for X ~ d0
        S(d0::Normal, x) = Q((big(x) - big(d0.μ)) / big(d0.σ))
        S(d0::LogNormal, x) = Q((log(big(x)) - big(d0.μ)) / big(d0.σ))
        S(d0::Gamma, x) = (1 + big(x)) * exp(-big(x))        # shape 2, scale 1
        S(d0::Poisson, k) = 1 - exp(-big(d0.λ)) * sum(big(d0.λ)^i / factorial(big(i)) for i in 0:Int(k))
        # P(X ≥ x) for X ~ d0
        Sincl(d0::DiscreteUnivariateDistribution, k) = S(d0, k - 1)
        Sincl(d0, x) = S(d0, x)
        # the mass of the untruncated distribution from `lower` on, and above `upper`
        mass_from(d0, ::Nothing) = big(1)
        mass_from(d0, lower) = Sincl(d0, lower)
        mass_above(d0, ::Nothing) = big(0)
        mass_above(d0, upper) = S(d0, upper)

        rng = MersenneTwister(2024)
        for (d0, lower, upper, xs, rtol) in (
            (Normal(), 8.0, 9.0, (8.1, 8.5, 8.9), 1e-13),                     # issue #2089
            (Normal(), 40.0, nothing, (40.01, 40.1, 40.5), 1e-11),
            (Normal(), 40.0, 41.0, (40.01, 40.5, 40.99), 1e-11),
            (Normal(), nothing, -40.0, (-40.5, -40.1, -40.01), 1e-11),
            (Normal(), -41.0, -40.0, (-40.99, -40.5, -40.01), 1e-11),
            (Normal(), -1.0, 10.0, (0.0, 5.0, 9.0), 1e-12),                   # only the upper bound in a tail
            (LogNormal(-40.0, 1.0), 1.0, nothing, (1.01, 1.1), 1e-11),
            (LogNormal(-3.0, 0.2), 1.0, nothing, (1.01, 1.05), 1e-12),
            (LogNormal(-8.0, 1.0), 1.0, exp(1.0), (1.1, 2.0), 1e-13),
            (Gamma(2.0, 1.0), 200.0, nothing, (200.5, 201.0, 205.0), 1e-11),
            (Poisson(2.0), 100, nothing, (100, 101, 103), 1e-10),
        )
            d = truncated(d0, lower, upper)
            tp = mass_from(d0, lower) - mass_above(d0, upper)
            @test d.logtp ≈ Float64(log(tp)) rtol=rtol
            for x in xs
                cdf_ref = (mass_from(d0, lower) - S(d0, x)) / tp
                ccdf_ref = (S(d0, x) - mass_above(d0, upper)) / tp
                @test cdf(d, x) ≈ Float64(cdf_ref) rtol=rtol
                @test ccdf(d, x) ≈ Float64(ccdf_ref) rtol=rtol
                @test cdf(d, x) + ccdf(d, x) ≈ 1 rtol=rtol
                @test logcdf(d, x) ≈ Float64(log(cdf_ref)) atol=rtol
                @test logccdf(d, x) ≈ Float64(log(ccdf_ref)) atol=rtol
                @test pdf(d, x) > 0
                @test pdf(d, x) ≈ exp(logpdf(d, x)) rtol=1e-14
                # the quantiles invert the distribution functions where the probability is not
                # within rounding of 0 or 1
                p = cdf(d, x)
                if d0 isa ContinuousUnivariateDistribution && 1e-10 < p < 1 - 1e-10
                    @test quantile(d, p) ≈ x rtol=1e-8 atol=1e-8
                    @test cquantile(d, ccdf(d, x)) ≈ x rtol=1e-8 atol=1e-8
                    @test invlogcdf(d, logcdf(d, x)) ≈ x rtol=1e-8 atol=1e-8
                    @test invlogccdf(d, logccdf(d, x)) ≈ x rtol=1e-8 atol=1e-8
                end
            end

            @test minimum(d) <= quantile(d, 0) ≈ minimum(d)
            if d0 isa ContinuousUnivariateDistribution || isfinite(maximum(d))
                # (an integer quantile cannot represent an infinite maximum)
                @test maximum(d) >= quantile(d, 1) ≈ maximum(d)
            end
            m = median(d)
            @test minimum(d) <= m <= maximum(d)
            if d0 isa ContinuousUnivariateDistribution
                @test cdf(d, m) ≈ 0.5 rtol=1e-8
                for p in (0.01, 0.3, 0.9, 0.999)
                    @test cdf(d, quantile(d, p)) ≈ p rtol=1e-8
                end
            else
                @test cdf(d, m) >= 0.5 && cdf(d, m - 1) < 0.5
            end

            x = rand(rng, d, 10_000)
            @test all(isfinite, x)
            @test all(xi -> insupport(d, xi), x)
            if d0 isa ContinuousUnivariateDistribution
                for p in (0.1, 0.5, 0.9)
                    @test mean(x .<= quantile(d, p)) ≈ p atol=0.03
                end
            else
                @test mean(x .== minimum(d)) ≈ pdf(d, minimum(d)) atol=0.03
            end
        end
    end
end

@testset "mass of a truncation in the upper tail" begin
    # above the median, 1 - P(X < lower) rounds to zero in the tail, so P(X ≥ lower) must be
    # computed directly
    setprecision(BigFloat, 256) do
        Q(z) = erfc(big(z) / sqrt(big(2))) / 2
        for (d0, l, u, x, logtp) in (
            (Normal(), 40.0, nothing, 40.5, log(Q(40))),
            (LogNormal(-40.0, 1.0), 1.0, nothing, 1.5, log(Q(40))),
            (Normal(), 40.0, 41.0, 40.5, log(Q(40) - Q(41))),
            (Poisson(2.0), 40, nothing, 41, log(sum(exp(-big(2)) * big(2)^k / factorial(big(k)) for k in 40:400))),
        )
            d = truncated(d0, l, u)
            @test d.logtp ≈ logtp rtol=1e-14
            @test logpdf(d, x) ≈ logpdf(d0, x) - logtp rtol=1e-14
        end
    end
end

@testset "ccdf and logccdf in the tails and at the bounds (#2089, #2095)" begin
    # Discrete distributions: the mass at the lower bound is not part of the ccdf
    for (upper, p) in ((nothing, 1 / 3), (2, 1 / 3), (1, 0.0))
        d = truncated(Binomial(2, 0.5); lower=1, upper=upper)
        @test ccdf(d, 1) ≈ p rtol=1e-14
        @test ccdf(d, 1) ≈ 1 - cdf(d, 1) rtol=1e-14
        @test logccdf(d, 1) ≈ log(p)
        @test ccdf(d, 0) === 1.0
        @test logccdf(d, 0) === 0.0
    end

    # Reference values from the survival function S(t) = P(X > t) of the untruncated distribution
    # in 256-bit precision: P(X > x | l ≤ X ≤ u) = (S(x) - S(u)) / (P(X ≥ l) - S(u))
    S_normal(t) = normccdf(big(float(t)))
    S_poisson(λ, k) = 1 - sum(exp(-big(λ)) * big(λ)^j / factorial(big(j)) for j in 0:k)
    S_geometric(p, k) = (1 - big(p))^(k + 1)
    setprecision(BigFloat, 256) do
        for (d, x, ref) in (
            # continuous, right tail
            (truncated(Normal(); lower=10.0), 10.5, S_normal(10.5) / S_normal(10)),
            (truncated(Normal(), 9.0, 10.0), 9.99, (S_normal(9.99) - S_normal(10)) / (S_normal(9) - S_normal(10))),
            (truncated(Normal(), 8.0, 9.0), 8.1, (S_normal(8.1) - S_normal(9)) / (S_normal(8) - S_normal(9))),
            # discrete, right tail
            (truncated(Poisson(1.0); lower=20), 21, S_poisson(1.0, 21) / S_poisson(1.0, 19)),
            # discrete, at the lower bound
            (truncated(Poisson(1.0); lower=20), 20, S_poisson(1.0, 20) / S_poisson(1.0, 19)),
            (truncated(Poisson(3.0), 2, 6), 2,
             (S_poisson(3.0, 2) - S_poisson(3.0, 6)) / (S_poisson(3.0, 1) - S_poisson(3.0, 6))),
            # discrete, truncated mass concentrated at the lower bound
            (truncated(Poisson(1e-6); lower=3), 3, S_poisson(1e-6, 3) / S_poisson(1e-6, 2)),
            (truncated(Poisson(0.001); lower=5), 5, S_poisson(0.001, 5) / S_poisson(0.001, 4)),
            (truncated(Geometric(0.999); lower=3), 3, S_geometric(0.999, 3) / S_geometric(0.999, 2)),
        )
            @test @inferred(ccdf(d, x)) ≈ ref rtol=1e-13
            @test @inferred(logccdf(d, x)) ≈ log(ref) rtol=1e-13
        end
        # continuous, left tail
        d = truncated(Normal(), -10.0, -9.0)
        ref = (S_normal(-9.5) - S_normal(-9)) / (S_normal(-10) - S_normal(-9))
        @test @inferred(ccdf(d, -9.5)) ≈ ref rtol=1e-13
        @test @inferred(logccdf(d, -9.5)) ≈ log(ref) atol=1e-14
    end

    # At and above the upper bound
    for d in (
        truncated(Normal(), 9.0, 10.0),
        truncated(Normal(); upper=2.0),
        truncated(Normal(); upper=-2.0),
        truncated(Poisson(3.0), 2, 6),
        truncated(Binomial(10, 0.3); upper=4),
    )
        u = d.upper
        @test @inferred(ccdf(d, u)) === 0.0
        @test @inferred(logccdf(d, u)) === -Inf
        @test ccdf(d, u + 1) === 0.0
        @test logccdf(d, u + 1) === -Inf
    end

    # Continuous distributions: no mass at the lower bound
    d = truncated(Normal(); lower=10.0)
    @test @inferred(ccdf(d, 10.0)) === 1.0
    @test @inferred(logccdf(d, 10.0)) === 0.0
    for d in (
        truncated(Normal(); lower=0.0),
        truncated(Gamma(2, 1), 1.0, 3.0),
        truncated(Beta(2, 3); lower=0.3),
    )
        l = d.lower
        @test @inferred(ccdf(d, l)) === 1.0
        @test @inferred(logccdf(d, l)) === 0.0
        @test ccdf(d, prevfloat(l)) === 1.0
        @test logccdf(d, prevfloat(l)) === 0.0
        @test ccdf(d, nextfloat(l)) ≈ 1
        @test logccdf(d, nextfloat(l)) ≈ 0 atol=1e-12
    end
end

@testset "derivatives of logcdf and logccdf" begin
    derivative(f, x) = ForwardDiff.derivative(f, x)
    derivative2(f, x) = derivative(y -> derivative(f, y), x)

    # log(P(a ≤ X ≤ b) / P(l ≤ X ≤ u)) for X ~ Normal(μ, 1) where `nothing` is a missing bound
    Q(z) = erfc(z / sqrt(big(2))) / 2
    S(x, μ) = x === nothing ? zero(μ) : Q(x - μ)
    from(x, μ) = x === nothing ? one(μ) : Q(x - μ)
    logratio(a, b, l, u, μ) = log((from(a, μ) - S(b, μ)) / (from(l, μ) - S(u, μ)))

    setprecision(BigFloat, 1024) do
        @testset "lower=$l, upper=$u, x=$x" for (l, u, x) in (
            (0.0, nothing, 1.0), (3.0, nothing, 3.5), (40.0, nothing, 40.5),
            (nothing, 2.0, 1.0), (nothing, -3.0, -3.5), (nothing, 50.0, 1.0),
            (-1.0, 2.0, 0.5), (0.0, 50.0, 1.0), (8.0, 9.0, 8.1), (-9.0, -8.0, -8.1),
        )
            for (f, ref) in (
                (logcdf, μ -> logratio(l, x, l, u, μ)),
                (logccdf, μ -> logratio(x, u, l, u, μ)),
            )
                g(μ) = f(truncated(Normal(μ, 1.0), l, u), x)
                @test @inferred(g(0.1)) ≈ ref(big(0.1)) rtol=1e-11
                @test derivative(g, 0.1) ≈ derivative(ref, big(0.1)) rtol=1e-10
                @test derivative2(g, 0.1) ≈ derivative2(ref, big(0.1)) rtol=1e-7
            end
        end
    end
end

@testset "number types" begin
    for (l, u) in ((-1.0f0, 1.0f0), (3.0f0, nothing), (nothing, -3.0f0), (8.0f0, 9.0f0))
        d = @inferred(truncated(Normal(0.0f0, 1.0f0), l, u))
        d64 = truncated(Normal(), l === nothing ? nothing : Float64(l), u === nothing ? nothing : Float64(u))
        x = @inferred(quantile(d, 0.3f0))
        @test x isa Float32
        @test x ≈ quantile(d64, 0.3) rtol=1e-5
        for f in (cdf, ccdf, logcdf, logccdf)
            @test @inferred(f(d, x)) isa Float32
            @test f(d, x) ≈ f(d64, Float64(x)) rtol=1e-3
        end
    end
end

@testset "deprecated constructor with probabilities" begin
    for (d0, l, u) in ((Normal(), -1.0, 2.0), (Normal(), 1.0, 2.0), (Normal(), -2.0, -1.0), (Poisson(3.0), 2.0, 6.0))
        d = truncated(d0, l, u)
        d2 = @test_deprecated Distributions.Truncated(d0, l, u, d.lcdf, d.ucdf, d.tp, d.logtp)
        x = d0 isa Poisson ? 3 : (l + u) / 2
        for f in (cdf, ccdf, logcdf, logccdf)
            @test f(d2, x) ≈ f(d, x) rtol=1e-12
        end
    end
end
