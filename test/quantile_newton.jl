using Distributions
using Test


d = Normal()
@test Distributions.quantile_newton(d, 0.5) == quantile(d, 0.5)
@test Distributions.cquantile_newton(d, 0.5) == cquantile(d, 0.5)

# issue #1571
@testset "InverseGaussian quantile convergence (#1571)" begin
    d = InverseGaussian(1.0, 0.25)
    p = 0.999996
    x = quantile(d, p)
    @test isfinite(x)
    @test cdf(d, x) ≈ p
end

# issue #2061
@testset "InverseGaussian quantile convergence (#2061)" begin
    d = InverseGaussian(2.8853900817779268)
    p = 0.9999996485182184
    x = quantile(d, p)
    @test isfinite(x)
    @test cdf(d, x) ≈ p
end

# issue #1898: large-σ InverseGaussian, `p` far in the tail. `2 * cdf(Normal(), 5) - 1` is the
# value `erf(5 / sqrt(2))` from the original report.
@testset "InverseGaussian quantile convergence (#1898)" begin
    d = InverseGaussian(1.187997687788096, 60.467382225458564)
    p = 2 * cdf(Normal(), 5) - 1
    x = quantile(d, p)
    @test isfinite(x)
    @test cdf(d, x) ≈ p
end

# the Roots defaults are type-aware: `Float32` must converge (and preserve the element type)
# without the absolute tolerance floor that the hand-rolled loops needed to avoid an infinite loop.
@testset "Float32 quantile round-trip" begin
    d = InverseGaussian(2.0f0, 3.0f0)
    for p in (0.1f0, 0.5f0, 0.9f0, 0.999f0)
        x = quantile(d, p)
        @test x isa Float32
        @test isfinite(x)
        @test cdf(d, x) ≈ p
    end
end

# issue #2125: `quantile_bisect` returns the smallest `x` with `cdf(d, x) ≥ p`
@testset "quantile_bisect at the end of a flat stretch (#2125)" begin
    # the cdf jumps at zero: the bisection must not halve towards zero through the exponent range
    d = censored(Uniform(-1, 1); lower = 0)
    for T in (Float64, BigFloat)
        @test Distributions.quantile_bisect(d, 0.5, T(-1), T(0)) == 0
        @test Distributions.quantile_bisect(d, 0.5, T(-1), T(1)) == 0
    end
    # unbounded brackets: the solver can start the search at `floatmax`
    for T in (Float64, BigFloat)
        @test Distributions.quantile_bisect(Uniform(-3, -1), 1.0, T(-Inf), T(Inf)) == -1
        @test Distributions.quantile_bisect(Uniform(), 1.0, T(0), T(Inf)) == 1
        # `p = 0` gives the lower bound, `minimum(d)` here, without searching towards `-Inf`
        d = MixtureModel([Uniform(T(0), T(1)), Gumbel(T(50), T(1))])
        @test quantile(d, T(0)) == -Inf
    end
    # an answer at the lower bound does not need the cdf at `-Inf`, where Chernoff's cdf throws
    @test Distributions.quantile_bisect(truncated(Chernoff(), 0.0, 1.0), 0.0) == 0
    @test Distributions.quantile_bisect(censored(Chernoff(); lower = 0.0), 0.5, 0.0, 1.0) == 0
    # a level that the computed cdf never reaches
    d = MixtureModel([Uniform(Float32(i), Float32(i + 1)) for i in 0:11], fill(1f0 / 12, 12))
    @test_throws ArgumentError quantile(d, 9_999_999 // 10_000_000)
end
