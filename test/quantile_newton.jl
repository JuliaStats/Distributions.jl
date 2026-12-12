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

# issue #2125: `quantile_bisect` returns the left end of a stretch where the cdf is flat at level `p`
@testset "quantile_bisect at the end of a flat stretch (#2125)" begin
    # the cdf jumps from 0 to `p` at zero
    d = censored(Uniform(-1, 1); lower = 0)
    for T in (Float64, BigFloat)
        @test Distributions.quantile_bisect(d, 0.5, T(-1), T(0)) == 0
        @test Distributions.quantile_bisect(d, 0.5, T(-1), T(1)) == 0
    end
    # the cdf jumps to `p` at the lower end of the bracket
    @test Distributions.quantile_bisect(censored(Normal(); lower = 0.0), 0.5, 0.0, 1.0) == 0
    # the flat stretch reaches the upper end of the bracket
    d = MixtureModel([Uniform(0, 1), Uniform(2, 3)])
    @test Distributions.quantile_bisect(d, 0.5, 0.0, 1.75) ≈ 1 rtol = 8eps()
    # a flat stretch in a distribution that is not a mixture
    @test Distributions.quantile_bisect(truncated(d, 0.0, 3.0), 0.5) ≈ 1 rtol = 8eps()
    # `p = 0` and `p = 1` give the ends of the bracket, also where they are infinite
    @test Distributions.quantile_bisect(Normal(), 0.0) == -Inf
    @test Distributions.quantile_bisect(Normal(), 1.0) == Inf
    # the computed cdf of `Cosine` is 1 before its maximum
    for T in (Float32, Float64)
        @test quantile(Cosine(T(0), T(1)), T(1)) === T(1)
    end
end
