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

# issue #2136: Newton's method can leave the support, where `logcdf` and `logccdf` are `-Inf`
@testset "invlogcdf and invlogccdf in the tails (#2136)" begin
    @testset "$d" for d in (
            InverseGaussian(2.0), Kolmogorov(),
            Triweight(), Triweight(-100.0, 5.0),
            Biweight(), Biweight(100.0, 1.0),
            Epanechnikov(), Epanechnikov(100.0, 1.0),
            Semicircle(1.0),
        ), p in (1e-2, 1e-4, 1e-8)
        @test logcdf(d, invlogcdf(d, log(p))) ≈ log(p)
        @test logccdf(d, invlogccdf(d, log(p))) ≈ log(p)
    end
    @testset "far tails: lp = $lp" for lp in (-200.0, -800.0)
        d = InverseGaussian(2.0)
        @test logcdf(d, invlogcdf(d, lp)) ≈ lp
        @test logccdf(d, invlogccdf(d, lp)) ≈ lp
        # the quantile is not distinguishable from the bounds
        @test invlogcdf(Semicircle(1.0), lp) ≈ -1
        @test invlogccdf(Semicircle(1.0), lp) ≈ 1
    end
    @testset "Float32: $d" for d in (
            InverseGaussian(2.0f0), Triweight(0.0f0, 1.0f0), Biweight(0.0f0, 1.0f0),
            Epanechnikov(0.0f0, 1.0f0), Semicircle(1.0f0),
        )
        lp = log(1.0f-4)
        @test logcdf(d, invlogcdf(d, lp)) ≈ lp rtol = 1.0f-3
        @test logccdf(d, invlogccdf(d, lp)) ≈ lp rtol = 1.0f-3
    end
    @test invlogcdf(InverseGaussian(2.0f0), log(1.0f-4)) isa Float32
    @test invlogccdf(InverseGaussian(2.0f0), log(1.0f-4)) isa Float32
    # `Float32` quantiles close to the upper bound and far from the mode
    d = Epanechnikov(0.0f0, 1.0f0)
    @test logcdf(d, invlogcdf(d, -1.0f-6)) ≈ -1.0f-6 rtol = 0.2
    @test logccdf(d, invlogccdf(d, -1.0f-6)) ≈ -1.0f-6 rtol = 0.2
    d = InverseGaussian(1000.0f0, 1.0f0)
    @test logccdf(d, invlogccdf(d, -80.0f0)) ≈ -80 rtol = 1.0f-3
end
