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

# the relative tolerance of Roots is scaled with `|x|`
@testset "large quantiles of InverseGaussian" begin
    d = InverseGaussian(1000.0, 1.0)
    for p in (1e-4, 1e-8, 1e-12)
        @test cdf(d, quantile(d, 1 - p)) ≈ 1 - p atol = 1e-14
        @test ccdf(d, cquantile(d, p)) ≈ p atol = 1e-14
        @test logcdf(d, invlogcdf(d, -p)) ≈ -p atol = 1e-14
        @test logccdf(d, invlogccdf(d, log(p))) ≈ log(p)
    end
    # needs more than 40 iterations
    d = InverseGaussian(1.0e5, 1.0e-3)
    @test cdf(d, quantile(d, 1 - 1e-10)) ≈ 1 - 1e-10 atol = 1e-14
    @test ccdf(d, cquantile(d, 1e-10)) ≈ 1e-10 atol = 1e-14
    @test logcdf(d, invlogcdf(d, -1e-10)) ≈ -1e-10 atol = 1e-14
    d = InverseGaussian(1000.0f0, 1.0f0)
    @test cdf(d, quantile(d, 0.999f0)) ≈ 0.999f0 atol = 1.0f-6
    @test ccdf(d, cquantile(d, 0.001f0)) ≈ 0.001f0 atol = 1.0f-6
end

# the absolute tolerance of Roots for `x` is larger than these quantiles
@testset "small quantiles: $d" for d in (
        InverseGaussian(1.0e-16, 1.0e-16), InverseGaussian(1.0f-7, 1.0f-7),
        Epanechnikov(0.0, 1.0e-16), Epanechnikov(0.0f0, 1.0f-7),
    )
    T = partype(d)
    for p in (T(0.1), T(0.5), T(0.9))
        @test cdf(d, quantile(d, p)) ≈ p
        @test ccdf(d, cquantile(d, p)) ≈ p
        @test logcdf(d, invlogcdf(d, log(p))) ≈ log(p)
        @test logccdf(d, invlogccdf(d, log(p))) ≈ log(p)
    end
end

# the search starts at the mode, which must not be rounded to zero
@testset "skewed InverseGaussian: $d" for d in (
        InverseGaussian(1.0e8, 1.0), InverseGaussian(3000.0f0, 1.0f0),
    )
    T = partype(d)
    for p in (T(0.1), T(0.5), T(0.9))
        @test cdf(d, quantile(d, p)) ≈ p
        @test ccdf(d, cquantile(d, p)) ≈ p
        @test logcdf(d, invlogcdf(d, log(p))) ≈ log(p)
        @test logccdf(d, invlogccdf(d, log(p))) ≈ log(p)
    end
end

# the rounding error of `logccdf` is larger than `4 * eps()` here
@testset "rounding errors of logccdf" begin
    d = InverseGaussian(10.0, 1.0e-8)
    @test logccdf(d, invlogccdf(d, -7.0)) ≈ -7
end

# the `Float32` rounding errors of `cdf`, `logcdf` etc. must stay small if `λ / μ` is large
@testset "Float32 InverseGaussian with large λ / μ" begin
    d32 = InverseGaussian(1.0f0, 1.0f8)
    d64 = InverseGaussian(1.0, 1.0e8)
    for p in (0.01f0, 0.3f0, 0.7f0, 0.99f0)
        @test quantile(d32, p) ≈ quantile(d64, p) rtol = 4 * eps(Float32)
        @test cquantile(d32, p) ≈ cquantile(d64, p) rtol = 4 * eps(Float32)
        @test invlogcdf(d32, log(p)) ≈ invlogcdf(d64, log(p)) rtol = 4 * eps(Float32)
        @test invlogccdf(d32, log(p)) ≈ invlogccdf(d64, log(p)) rtol = 4 * eps(Float32)
    end
end

# only a few `Float32` numbers in the support, so `p` cannot be matched exactly
@testset "narrow Float32 distributions" begin
    d32 = Epanechnikov(10000.0f0, 0.01f0)
    d64 = Epanechnikov(10000.0, 0.01)
    for p in (0.1f0, 0.3f0, 0.7f0, 0.9f0)
        @test quantile(d32, p) ≈ quantile(d64, p) rtol = 2 * eps(Float32)
        @test cquantile(d32, p) ≈ cquantile(d64, p) rtol = 2 * eps(Float32)
        @test invlogcdf(d32, log(p)) ≈ invlogcdf(d64, log(p)) rtol = 2 * eps(Float32)
        @test invlogccdf(d32, log(p)) ≈ invlogccdf(d64, log(p)) rtol = 2 * eps(Float32)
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
    @test logcdf(d, invlogcdf(d, -1.0f-6)) ≈ -1.0f-6 atol = 4 * eps(Float32)
    @test logccdf(d, invlogccdf(d, -1.0f-6)) ≈ -1.0f-6 atol = 4 * eps(Float32)
    d = InverseGaussian(1000.0f0, 1.0f0)
    @test logccdf(d, invlogccdf(d, -80.0f0)) ≈ -80 rtol = 1.0f-3
end
