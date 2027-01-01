@testset "cauchy.jl" begin
    # affine transformations
    test_affine_transformations(Cauchy, randn(), randn()^2)

    # accuracy in the tails, reference values computed with `BigFloat` (#2131)
    @testset "tails" begin
        for (z, p) in (
            (1e4, 3.183098851227577e-5),
            (1e8, 3.1830988618379066e-9),
            (1e16, 3.183098861837907e-17),
            (1e300, 3.1830988618379065e-301),
        )
            for (μ, σ) in ((0.0, 1.0), (0.0, 2.5), (2.0, 3.0))
                d = Cauchy(μ, σ)
                xl = μ - σ * z
                xr = μ + σ * z
                @test cdf(d, xl) ≈ p rtol = 1e-15
                @test ccdf(d, xr) ≈ p rtol = 1e-15
                @test logcdf(d, xl) ≈ log(p) rtol = 1e-15
                @test logccdf(d, xr) ≈ log(p) rtol = 1e-15
                # probabilities close to 1
                @test logcdf(d, xr) ≈ log1p(-p) rtol = 1e-15
                @test logccdf(d, xl) ≈ log1p(-p) rtol = 1e-15
                @test quantile(d, p) ≈ xl rtol = 1e-15
                @test cquantile(d, p) ≈ xr rtol = 1e-15
            end
        end

        # the quantile is finite even though `1 / p` overflows
        @test quantile(Cauchy(0.0, 1e-10), 1e-310) ≈ -3.183098861837894e299 rtol = 1e-15

        for x in (-1e16, -1e10, 1e10, 1e16)
            d = Cauchy()
            @test invlogcdf(d, logcdf(d, x)) ≈ x rtol = 1e-14
            @test invlogccdf(d, logccdf(d, x)) ≈ x rtol = 1e-14
        end
    end

    @testset "limits and median" begin
        d = Cauchy(2.0, 3.0)
        for (p0, p1) in ((0, 1), (0.0, 1.0))
            @test quantile(d, p0) == cquantile(d, p1) == -Inf
            @test quantile(d, p1) == cquantile(d, p0) == Inf
        end
        @test invlogcdf(d, -Inf) == invlogccdf(d, 0.0) == -Inf
        @test invlogcdf(d, 0.0) == invlogccdf(d, -Inf) == Inf
        @test cdf(d, -Inf) == ccdf(d, Inf) == 0
        @test cdf(d, Inf) == ccdf(d, -Inf) == 1
        @test cdf(d, 2.0) == ccdf(d, 2.0) == 0.5
        @test quantile(d, 0.5) == cquantile(d, 0.5) == 2.0
    end

    @testset "$T" for T in (Float32, BigFloat)
        d = Cauchy(T(2), T(3))
        rtol = 10 * eps(T)
        for z in (T(1e4), T(1e10))
            # `cdf(d, μ - σ * z) = atan(1 / z) / π`
            p = T(atan(inv(big(z))) / π)
            x = 2 - 3 * z
            for (y, ref) in (
                (cdf(d, x), p),
                (ccdf(d, 4 - x), p),
                (logcdf(d, x), log(p)),
                (logccdf(d, 4 - x), log(p)),
                (logcdf(d, 4 - x), log1p(-p)),
                (logccdf(d, x), log1p(-p)),
                (quantile(d, p), x),
                (cquantile(d, p), 4 - x),
                (invlogcdf(d, log1p(-p)), 4 - x),
                (invlogccdf(d, log1p(-p)), x),
            )
                @test y isa T
                @test y ≈ ref rtol = rtol
            end
        end
        @test cdf(d, T(Inf)) == ccdf(d, -T(Inf)) == 1
        @test quantile(d, zero(T)) == cquantile(d, one(T)) == -Inf
        @test quantile(d, one(T)) == cquantile(d, zero(T)) == Inf
    end
end
