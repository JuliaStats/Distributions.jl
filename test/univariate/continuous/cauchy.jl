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
            for (μ, σ) in ((0.0, 1.0), (0.0, 2.5))
                d = Cauchy(μ, σ)
                x = σ * z
                @test cdf(d, -x) ≈ p rtol = 1e-15
                @test ccdf(d, x) ≈ p rtol = 1e-15
                @test logcdf(d, -x) ≈ log(p) rtol = 1e-15
                @test logccdf(d, x) ≈ log(p) rtol = 1e-15
                @test quantile(d, p) ≈ -x rtol = 1e-15
                @test cquantile(d, p) ≈ x rtol = 1e-15
            end
        end

        d = Cauchy(2.0, 3.0)
        @test quantile(d, 0) == cquantile(d, 1) == -Inf
        @test quantile(d, 1) == cquantile(d, 0) == Inf
        @test cdf(d, -Inf) == ccdf(d, Inf) == 0
        @test cdf(d, Inf) == ccdf(d, -Inf) == 1
        @test cdf(d, 2.0) == ccdf(d, 2.0) == 0.5
        @test quantile(d, 0.5) == cquantile(d, 0.5) == 2.0
    end
end
