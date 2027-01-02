@testset "InverseGaussian cdf outside of [0, 1] (#1873)" begin
    for d in [
        InverseGaussian(1.65, 590),
        InverseGaussian(0.5, 1000)
    ]
        for x in [0.02, 1.0, 20.0, 300.0]
            p = cdf(d, x)
            @test 0.0 <= p <= 1.0
            @test p ≈ exp(logcdf(d, x))

            q = ccdf(d, x)
            @test 0.0 <= q <= 1.0
            @test q ≈ exp(logccdf(d, x))

            @test (p + q) ≈ 1
        end
    end
end

@testset "InverseGaussian mode" begin
    @test mode(InverseGaussian(1.0, 1.0)) ≈ (sqrt(13) - 3) / 2
    # no cancellation if `μ` is much larger than `λ`, where the mode is close to `λ / 3`
    @test mode(InverseGaussian(1.0e9, 1.0)) ≈ 1 / 3
    @test @inferred(mode(InverseGaussian(1.0f5, 1.0f0))) ≈ 1.0f0 / 3
    @test mode(InverseGaussian(1.0f5, 1.0f0)) isa Float32
    # the mode is close to `μ` if `λ` is much larger than `μ`
    @test mode(InverseGaussian(1.0, 1.0e9)) ≈ 1
end

@testset "InverseGaussian accuracy" begin
    # no cancellation of large terms if `λ / μ` is large
    for x in (0.9999, 1.0, 1.0001)
        d32 = InverseGaussian(1.0f0, 1.0f8)
        d64 = InverseGaussian(1.0, 1.0e8)
        y = Float32(x)
        @test cdf(d32, y) ≈ cdf(d64, y) rtol = 1.0f-3
        @test ccdf(d32, y) ≈ ccdf(d64, y) rtol = 1.0f-3
        @test logcdf(d32, y) ≈ logcdf(d64, y) rtol = 1.0f-3
        @test logccdf(d32, y) ≈ logccdf(d64, y) rtol = 1.0f-3
    end
    # `logccdf` is finite far in the upper tail
    d32 = InverseGaussian(13.0f0, 11.0f0)
    d64 = InverseGaussian(13.0, 11.0)
    @test logccdf(d32, 2.0f5) ≈ logccdf(d64, 2.0e5) rtol = 1.0f-5
    # the limits at the ends of the support
    for T in (Float32, Float64), λ in (0.01, 5)
        d = InverseGaussian(T(1), T(λ))
        @test logcdf(d, T(0)) === T(-Inf)
        @test logccdf(d, T(0)) == 0
        @test logcdf(d, T(Inf)) === T(0)
        @test logccdf(d, T(Inf)) === T(-Inf)
    end
end
