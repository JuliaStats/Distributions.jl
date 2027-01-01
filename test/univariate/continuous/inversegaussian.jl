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
