using Test, Distributions, StatsBase

@testset "TDist(Inf) is Normal(0,1)" begin
    T = TDist(Inf)
    N = Normal(0, 1)

    x = rand(N)
    z = rand(T, 10000000)

    @test mean(T) == mean(N)
    @test median(T) == median(N)
    @test mode(T) == mode(N)
    @test var(T) == var(N)
    @test skewness(T) == skewness(N)
    @test kurtosis(T) == kurtosis(N)
    @test entropy(T) == entropy(N)
    @test pdf(T, x) ≈ pdf(N, x)
    @test logpdf(T, x) ≈ logpdf(N, x)
    @test gradlogpdf(T, x) ≈ gradlogpdf(N, x)
    @test cf(T, x) ≈ cf(N, x)

    fnecdf = ecdf(z)
    y = [-1.96, -1.644854, -1.281552, -0.6744898, 0, 0.6744898, 1.281552, 1.644854, 1.96]
    @test isapprox(fnecdf(y), [0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975], atol=1e-3)
end

@testset "Beta moments at extreme shape parameters" begin
    for (α, β) in (
        (1e308, 1e308),
        (1.6e308, 8e307),
        (1e154, 1e154),
        (1e200, 1e200),
        (1e-308, 1e-308),
        (2.5f38, 2.5f38),
        (1.0f-38, 1.0f-38),
        (2.0, 3.0),
    )
        d = Beta(α, β)
        T = typeof(α)
        reference = setprecision(BigFloat, 256) do
            a, b = BigFloat(α), BigFloat(β)
            s = a + b
            (T(a / s), T((a - 1) / (s - 2)), T(a * b / (s^2 * (s + 1))))
        end
        @test mean(d) ≈ reference[1] rtol=4eps(T)
        if α > 1 && β > 1
            @test mode(d) ≈ reference[2] rtol=4eps(T)
        end
        @test var(d) ≈ reference[3] rtol=4eps(T) atol=nextfloat(zero(T))
    end

    @test_throws DomainError mode(Beta(1, 2))
    @test iszero(mean(Beta(2.0, Inf)))
    @test iszero(mode(Beta(2.0, Inf)))
    @test isnan(var(Beta(2.0, Inf)))
    @test isnan(mean(Beta(Inf, 2.0)))
    @test isnan(mode(Beta(Inf, 2.0)))
    @test isnan(var(Beta(Inf, 2.0)))
end
