using Distributions, Test

@testset "Beta variance" begin
    for (α, β) in [
        (2.0, 3.0),
        (Float16(20), Float16(20)),
        (Float16(20), Float16(30)),
        (Float16(60000), Float16(60000)),
        (Float32(1e20), Float32(1e20)),
        (1e154, 1e154),
        (1e200, 1e200),
        (1e-200, 1e-200),
        (1e308, 1.5e308),
        (1.5e308, 1e308),
        (1e308, 1e308),
    ]
        T = typeof(α)
        observed = var(Beta(α, β))
        expected = setprecision(BigFloat, 256) do
            a = BigFloat(α)
            b = BigFloat(β)
            s = a + b
            T(a * b / (s^2 * (s + 1)))
        end

        @test observed isa T
        @test isapprox(observed, expected; rtol=0, atol=4 * eps(expected))
    end
end
