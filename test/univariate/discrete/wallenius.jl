using Distributions
using Test
import ForwardDiff

@testset "Wallenius noncentral hypergeometric probability" begin
    central = Hypergeometric(140, 260, 210)
    equalweights = WalleniusNoncentralHypergeometric(140, 260, 210, 1)
    for k in (0, 58, 74, 140)
        @test logpdf(equalweights, k) ≈ logpdf(central, k) atol=1e-9
    end

    # Obtained by propagating the probabilities of the two possible draws at each step.
    d = WalleniusNoncentralHypergeometric(100, 400, 160, 0.001)
    @test logpdf(d, 37) ≈ -223.99232130389922 atol=1e-9
    # No successes requires 160 consecutive failures.
    @test logpdf(d, 0) ≈ -sum(i -> log1p(0.1 / (400 - i)), 0:159) atol=1e-10

    d = WalleniusNoncentralHypergeometric(2, 2, 2, 2)
    @test pdf.(Ref(d), 0:2) ≈ [1/15, 3/5, 1/3]
    @test pdf(WalleniusNoncentralHypergeometric(0, 6, 5, 3), 0) == 1
    # Two successes have probability ω/(ω+1) * ω/(ω+2).
    f(ω) = logpdf(WalleniusNoncentralHypergeometric(2, 2, 2, ω), 2)
    @test ForwardDiff.derivative(f, 2.0) ≈ 5/12
end
