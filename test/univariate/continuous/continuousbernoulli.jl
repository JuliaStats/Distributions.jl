using Distributions
using ForwardDiff
using QuadGK
using Random
using StableRNGs
using Statistics
using Test

using Distributions: expectation

@testset "ContinuousBernoulli" begin
    @testset "constructor and parameters" begin
        @test ContinuousBernoulli() === ContinuousBernoulli(0.5)
        @test ContinuousBernoulli() isa ContinuousBernoulli{Float64}

        d = ContinuousBernoulli(0.3)
        @test d isa ContinuousBernoulli{Float64}
        @test params(d) == (0.3,)
        @test Distributions.namedparams(d) == (λ = 0.3,)
        @test partype(d) === Float64
        @test fieldtype(typeof(d), :λ) === Float64
        @test d == deepcopy(d)

        @test ContinuousBernoulli(0.3f0) isa ContinuousBernoulli{Float32}
        @test ContinuousBernoulli(0.3f0).λ === 0.3f0
        @test convert(ContinuousBernoulli{Float32}, d) === ContinuousBernoulli(0.3f0)
        @test convert(ContinuousBernoulli{Float64}, ContinuousBernoulli(0.3f0)) ==
            ContinuousBernoulli(Float64(0.3f0))
        @test convert(ContinuousBernoulli{Float64}, d) === d

        @test_throws DomainError ContinuousBernoulli(0.0)
        @test_throws DomainError ContinuousBernoulli(1.0)
        @test_throws DomainError ContinuousBernoulli(-0.1)
        @test_throws DomainError ContinuousBernoulli(1.1)
        @test_throws DomainError ContinuousBernoulli(NaN)
        @test_throws DomainError ContinuousBernoulli(Inf)
        @test_throws DomainError ContinuousBernoulli(-Inf)
        @test_throws DomainError ContinuousBernoulli(0)
        @test_throws DomainError ContinuousBernoulli(1)
        @test ContinuousBernoulli(0.0; check_args=false).λ == 0.0
        @test ContinuousBernoulli(1.0; check_args=false).λ == 1.0
    end

    @testset "support" begin
        d = ContinuousBernoulli(0.3)
        @test minimum(d) == 0.0
        @test maximum(d) == 1.0
        @test extrema(d) == (0.0, 1.0)
        @test support(d) == RealInterval(0.0, 1.0)
        @test insupport(d, 0.0)
        @test insupport(d, 0.5)
        @test insupport(d, 1.0)
        @test insupport(d, 0)
        @test insupport(d, 1)
        @test !insupport(d, -0.1)
        @test !insupport(d, 1.1)
        @test !insupport(d, NaN)
    end

    @testset "type stability and floating-point types" begin
        for T in (Float16, Float32, Float64)
            d = ContinuousBernoulli(T(0.3))
            x = T(0.4)
            @test partype(d) === T
            for f in (pdf, logpdf, cdf, ccdf, logcdf, logccdf, gradlogpdf)
                @test @inferred(f(d, x)) isa T
            end
            @test @inferred(quantile(d, x)) isa T
            @test @inferred(cquantile(d, x)) isa T
            @test @inferred(mean(d)) isa T
            @test @inferred(var(d)) isa T
            @test @inferred(entropy(d)) isa T
            @test @inferred(mode(d)) isa T
            @test @inferred(median(d)) isa T
            @test @inferred(std(d)) isa T
            @test @inferred(rand(d)) isa Float64
        end

        @test ContinuousBernoulli(1//2) isa ContinuousBernoulli{Rational{Int}}
        @test partype(ContinuousBernoulli(1//2)) === Rational{Int}
        @test pdf(ContinuousBernoulli(1//2), 1//4) ≈ 1.0

        db = ContinuousBernoulli(big"0.3")
        @test partype(db) === BigFloat
        @test pdf(db, big"0.4") isa BigFloat
        @test mean(db) isa BigFloat
        @test var(db) isa BigFloat
        @test entropy(db) isa BigFloat
        @test quantile(db, big"0.3") isa BigFloat
        @test Float64(pdf(db, big"0.4")) ≈ pdf(ContinuousBernoulli(0.3), 0.4)
        @test Float64(mean(db)) ≈ mean(ContinuousBernoulli(0.3))
        @test Float64(var(db)) ≈ var(ContinuousBernoulli(0.3))
        @test Float64(entropy(db)) ≈ entropy(ContinuousBernoulli(0.3))
        @test Float64(quantile(db, big"0.3")) ≈ quantile(ContinuousBernoulli(0.3), 0.3)
    end

    @testset "reference values" begin
        d = ContinuousBernoulli(0.3)
        @test pdf(d, 0.0) ≈ 1.4827712556776065
        @test pdf(d, 0.4) ≈ 1.0565339191736276
        @test pdf(d, 1.0) ≈ 0.6354733952904028
        @test logpdf(d, 0.4) ≈ 0.05499366278684498
        @test cdf(d, 0.4) ≈ 0.5030548953696096
        @test ccdf(d, 0.4) ≈ 0.4969451046303904
        @test logcdf(d, 0.4) ≈ -0.6870559789136123
        @test logccdf(d, 0.4) ≈ -0.69927571244592
        @test quantile(d, 0.3) ≈ 0.22194347501007772
        @test cquantile(d, 0.3) ≈ 0.602887895329454
        @test cquantile(d, 0.3) ≈ quantile(d, 0.7)
        @test mean(d) ≈ 0.43022250114382876
        @test var(d) ≈ 0.08042515220619448
        @test entropy(d) ≈ -0.029386202232129177
        @test median(d) ≈ 0.39711210467054603
        @test gradlogpdf(d, 0.7) ≈ log(0.3 / 0.7)
    end

    @testset "boundary, nonfinite, and invalid inputs" begin
        d = ContinuousBernoulli(0.3)
        for x in (-1.0, -0.1, 1.1, 2.0, Inf, -Inf)
            @test pdf(d, x) == 0.0
            @test logpdf(d, x) == -Inf
        end
        @test cdf(d, -1.0) == 0.0
        @test cdf(d, 0.0) == 0.0
        @test cdf(d, 1.0) == 1.0
        @test cdf(d, 2.0) == 1.0
        @test cdf(d, -Inf) == 0.0
        @test cdf(d, Inf) == 1.0
        @test ccdf(d, -1.0) == 1.0
        @test ccdf(d, 0.0) == 1.0
        @test ccdf(d, 1.0) == 0.0
        @test ccdf(d, 2.0) == 0.0
        @test ccdf(d, -Inf) == 1.0
        @test ccdf(d, Inf) == 0.0
        @test logcdf(d, 0.0) == -Inf
        @test logcdf(d, 1.0) == 0.0
        @test logcdf(d, -Inf) == -Inf
        @test logcdf(d, Inf) == 0.0
        @test logccdf(d, 0.0) == 0.0
        @test logccdf(d, 1.0) == -Inf
        @test logccdf(d, -Inf) == 0.0
        @test logccdf(d, Inf) == -Inf

        for f in (pdf, logpdf, cdf, ccdf, logcdf, logccdf, gradlogpdf)
            @test isnan(f(d, NaN))
        end
        for f in (quantile, cquantile)
            @test isnan(f(d, NaN))
            @test isnan(f(d, -0.1))
            @test isnan(f(d, 1.1))
        end
        @test quantile(d, 0.0) == 0.0
        @test quantile(d, 1.0) == 1.0
        @test cquantile(d, 0.0) == 1.0
        @test cquantile(d, 1.0) == 0.0

        @test isnan(invlogcdf(d, NaN))
        @test isnan(invlogcdf(d, 0.1))
        @test invlogcdf(d, 0.0) == 1.0
        @test invlogcdf(d, -Inf) == 0.0
        @test isnan(invlogccdf(d, NaN))
        @test isnan(invlogccdf(d, 0.1))
        @test invlogccdf(d, 0.0) == 0.0
        @test invlogccdf(d, -Inf) == 1.0

        @test gradlogpdf(d, -0.1) == 0.0
        @test gradlogpdf(d, 1.1) == 0.0
        @test gradlogpdf(d, 0.0) ≈ log(0.3 / 0.7)
        @test gradlogpdf(d, 1.0) ≈ log(0.3 / 0.7)
    end

    @testset "density, CDF, and quantile formulas" begin
        xs = (0.05, 0.2, 0.4, 0.6, 0.8, 0.95)
        ps = (0.05, 0.2, 0.4, 0.6, 0.8, 0.95)
        for λ in (0.01, 0.1, 0.3, 0.499, 0.501, 0.7, 0.9, 0.99)
            d = ContinuousBernoulli(λ)
            θ = log(λ / (1 - λ))
            # normalization constant from the paper: C(λ) = 2 atanh(1 - 2λ) / (1 - 2λ)
            C = 2 * atanh(1 - 2λ) / (1 - 2λ)
            for x in xs
                @test pdf(d, x) ≈ C * λ^x * (1 - λ)^(1 - x) rtol = 1e-12
                @test logpdf(d, x) ≈ log(pdf(d, x)) rtol = 1e-12
                @test pdf(d, x) ≈ (θ / 2) / sinh(θ / 2) * exp(θ * (x - 1 / 2)) rtol = 1e-12
                @test cdf(d, x) ≈ expm1(θ * x) / expm1(θ) rtol = 1e-11
                @test cdf(d, x) + ccdf(d, x) ≈ 1 atol = 1e-12
                @test logcdf(d, x) ≈ log(cdf(d, x)) rtol = 1e-11
                @test logccdf(d, x) ≈ log(ccdf(d, x)) rtol = 1e-11
            end
            for p in ps
                x = log1p(p * expm1(θ)) / θ
                @test quantile(d, p) ≈ x rtol = 1e-11
                @test cquantile(d, p) ≈ quantile(d, 1 - p) rtol = 1e-11
                @test cdf(d, quantile(d, p)) ≈ p atol = 1e-11
                @test ccdf(d, cquantile(d, p)) ≈ p atol = 1e-11
                @test invlogcdf(d, log(p)) ≈ quantile(d, p) rtol = 1e-10
                @test invlogccdf(d, log(p)) ≈ cquantile(d, p) rtol = 1e-10
            end
            # Compare the moment formulas against high-precision references; the
            # elementary formulas lose accuracy through cancellation for small θ.
            refmean = Float64(1 / 2 - 1 / big(θ) + 1 / (2 * tanh(big(θ) / 2)))
            refvar = Float64(1 / big(θ)^2 - 1 / (4 * sinh(big(θ) / 2)^2))
            @test mean(d) ≈ refmean rtol = 1e-13
            @test var(d) ≈ refvar rtol = 1e-13
            if abs(θ) > 0.5
                @test mean(d) ≈ 1 / 2 - 1 / θ + 1 / (2 * tanh(θ / 2)) rtol = 1e-12
                @test var(d) ≈ 1 / θ^2 - 1 / (4 * sinh(θ / 2)^2) rtol = 1e-12
            end
        end

        # monotonicity
        d = ContinuousBernoulli(0.3)
        cdfvals = cdf.(Ref(d), collect(range(0.0, 1.0; length = 101)))
        @test issorted(cdfvals)
        qvals = quantile.(Ref(d), collect(range(0.0, 1.0; length = 101)))
        @test issorted(qvals)
    end

    @testset "normalization and entropy by quadrature" begin
        for λ in (0.01, 0.1, 0.3, 0.499, 0.5, 0.501, 0.7, 0.9, 0.99, 1e-8, 1 - 1e-8)
            d = ContinuousBernoulli(λ)
            @test quadgk(x -> pdf(d, x), 0.0, 1.0)[1] ≈ 1.0 atol = 1e-10
            @test expectation(x -> x, d) ≈ mean(d) atol = 1e-9
            @test expectation(x -> (x - mean(d))^2, d) ≈ var(d) atol = 1e-9
            @test expectation(x -> -logpdf(d, x), d) ≈ entropy(d) atol = 1e-9
        end
    end

    @testset "uniform limit at λ = 0.5" begin
        d = ContinuousBernoulli(0.5)
        for x in (0.0, 0.1, 0.4, 0.5, 0.7, 1.0)
            @test pdf(d, x) == 1.0
            @test logpdf(d, x) == 0.0
            @test cdf(d, x) == x
            @test ccdf(d, x) == 1 - x
            @test logcdf(d, x) == (x == 0.0 ? -Inf : log(x))
            @test logccdf(d, x) ≈ (x == 1.0 ? -Inf : log(1 - x))
        end
        for p in (0.0, 0.1, 0.4, 0.5, 0.7, 1.0)
            @test quantile(d, p) == p
            @test cquantile(d, p) == 1 - p
            @test invlogcdf(d, log(p)) ≈ p
            @test p == 0.0 ? invlogcdf(d, -Inf) == 0.0 : true
            @test invlogccdf(d, log(1 - p)) ≈ p
        end
        @test mean(d) == 0.5
        @test var(d) == 1 / 12
        @test std(d) ≈ sqrt(1 / 12)
        @test entropy(d) == 0.0
        @test mode(d) == 0.5
        @test isempty(modes(d))
        @test modes(d) == Float64[]
        @test median(d) == 0.5
    end

    @testset "symmetry under λ ↔ 1 - λ" begin
        for λ in (0.05, 0.2, 0.3, 0.7, 0.8, 0.95)
            d = ContinuousBernoulli(λ)
            dc = ContinuousBernoulli(1 - λ)
            for x in (0.0, 0.1, 0.35, 0.5, 0.65, 0.9, 1.0)
                @test pdf(d, x) ≈ pdf(dc, 1 - x)
                @test logpdf(d, x) ≈ logpdf(dc, 1 - x)
                @test cdf(d, x) ≈ ccdf(dc, 1 - x)
                @test logcdf(d, x) ≈ logccdf(dc, 1 - x)
            end
            for p in (0.05, 0.25, 0.5, 0.75, 0.95)
                @test quantile(d, p) ≈ 1 - cquantile(dc, p)
                @test cquantile(d, p) ≈ 1 - quantile(dc, p)
                @test invlogcdf(d, log(p)) ≈ 1 - invlogccdf(dc, log(p))
            end
            @test mean(d) + mean(dc) ≈ 1.0
            @test var(d) ≈ var(dc)
            @test entropy(d) ≈ entropy(dc)
        end
    end

    @testset "mode and modes" begin
        @test mode(ContinuousBernoulli(0.3)) == 0.0
        @test mode(ContinuousBernoulli(0.5)) == 0.5
        @test mode(ContinuousBernoulli(0.7)) == 1.0
        @test modes(ContinuousBernoulli(0.3)) == [0.0]
        @test modes(ContinuousBernoulli(0.7)) == [1.0]
        @test isempty(modes(ContinuousBernoulli(0.5)))
        @test modes(ContinuousBernoulli(0.5)) isa Vector{Float64}
    end

    @testset "numerical stability near λ = 0.5" begin
        for δ in (eps(0.5), 1e-12, 1e-8, 1e-4)
            for λ in (0.5 - δ, 0.5 + δ)
                d = ContinuousBernoulli(λ)
                @test isfinite(pdf(d, 0.4))
                @test isfinite(logpdf(d, 0.4))
                @test isfinite(cdf(d, 0.4))
                @test isfinite(ccdf(d, 0.4))
                @test isfinite(mean(d))
                @test isfinite(var(d)) && var(d) > 0
                @test isfinite(entropy(d))
                @test quantile(d, 0.3) ≈ 0.3 atol = 10 * δ + 1e-12
                @test cdf(d, quantile(d, 0.3)) ≈ 0.3 atol = 1e-10
            end
        end
        # variance and mean approach the uniform values continuously
        for δ in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12)
            d = ContinuousBernoulli(0.5 + δ)
            @test var(d) ≈ 1 / 12 rtol = 10 * δ
            @test mean(d) ≈ 0.5 + δ / 3 rtol = 10 * δ
        end
        @test var(ContinuousBernoulli(0.5)) == 1 / 12
        @test mean(ContinuousBernoulli(0.5)) == 0.5
        @test entropy(ContinuousBernoulli(0.5)) == 0.0

        # ForwardDiff derivatives remain finite and correct near λ = 0.5
        for x in (0.2, 0.5)
            d = ContinuousBernoulli(0.3)
            @test ForwardDiff.derivative(y -> logpdf(d, y), x) ≈ gradlogpdf(d, x)
            @test ForwardDiff.derivative(y -> cdf(d, y), x) ≈ pdf(d, x)
        end
        for λ in (0.5, 0.5 + 1e-6, 0.5 - 1e-6, 0.3, 0.7)
            @test isfinite(ForwardDiff.derivative(l -> logpdf(ContinuousBernoulli(l), 0.4), λ))
            @test isfinite(ForwardDiff.derivative(l -> cdf(ContinuousBernoulli(l), 0.4), λ))
            @test isfinite(ForwardDiff.derivative(l -> quantile(ContinuousBernoulli(l), 0.4), λ))
        end
    end

    @testset "extreme valid parameters" begin
        for λ in (floatmin(Float64), nextfloat(0.0), 1e-100, 1e-16, 1 - 1e-16, prevfloat(1.0))
            d = ContinuousBernoulli(λ)
            @test isfinite(pdf(d, 0.5))
            @test isfinite(logpdf(d, 0.5))
            @test isfinite(cdf(d, 0.5))
            @test isfinite(mean(d))
            @test isfinite(var(d)) && var(d) > 0
            @test isfinite(entropy(d))
        end
        for λ in (1e-100, 1e-16, 0.01, 0.3, 0.7, 0.99, 1 - 1e-16)
            d = ContinuousBernoulli(λ)
            for p in (0.01, 0.25, 0.5, 0.75, 0.99)
                q = quantile(d, p)
                @test 0.0 <= q <= 1.0
                @test cdf(d, q) ≈ p atol = 1e-8
                @test invlogcdf(d, log(p)) ≈ q rtol = 1e-8
            end
        end
    end

    @testset "sampling" begin
        d = ContinuousBernoulli(0.3)
        rng1 = StableRNG(1234)
        rng2 = StableRNG(1234)
        xs1 = rand(rng1, d, 10)
        xs2 = rand(rng2, d, 10)
        @test xs1 == xs2
        @test all(x -> 0.0 <= x <= 1.0, xs1)
        @test typeof(xs1) == Vector{Float64}

        rng3 = MersenneTwister(42)
        rng4 = MersenneTwister(42)
        @test rand(rng3, d, 5) == rand(rng4, d, 5)
        @test @inferred(rand(StableRNG(1), d)) isa Float64

        n = 10^5
        rng = StableRNG(2024)
        for λ in (0.3, 0.5, 0.7)
            d = ContinuousBernoulli(λ)
            sample = rand(rng, d, n)
            @test all(x -> 0.0 <= x <= 1.0, sample)
            @test mean(sample) ≈ mean(d) atol = 5 * sqrt(var(d) / n)
            @test var(sample) ≈ var(d) rtol = 0.05
        end
    end

    @testset "generic interface" begin
        for λ in (0.3, 0.5, 0.7, 0.01, 0.99, 1e-8, 1 - 1e-8)
            d = ContinuousBernoulli(λ)
            test_distr(d, 10^5)
        end
        @test kldivergence(ContinuousBernoulli(0.3), ContinuousBernoulli(0.3)) ≈ 0 atol = 1e-10
        @test kldivergence(ContinuousBernoulli(0.5), Uniform(0, 1)) ≈ 0 atol = 1e-10
        @test kldivergence(ContinuousBernoulli(0.3), ContinuousBernoulli(0.5)) ≈
            -entropy(ContinuousBernoulli(0.3)) atol = 1e-8
        @test kldivergence(ContinuousBernoulli(0.5), ContinuousBernoulli(0.3)) ≈
            log(sinh(log(0.3 / 0.7) / 2) / (log(0.3 / 0.7) / 2)) atol = 1e-8
    end
end
