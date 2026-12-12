using Distributions, Random
using Test
using LinearAlgebra
using ForwardDiff: Dual


# Core testing procedure

function test_mixture(g::UnivariateMixture, n::Int, ns::Int,
                      rng::Union{AbstractRNG, Missing} = missing)
    if g isa UnivariateGMM
        T = eltype(g.means)
    else
        T = eltype(typeof(g))
    end
    X = zeros(T, n)
    for i = 1:n
        X[i] = rand(g)
    end

    K = ncomponents(g)
    pr = @inferred(probs(g))
    @assert length(pr) == K

    # mean
    mu = 0.0
    for k = 1:K
        mu += pr[k] * mean(component(g, k))
    end
    @test @inferred(mean(g)) ≈ mu

    # evaluation of cdf
    cf = zeros(T, n)
    for k = 1:K
        c_k = component(g, k)
        for i = 1:n
            cf[i] += pr[k] * cdf(c_k, X[i])
        end
    end

    for i = 1:n
        @test @inferred(cdf(g, X[i])) ≈ cf[i]
    end
    @test Base.Fix1(cdf, g).(X) ≈ cf

    # evaluation
    P0 = zeros(T, n, K)
    LP0 = zeros(T, n, K)
    for k = 1:K
        c_k = component(g, k)
        for i = 1:n
            x_i = X[i]
            P0[i,k] = pdf(c_k, x_i)
            LP0[i,k] = logpdf(c_k, x_i)
        end
    end

    mix_p0 = P0 * pr
    mix_lp0 = log.(mix_p0)

    for i = 1:n
        @test @inferred(pdf(g, X[i])) ≈ mix_p0[i]
        @test @inferred(logpdf(g, X[i])) ≈ mix_lp0[i]
        @test @inferred(componentwise_pdf(g, X[i])) ≈ vec(P0[i,:])
        @test @inferred(componentwise_logpdf(g, X[i])) ≈ vec(LP0[i,:])
    end

    @test @inferred(map(Base.Fix1(pdf, g), X)) ≈ mix_p0
    @test @inferred(map(Base.Fix1(logpdf, g), X)) ≈ mix_lp0
    @test @inferred(componentwise_pdf(g, X)) ≈ P0
    @test @inferred(componentwise_logpdf(g, X)) ≈ LP0

    # quantile
    αs = float(partype(g))[0.0; 0.49; 0.5; 0.51; 1.0]
    for α in αs
        @test cdf(g, @inferred(quantile(g, α))) ≈ α
    end
    @test @inferred(median(g)) ≈ quantile(g, 1//2)

    # sampling
    # sampling does not work with `Float32` since `AliasTable` does not support `Float32`
    # Ref: https://github.com/JuliaStats/StatsBase.jl/issues/158
    if T <: AbstractFloat && eltype(probs(g)) === Float64
        if ismissing(rng)
            Xs = rand(g, ns)
        else
            Xs = rand(rng, g, ns)
        end
        @test isa(Xs, Vector{T})
        @test length(Xs) == ns
        @test isapprox(mean(Xs), mean(g), atol=0.01)
    end
end

function test_mixture(g::MultivariateMixture, n::Int, ns::Int,
                      rng::Union{AbstractRNG, Missing} = missing)
    X = zeros(length(g), n)
    for i = 1:n
        if ismissing(rng)
            X[:, i] = rand(g)
        else
            X[:, i] = rand(rng, g)
        end
    end

    K = ncomponents(g)
    pr = @inferred(probs(g))
    @assert length(pr) == K

    # mean
    mu = zeros(length(g))
    for k = 1:K
        mu .+= pr[k] .* mean(component(g, k))
    end
    @test @inferred(mean(g)) ≈ mu

    # evaluation
    P0 = zeros(n, K)
    LP0 = zeros(n, K)
    for k = 1:K
        c_k = component(g, k)
        for i = 1:n
            x_i = X[:,i]
            P0[i,k] = pdf(c_k, x_i)
            LP0[i,k] = logpdf(c_k, x_i)
        end
    end

    mix_p0 = P0 * pr
    mix_lp0 = log.(mix_p0)

    for i = 1:n
        x_i = X[:,i]
        @test @inferred(pdf(g, x_i)) ≈ mix_p0[i]
        @test @inferred(logpdf(g, x_i)) ≈ mix_lp0[i]
        @test @inferred(componentwise_pdf(g, x_i)) ≈ vec(P0[i,:])
        @test @inferred(componentwise_logpdf(g, x_i)) ≈ vec(LP0[i,:])
    end
#=
    @show g
    @show size(X)
    @show size(mix_p0)
=#
    @test @inferred(pdf(g, X)) ≈ mix_p0
    @test @inferred(logpdf(g, X)) ≈ mix_lp0
    @test @inferred(componentwise_pdf(g, X)) ≈ P0
    @test @inferred(componentwise_logpdf(g, X)) ≈ LP0

    # sampling
    if ismissing(rng)
        Xs = rand(g, ns)
    else
        Xs = rand(rng, g, ns)
    end
    @test isa(Xs, Matrix{Float64})
    @test size(Xs) == (length(g), ns)
    @test isapprox(vec(mean(Xs, dims=2)), mean(g), atol=0.1)
    @test isapprox(cov(Xs, dims=2)      , cov(g) , atol=0.1)
    @test isapprox(var(Xs, dims=2)      , var(g) , atol=0.1)
end

function test_params(g::AbstractMixtureModel)
    C = eltype(g.components)
    pars = params(g)
    mm = MixtureModel(C, pars...)
    @test g.prior == mm.prior
    @test g.components == mm.components
    @test g == deepcopy(g)
end

function test_params(g::UnivariateGMM)
    pars = params(g)
    mm = UnivariateGMM(pars...)
    @test g == mm
    @test g == deepcopy(g)
end

# Tests

@testset "Testing Mixtures with $key" for (key, rng) in
    Dict("rand(...)" => missing,
         "rand(rng, ...)" => MersenneTwister(123))

    @testset "Testing UnivariateMixture" begin
        g_u = MixtureModel([Normal(), Normal()])
        @test isa(g_u, MixtureModel{Univariate, Continuous, <:Normal})
        @test ncomponents(g_u) == 2
        test_mixture(g_u, 1000, 10^6, rng)
        test_params(g_u)
        @test minimum(g_u) == -Inf
        @test maximum(g_u) == Inf
        @test extrema(g_u) == (-Inf, Inf)
        @test @inferred(median(g_u)) === 0.0
        @test @inferred(quantile(g_u, 0.5f0)) === 0.0

        g_u = MixtureModel(Normal{Float64}, [(0.0, 1.0), (2.0, 1.0), (-4.0, 1.5)], [0.2, 0.5, 0.3])
        @test isa(g_u, MixtureModel{Univariate,Continuous,<:Normal})
        @test ncomponents(g_u) == 3
        test_mixture(g_u, 1000, 10^6, rng)
        test_params(g_u)
        @test minimum(g_u) == -Inf
        @test maximum(g_u) == Inf
        @test extrema(g_u) == (-Inf, Inf)

        g_u = MixtureModel(Normal{Float32}, [(0f0, 1f0), (0f0, 2f0)], [0.4f0, 0.6f0])
        @test isa(g_u, MixtureModel{Univariate,Continuous,<:Normal})
        @test ncomponents(g_u) == 2
        test_mixture(g_u, 1000, 10^6, rng)
        test_params(g_u)
        @test minimum(g_u) == -Inf
        @test maximum(g_u) == Inf
        @test extrema(g_u) == (-Inf, Inf)
        @test @inferred(median(g_u)) === 0f0
        @test @inferred(quantile(g_u, 0.5f0)) === 0f0

        g_u = MixtureModel([TriangularDist(-1,2,0),TriangularDist(-.5,3,1),TriangularDist(-2,0,-1)])
        @test minimum(g_u) ≈ -2.0
        @test maximum(g_u) ≈ 3.0
        @test extrema(g_u) == (minimum(g_u), maximum(g_u))
        @test insupport(g_u, 2.5) == true
        @test insupport(g_u, 3.5) == false

        μ = [0.0, 2.0, -4.0]; σ = [1.0, 1.2, 1.5]; p = [0.2, 0.5, 0.3]
        for T = [Float64, Dual]
            g_u = @inferred UnivariateGMM(map(Dual, μ), map(Dual, σ),
                                          Categorical(map(Dual, p)))
            @test isa(g_u, UnivariateGMM)
            @test ncomponents(g_u) == 3
            test_mixture(g_u, 1000, 10^6, rng)
            test_params(g_u)
            @test minimum(g_u) == -Inf
            @test maximum(g_u) == Inf
            @test extrema(g_u) == (-Inf, Inf)
        end

        # https://github.com/JuliaStats/Distributions.jl/issues/1121
        @test @inferred(logpdf(UnivariateGMM(μ, σ, Categorical(p)), 42)) isa Float64

        @testset "Product 0 NaN in mixtures" begin
            distributions = [
                Normal(-1.0, 0.3),
                Normal(0.0, 0.5),
                Normal(3.0, 1.0),
                Normal(NaN, 1.0),
            ]
            priors = [0.25, 0.25, 0.5, 0.0]
            gmm_normal = MixtureModel(distributions, priors)
            for x in rand(10)
                result = pdf(gmm_normal, x)
                @test !isnan(result)
            end
        end
    end

    @testset "Testing MultivariatevariateMixture" begin
        for T in (Float32, Float64)
            g_m = MixtureModel(
                [ MvNormal([0.0, 0.0], I),
                  MvNormal([0.2, 1.0], I),
                  MvNormal([-0.5, -3.0], 1.6 * I) ],
                T[0.2, 0.5, 0.3])
            @test isa(g_m, MixtureModel{Multivariate, Continuous, <:IsoNormal})
            @test length(components(g_m)) == 3
            @test length(g_m) == 2
            @test insupport(g_m, [0.0, 0.0])
            test_mixture(g_m, 1000, 10^6, rng)
            test_params(g_m)
        end

        u1 =  Uniform()
        u2 =  Uniform(1.0, 2.0)
        utot =Uniform(0.0, 2.0)

        # mixture supposed to be a uniform on [0.0,2.0]
        unif_mixt =  MixtureModel([u1,u2])
        @test var(utot) ≈  var(unif_mixt)
        @test mean(utot) ≈ mean(unif_mixt)
        for x in -1.0:0.5:2.5
            @test cdf(utot,x) ≈ cdf(utot,x)
        end
    end

    # issue #1501
    @testset "quantile of mixture with single component" begin
        for T in (Float32, Float64)
            d = MixtureModel([Normal{T}(T(1), T(0))])
            for p in (0.2, 0.2f0, 1//3)
                @test @inferred(quantile(d, p)) == 1
                @test @inferred(median(d)) == 1
            end
        end
    end

    # issue #1611: bracket of adjacent floating point numbers far from zero
    @testset "adjacent floating point bracket (#1611)" begin
        d = MixtureModel(
            [
                Uniform{Float64}(-0.0001, 0.0001),
                LogNormal{Float64}(11.174347445936371, 1.6086247197750911),
            ],
            [0.8832, 0.1168],
        )
        p = 0.99
        x = quantile(d, p)
        @test isfinite(x)
        @test cdf(d, x) ≈ p
    end

    # issue #1807: high quantile of a mixture of exponentials with very different scales
    @testset "high quantile of exponential mixture (#1807)" begin
        d = MixtureModel(Exponential, [10_000, 1_000_000], [0.5, 0.5])
        p = 0.999
        x = quantile(d, p)
        @test isfinite(x)
        @test cdf(d, x) ≈ p
    end

    # issue #2125: at a level where the cdf is flat, as it is across a gap between the
    # components' supports, the quantile is the left end of the flat stretch
    @testset "quantile at a gap between the supports (#2125)" begin
        u, v = Uniform(0, 1), Uniform(2, 3)
        d = MixtureModel([u, v])
        @test quantile(d, 0.5) == 1
        @test median(d) == 1
        @test Distributions.quantile_bisect(d, 0.5) == 1
        # elsewhere, the left end up to the solver's tolerance
        for (d, p, x) in [
            # the same law written with three components
            (MixtureModel([Uniform(0, 0.5), Uniform(0.5, 1), v], [0.25, 0.25, 0.5]), 0.5, 1),
            (MixtureModel([u, v], [0.3, 0.7]), 0.3, 1),
            (MixtureModel([u, v], [1//5, 4//5]), 1//5, 1),
            # a positive density at the right end of the gap
            (MixtureModel([u, Uniform(2, 5)]), 0.5, 1),
            # a component with zero weight inside the gap
            (MixtureModel([u, Uniform(1, 2), v], [0.5, 0.0, 0.5]), 0.5, 1),
            # nested mixtures whose own supports span the gap
            (MixtureModel([MixtureModel([u, v], [0.75, 0.25]), MixtureModel([u, v], [0.25, 0.75])]), 0.5, 1),
            # a component whose reported support is wider than where its mass lies
            (MixtureModel(ContinuousUnivariateDistribution[truncated(d; upper = 1.5), Uniform(3, 4)]), 0.5, 1),
            # the cdf jumps at the right end of the gap
            (MixtureModel(ContinuousUnivariateDistribution[Uniform(0.25, 1.25), censored(Uniform(0, 4); lower = 2.0)]), 0.5, 1.25),
            # the cdf jumps to `p` at the lower end of the bracket
            (MixtureModel(ContinuousUnivariateDistribution[censored(Normal(); lower = 0.0), Uniform(1, 2)]), 0.25, 0),
            # the same with a rational lower end, at which Roots evaluates the cdf as a float
            (MixtureModel(ContinuousUnivariateDistribution[censored(Uniform(-1//1, 1//1); lower = 1//5), Uniform(1//1, 2//1)]), 3//10, 0.2),
            # the computed cdf reaches 0.5 just before 1
            (MixtureModel([Uniform(-3, 1), Uniform(2, 8)]), 0.5, 1),
            # the computed cdf at 1 is `Float64(1/3) < 1//3`, so it first reaches `1//3` after 2
            (MixtureModel([u, v], [1//3, 2//3]), 1//3, 2),
        ]
            @test quantile(d, p) ≈ x rtol = 8eps()
        end

        dF = MixtureModel([Uniform(0f0, 1f0), Uniform(2f0, 3f0)], Float32[0.5, 0.5])
        @test @inferred(quantile(dF, 0.5f0)) ≈ 1 rtol = 8eps(1f0)
        @test @inferred(median(dF)) ≈ 1 rtol = 8eps(1f0)
        @test quantile(dF, 0.5f0) isa Float32
        # ITP stops at Roots' default limit of evaluations, far short of the precision of `BigFloat`
        dB = MixtureModel([Uniform(big(0), big(1)), Uniform(big(2), big(3))], big.([0.5, 0.5]))
        @test @inferred(quantile(dB, big(0.5))) ≈ 1 rtol = 1e-15
        @test @inferred(median(dB)) ≈ 1 rtol = 1e-15
        # a cdf of `Dual`s at the flat stretch
        dD = MixtureModel([Uniform(Dual(0.0), Dual(1.0)), Uniform(Dual(2.0), Dual(3.0))])
        @test @inferred(quantile(dD, 0.5)) ≈ 1 rtol = 8eps()

        # `p = 0` and `p = 1` give the ends of the bracket, `minimum(d)` and `maximum(d)` here
        for T in (Float64, BigFloat)
            d = MixtureModel([Uniform(T(0), T(1)), Gumbel(T(50), T(1))])
            @test quantile(d, T(0)) == minimum(d) == -Inf
            @test quantile(d, T(1)) == maximum(d) == Inf
        end
        # the computed cdf is 1 well before the end of the support
        d = MixtureModel(ContinuousUnivariateDistribution[Uniform(0, 1), truncated(Normal(), 0, 100)])
        @test quantile(d, 1.0) == maximum(d) == 100

        # elsewhere, the quantiles of the component that holds almost all the mass below them
        d = MixtureModel([Normal(-10, 1), Normal(10, 1)])
        for p in (1e-10, 0.01, 0.1, 0.25, 0.4)
            @test quantile(d, p) ≈ quantile(Normal(-10, 1), 2p)
            @test quantile(d, 1 - p) ≈ quantile(Normal(10, 1), 1 - 2p)
        end
    end
end
