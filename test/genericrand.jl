using Distributions
using Distributions.FillArrays: Fill
using ForwardDiff: ForwardDiff
using LinearAlgebra
using Random
using Test

module _GenericRandMockArray
    using Random

    struct NoScalarIndexArray{T,N} <: AbstractArray{T,N}
        data::Array{T,N}
    end

    Base.size(A::NoScalarIndexArray) = size(A.data)
    Base.getindex(::NoScalarIndexArray, ::Int...) = error("Scalar indexing is disallowed")
    Base.setindex!(::NoScalarIndexArray, _, ::Int...) = error("Scalar indexing is disallowed")
    Base.similar(::NoScalarIndexArray, ::Type{S}, dims::Dims) where {S} =
        NoScalarIndexArray(Array{S}(undef, dims))
    Base.reshape(A::NoScalarIndexArray, dims::Dims) =
        NoScalarIndexArray(reshape(A.data, dims))
    function Base.map!(f, dest::NoScalarIndexArray, src::NoScalarIndexArray)
        map!(f, dest.data, src.data)
        return dest
    end
    Base.map(f, src::NoScalarIndexArray) = NoScalarIndexArray(map(f, src.data))

    struct MockArrayRNG{R<:AbstractRNG} <: AbstractRNG
        rng::R
    end

    Random.rand(r::MockArrayRNG, ::Type{T}, dims::Dims) where {T} =
        NoScalarIndexArray(rand(r.rng, T, dims))
    Random.randn(r::MockArrayRNG, ::Type{T}, dims::Dims) where {T} =
        NoScalarIndexArray(randn(r.rng, T, dims))
    Random.randexp(r::MockArrayRNG, ::Type{T}, dims::Dims) where {T} =
        NoScalarIndexArray(randexp(r.rng, T, dims))
end

@testset "genericrand.jl" begin
    gmm = UnivariateGMM([0.0, 1.0], [1.0, 2.0], Categorical([0.3, 0.7]))
    dists = [
        # univariate
        Normal(), Normal(0f0, 1f0), Poisson(3.0), gmm,
        # multivariate
        MvNormal(zeros(2), I), Dirichlet(3, 1.0), Multinomial(4, [0.2, 0.8]),
        product_distribution(fill(Normal(), 3)),
        product_distribution(Normal(), Exponential()),
        # matrix-variate
        reshape(MvNormal(zeros(4), I), 2, 2), Wishart(3.0, Matrix(1.0I, 2, 2)), LKJ(3, 1.0),
        # other variate forms
        LKJCholesky(3, 1.0), product_distribution((x=Normal(), y=Poisson())),
    ]

    @testset "multiple samples: $(typeof(d))" for d in dists
        x = rand(d)
        for dims in ((3,), (2, 3), (0,), (0, 2))
            xs = rand(d, dims)
            @test xs isa Array{typeof(x),length(dims)}
            @test size(xs) == dims
        end
    end

    @testset "dimension mismatch: $(typeof(d))" for d in dists
        d isa Distribution{<:ArrayLikeVariate} && !(d isa UnivariateDistribution) || continue
        x = rand(d)
        # one sample
        @test_throws DimensionMismatch rand!(d, similar(x, size(x) .+ 1))
        # multiple samples
        @test_throws DimensionMismatch rand!(d, similar(x, (size(x) .+ 1)..., 2))
        @test_throws DimensionMismatch rand!(d, [similar(x, size(x) .+ 1)], false)
    end

    @testset "dimension mismatch: LKJCholesky" begin
        @test_throws DimensionMismatch rand!(LKJCholesky(3, 1.0), rand(LKJCholesky(2, 1.0)))
    end

    @testset "UnivariateGMM sampler" begin
        @test rand(sampler(gmm)) isa Float64
        @test rand(Xoshiro(1), sampler(gmm), 3) isa Vector{Float64}
    end

    @testset "multiple samples of tuple product distribution" begin
        d = product_distribution(Normal(), Normal(0f0, 1f0))
        @test @inferred(rand(d)) isa Vector{Float64}
        @test @inferred(rand(d, 3)) isa Matrix{Float64}
        @test size(rand(d, 3)) == (2, 3)
    end

    @testset "RNG-allocated container preservation and precision consistency" begin
        NoScalarIndexArray = _GenericRandMockArray.NoScalarIndexArray
        MockArrayRNG = _GenericRandMockArray.MockArrayRNG
        D = ForwardDiff.Dual{Nothing, Float64, 1}

        all_type_ctors = [
            T -> Normal(zero(T), one(T)),
            T -> Exponential(one(T)),
            T -> Gumbel(zero(T), one(T)),
            T -> JohnsonSU(zero(T), one(T), zero(T), one(T)),
            T -> NormalCanon(zero(T), one(T)),
            T -> LogNormal(zero(T), one(T)),
            T -> LogitNormal(zero(T), one(T)),
            T -> Pareto(one(T), one(T)),
            T -> Weibull(T(2), T(3)),
            T -> Rayleigh(T(2)),
            T -> Frechet(T(2), T(3)),
            T -> Levy(T(1), T(2)),
            T -> LogLogistic(one(T), one(T)),
            T -> TriangularDist(T(0), T(3), T(1)),
            T -> SymTriangularDist(T(1), T(2)),
            T -> GeneralizedPareto(T(0), T(2), T(0)),
            T -> GeneralizedPareto(T(0), T(2), T(1)),
            T -> GeneralizedExtremeValue(T(0), T(2), T(0)),
            T -> GeneralizedExtremeValue(T(0), T(2), T(1)),
        ]
        param_rand_ctors = [
            T -> Uniform(zero(T), one(T)),
            T -> Cauchy(T(1), T(2)),
            T -> Logistic(T(1), T(2)),
            T -> Arcsine(T(1), T(3)),
            T -> LogUniform(T(1), T(3)),
            T -> Kumaraswamy(T(2), T(3)),
        ]

        for ctor in all_type_ctors
            for T in (Float64, Float32, Float16, Int, BigFloat, D)
                d = ctor(T)
                expected_eltype = typeof(rand(MersenneTwister(1), d))
                for dims in ((), (0,), (0, 2), (5,), (2, 3))
                    xs = @inferred rand(MersenneTwister(42), d, dims)
                    @test xs isa Array{expected_eltype, length(dims)}
                    @test size(xs) == dims

                    mock = rand(MockArrayRNG(MersenneTwister(42)), d, dims)
                    @test mock isa NoScalarIndexArray{expected_eltype, length(dims)}
                    @test size(mock) == dims
                    @test mock.data == xs
                end
            end
        end

        for ctor in param_rand_ctors
            for T in (Float64, Float32, Float16, Int, BigFloat)
                d = ctor(T)
                expected_eltype = typeof(rand(MersenneTwister(1), d))
                for dims in ((), (0,), (0, 2), (5,), (2, 3))
                    xs = @inferred rand(MersenneTwister(42), d, dims)
                    @test xs isa Array{expected_eltype, length(dims)}
                    @test size(xs) == dims

                    mock = rand(MockArrayRNG(MersenneTwister(42)), d, dims)
                    @test mock isa NoScalarIndexArray{expected_eltype, length(dims)}
                    @test size(mock) == dims
                    @test mock.data == xs
                end
            end
            # ForwardDiff.Dual fallback (Uniform lacks Random.rand!(::AbstractRNG, ::Array{Dual}))
            if ctor !== first(param_rand_ctors)
                d = ctor(D)
                xs = rand(MersenneTwister(42), d, (5,))
                @test xs isa Vector{D}
                @test length(xs) == 5
            end
        end

        # Fill-backed ProductDistribution and Product preserve RNG container for single & multi-sample
        for (pd1, pd2) in (
            (Distributions.ProductDistribution(Fill(Normal(1.0f0, 2.0f0), 4)), product_distribution(Fill(Normal(1.0f0, 2.0f0), 2, 3))),
            (product_distribution(Fill(Exponential(2.0), 4)), product_distribution(Fill(Exponential(2.0), 2, 3))),
            (product_distribution(Fill(Uniform(1.0f0, 3.0f0), 4)), product_distribution(Fill(Uniform(1.0f0, 3.0f0), 2, 3))),
        )
            @test pd2 isa Distributions.FillArrayOfUnivariateDistribution{2}

            ref1 = rand(MersenneTwister(7), pd1)
            mock1 = rand(MockArrayRNG(MersenneTwister(7)), pd1)
            @test mock1 isa NoScalarIndexArray{eltype(ref1), 1}
            @test mock1.data == ref1

            ref_mat = rand(MersenneTwister(7), pd1, 5)
            mock_mat = rand(MockArrayRNG(MersenneTwister(7)), pd1, 5)
            @test mock_mat isa NoScalarIndexArray{eltype(ref_mat), 2}
            @test mock_mat.data == ref_mat
        end

        # ReshapedDistribution preserves RNG container
        rd = reshape(Distributions.ProductDistribution(Fill(Normal(0.0f0, 1.0f0), 6)), 2, 3)
        ref_rd = rand(MersenneTwister(9), rd)
        mock_rd = rand(MockArrayRNG(MersenneTwister(9)), rd)
        @test mock_rd isa NoScalarIndexArray{Float32, 2}
        @test mock_rd.data == ref_rd
    end
end
