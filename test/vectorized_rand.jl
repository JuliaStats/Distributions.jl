module VectorizedRandTest

using Distributions
using Random
using Test

# Array wrapper that forbids scalar indexing, modeling device/traced arrays.
struct NoScalarIndexArray{T,N} <: AbstractArray{T,N}
    data::Array{T,N}
end

Base.size(A::NoScalarIndexArray) = size(A.data)
Base.getindex(::NoScalarIndexArray, ::Int...) = error("Scalar indexing is disallowed")
Base.setindex!(::NoScalarIndexArray, _, ::Int...) = error("Scalar indexing is disallowed")
Base.similar(::NoScalarIndexArray, ::Type{S}, dims::Dims) where {S} =
    NoScalarIndexArray(Array{S}(undef, dims))

function Base.map!(f, dest::NoScalarIndexArray, src::NoScalarIndexArray)
    map!(f, dest.data, src.data)
    return dest
end

struct MockArrayRNG{R<:AbstractRNG} <: AbstractRNG
    rng::R
end

function Random.rand!(r::MockArrayRNG, A::NoScalarIndexArray)
    rand!(r.rng, A.data)
    return A
end
function Random.randn!(r::MockArrayRNG, A::NoScalarIndexArray)
    randn!(r.rng, A.data)
    return A
end
function Random.randexp!(r::MockArrayRNG, A::NoScalarIndexArray)
    randexp!(r.rng, A.data)
    return A
end

@testset "Vectorized rand!" begin
    dists = [
        Weibull(2.0, 1.5),
        Rayleigh(2.0),
        Frechet(3.5, 1.5),
        Levy(1.0, 0.5),
        Cauchy(1.0, 0.5),
        Logistic(1.5, 0.7),
        Arcsine(1.0, 4.0),
        LogUniform(1.0, 5.0),
        Kumaraswamy(2.0, 3.0),
        TriangularDist(1.0, 5.0, 2.0),
        TriangularDist(1.0, 5.0, 1.0),
        TriangularDist(1.0, 5.0, 5.0),
        SymTriangularDist(2.0, 1.5),
        GeneralizedPareto(1.0, 2.0, 0.0),
        GeneralizedPareto(1.0, 2.0, 0.2),
        GeneralizedExtremeValue(1.0, 2.0, 0.0),
        GeneralizedExtremeValue(1.0, 2.0, 0.2),
    ]

    @testset "$(d)" for d in dists
        for T in (Float64, Float32)
            ref = rand!(MersenneTwister(42), d, zeros(T, 8))
            buf = NoScalarIndexArray(zeros(T, 8))
            @test rand!(MockArrayRNG(MersenneTwister(42)), d, buf) === buf
            @test buf.data ≈ ref
            @test all(x -> minimum(d) <= x <= maximum(d), buf.data)

            ref_mat = rand!(MersenneTwister(42), d, zeros(T, 3, 4))
            buf_mat = NoScalarIndexArray(zeros(T, 3, 4))
            @test rand!(MockArrayRNG(MersenneTwister(42)), d, buf_mat) === buf_mat
            @test buf_mat.data ≈ ref_mat
        end

        # Non-real arrays must not silently produce complex samples
        @test_throws MethodError rand!(MersenneTwister(42), d, zeros(ComplexF64, 4))
        # Integer buffers must not silently be filled with raw integer bit patterns
        @test_throws Exception rand!(MersenneTwister(42), d, zeros(Int, 4))
    end
end

end # module VectorizedRandTest
