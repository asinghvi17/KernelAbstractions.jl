using KernelAbstractions
using Test

module StaticLaunchTests
using KernelAbstractions
using Test
const KA = KernelAbstractions

@testset "runtime code generation policy" begin
    @test KA.RUNTIME_CODEGEN == (isdefined(KA.GPUCompiler, :RUNTIME_CODEGEN) ? KA.GPUCompiler.RUNTIME_CODEGEN : true)
    @test KA.tuning(KA.fold_threshold, nothing) == 64
    ir = only(code_lowered(KA.tuning, Tuple{typeof(KA.fold_threshold), Nothing}))
    @test occursin("inferencebarrier", string(ir)) == KA.RUNTIME_CODEGEN
    @test KA.RUNTIME_CODEGEN || !KA.precompiled_launch[]
end

struct Recorder{T}
    seen::Vector{Any}
end
KA.backend(r::Recorder) = r
KA.narrow_index_type(::Recorder{T}) where {T} = T
function KA.launch_kernel(r::Recorder, mode, nd, ws, space, args::Tuple)
    push!(r.seen, (mode, nd, ws, space, args))
    return nothing
end

@testset "static launch dispatch" begin
    for T in (Int32, Int)
        modes = (KA.NDLaunch{T}(), KA.NDLaunch{Int}(), KA.LinearLaunch{T}(), KA.LinearLaunch{Int}())
        r = Recorder{T}(Any[])
        for mode in modes
            @test KA.launch_static(r, mode, :nd, :ws, :space, (1, 2)) === nothing
            @test pop!(r.seen) === (mode, :nd, :ws, :space, (1, 2))
        end
        for mode in (nothing, KA.NDLaunch{Int16}(), KA.LinearLaunch{Int16}())
            @test_throws ArgumentError KA.launch_static(r, mode, :nd, :ws, :space, ())
            @test isempty(r.seen)
        end
    end
end

@testset "selected launch dispatch" begin
    max_dims = (1024, 1024, 64)
    max_groups = (typemax(Int), 65535, 65535)
    r = Recorder{Int32}(Any[])
    cases = (
        ((32,), (32,), KA.NDLaunch{Int32}()),
        ((Int(typemax(Int32)) + 1,), (1,), KA.NDLaunch{Int}()),
        ((2, 3, 4, 5), (1, 1, 1, 5), KA.LinearLaunch{Int32}()),
        ((65536, 65536, 2), (256,), KA.LinearLaunch{Int}()),
    )
    for (extent, groupsize, expected) in cases
        mode = KA.select_launch(extent, groupsize, 1024, max_dims, max_groups)
        @test mode === expected
        @test KA.launch_static(r, mode, extent, groupsize, :space, (1, 2)) === nothing
        @test pop!(r.seen) === (expected, extent, groupsize, :space, (1, 2))
    end
end
end
