using KernelAbstractions
using Test

module StaticLaunchTests
using KernelAbstractions
using Test
const KA = KernelAbstractions

@test KA.RUNTIME_CODEGEN == (isdefined(KA.GPUCompiler, :RUNTIME_CODEGEN) ? KA.GPUCompiler.RUNTIME_CODEGEN : true)
@test KA.tuning(KA.fold_threshold, nothing) == 64
@test occursin("inferencebarrier", string(only(code_lowered(KA.tuning, Tuple{typeof(KA.fold_threshold), Nothing})))) == KA.RUNTIME_CODEGEN

struct Recorder{T}
    seen::Vector{Any}
end
KA.backend(r::Recorder) = r
KA.narrow_index_type(::Recorder{T}) where {T} = T
function KA.launch_kernel(r::Recorder, mode, nd, ws, space, args::Tuple)
    push!(r.seen, (mode, nd, ws, space, args))
    return nothing
end

# Inference deliberately widens the selector's four singleton results to `Launch`.
# Inspect its constructor expressions as well, so a new mode or index type requires
# updating the explicit dispatcher even if no sampled extent selects it yet.
function mode_constructors(ex)
    ex isa Expr || return Set{Any}()
    modes = Set{Any}()
    if ex.head === :curly
        push!(modes, ex)
    end
    for arg in ex.args
        union!(modes, mode_constructors(arg))
    end
    return modes
end

@testset "static launch dispatch" begin
    source = Meta.parse("begin\n" * read(joinpath(pkgdir(KA), "src", "launch.jl"), String) * "\nend")
    selectors = filter(source.args) do ex
        ex isa Expr && ex.head === :function && startswith(string(ex.args[1]), "select_launch(")
    end
    @test length(selectors) == 1
    constructors = mode_constructors(last(selectors).args[2])
    @test constructors == Set([:(NDLaunch{T}), :(NDLaunch{Int}), :(LinearLaunch{T}), :(LinearLaunch{Int})])
    for T in (Int32, Int)
        modes = (KA.NDLaunch{T}(), KA.NDLaunch{Int}(), KA.LinearLaunch{T}(), KA.LinearLaunch{Int}())
        for N in 0:5, W in (Nothing, NTuple{N, Int})
            tt = Tuple{NTuple{N, Int}, W, Int, NTuple{3, Int}, NTuple{3, Int}, Type{T}}
            result = Core.Compiler.return_type(KA.select_launch, tt)
            @test result <: KA.Launch
        end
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
end
