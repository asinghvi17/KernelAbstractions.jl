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

function selector_constructors(ex)
    ex isa Expr || return Set{Any}()
    if ex.head === :function
        signature = ex.args[1]
        while signature isa Expr && signature.head === :where
            signature = signature.args[1]
        end
        if signature isa Expr && signature.head === :call && signature.args[1] === :select_launch
            return mode_constructors(ex.args[2])
        end
    end
    modes = Set{Any}()
    for arg in ex.args
        union!(modes, selector_constructors(arg))
    end
    return modes
end

@testset "static launch dispatch" begin
    source = Meta.parse("begin\n" * read(joinpath(pkgdir(KA), "src", "launch.jl"), String) * "\nend")
    constructors = selector_constructors(source)
    @test constructors == Set([:(NDLaunch{T}), :(NDLaunch{Int}), :(LinearLaunch{T}), :(LinearLaunch{Int})])
    for T in (Int32, Int)
        modes = (KA.NDLaunch{T}(), KA.NDLaunch{Int}(), KA.LinearLaunch{T}(), KA.LinearLaunch{Int}())
        for N in 0:5, W in (Nothing, NTuple{N, Int})
            tt = Tuple{NTuple{N, Int}, W, Int, NTuple{3, Int}, NTuple{3, Int}, Type{T}}
            result = Core.Compiler.return_type(KA.select_launch, tt)
            @test result !== Union{} && result <: KA.Launch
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
