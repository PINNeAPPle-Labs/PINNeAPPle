# Fixed numeric-data adapter. Arguments are a case selector and temporary path.
using DelimitedFiles
const case, folder = ARGS
const pars = vec(readdlm(joinpath(folder, "parameters.txt"), Float64))
function save(result, metadata)
    writedlm(joinpath(folder, "result.txt"), result)
    open(joinpath(folder, "metadata.txt"), "w") do io
        for (key, val) in metadata
            println(io, key, "=", val)
        end
    end
end
if case == "shear"
    using WaterLily
    function shear()
        n, re, t = pars
        n = Int(n)
        # WaterLily solves in unit-voxel coordinates; length scale is n.
        init(i, x) = i == 1 ? sin(2π*x[2]/n) : zero(eltype(x))
        sim = Simulation((n,n), (0.,0.), n; U=1., ν=n/re,
                         perdir=(1,2), u0=init, T=Float64)
        sim_step!(sim, t; remeasure=false, max_steps=100000)
        u = sim.flow.u
        result = zeros(n*n, 5)
        row = 0
        for j in 2:n+1, i in 2:n+1
            row += 1
            x,y = WaterLily.loc(0, CartesianIndex(i,j), Float64) ./ n
            result[row,:] .= (x,y,(u[i,j,1]+u[i+1,j,1])/2,
                (u[i,j,2]+u[i,j+1,2])/2,
                n*(u[i+1,j,1]-u[i,j,1]+u[i,j+1,2]-u[i,j,2]))
        end
        save(result, ("julia"=>VERSION,"package"=>Base.pkgversion(WaterLily),
                      "time"=>sim_time(sim)))
    end
    shear()
elseif case == "thermal"
    using NetworkDynamics
    using OrdinaryDiffEqTsit5
    using SciMLBase
    function thermal()
        nodes = readdlm(joinpath(folder, "nodes.txt"), Float64)
        edges = readdlm(joinpath(folder, "edges.txt"), Float64)
        tf,np = pars
        function vertex(i)
            capacity = nodes[i,1]
            function rate!(dv, v, esum, p, t)
                dv[1] = esum[1]/capacity
                nothing
            end
            VertexModel(; f=rate!, g=1, sym=[:T], insym=[:q], vidx=i)
        end
        function edge(i)
            src,dst = Int.(edges[i,1:2])
            conductance = edges[i,3]
            function flow!(ydst, vsrc, vdst, p, t)
                ydst[1] = conductance*(vsrc[1]-vdst[1])
                nothing
            end
            EdgeModel(; g=AntiSymmetric(flow!), insym=:T, outsym=:q,
                      src, dst)
        end
        net = Network([vertex(i) for i in axes(nodes,1)],
                      [edge(i) for i in axes(edges,1)])
        times = range(0.,tf;length=Int(np))
        problem = ODEProblem(net, nodes[:,2], (0.,tf), Float64[])
        sol = solve(problem, Tsit5(); saveat=times, reltol=1e-9, abstol=1e-10,
                    maxiters=1000000)
        SciMLBase.successful_retcode(sol) || error("thermal solve: $(sol.retcode)")
        save(hcat(sol.t, permutedims(Array(sol))),
             ("julia"=>VERSION, "package"=>Base.pkgversion(NetworkDynamics),
              "integrator"=>Base.pkgversion(OrdinaryDiffEqTsit5),
              "retcode"=>sol.retcode))
    end
    thermal()
else
    error("Unknown case")
end
