using Gridap
using Gridap.CellData: Interpolable
using DelimitedFiles
const scenario, folder = ARGS
scenario == "heat" || error("Unknown case")
nx,ny,L,H,k,T0,A = vec(readdlm(joinpath(folder,"parameters.txt"),Float64))
nx,ny = Int(nx),Int(ny)
model = CartesianDiscreteModel((0.,L,0.,H),(nx,ny))
ref = ReferenceFE(lagrangian,Float64,1)
test = TestFESpace(model,ref;conformity=:H1,dirichlet_tags="boundary")
fixed_temperature(x) = T0
trial = TrialFESpace(test,fixed_temperature)
omega = Triangulation(model)
measure = Measure(omega,6)
exact(x) = A*sin(pi*x[1]/L)*sin(pi*x[2]/H)
source(x) = k*pi^2*(L^(-2)+H^(-2))*exact(x)
a(u,v) = ∫(k*(∇(u)⋅∇(v)))measure
b(v) = ∫(v*source)measure
op = AffineFEOperator(a,b,trial,test)
uh = solve(op)
# Independent field comparison in a high-order quadrature of error.
full_exact(x) = T0 + exact(x)
elevation_sq(x) = exact(x)^2
diff = uh - full_exact
relative = sqrt(sum(∫(diff*diff)measure)/sum(∫(elevation_sq)measure))
source_integral = sum(∫(source)measure)
# Integrated outward conductive heat flux (raw FE trace, not a conservative reconstruction).
boundary = BoundaryTriangulation(model)
boundary_measure = Measure(boundary,4)
normal = get_normal_vector(boundary)
boundary_integral = sum(∫(-k*(∇(uh)⋅normal))boundary_measure)
# Sample physical cell centers, no reliance on FE global dof order.
field = Interpolable(uh)
result = zeros(nx*ny,4)
row=0
for j=1:ny, i=1:nx
    global row += 1
    x = (i-.5)*L/nx
    y = (j-.5)*H/ny
    point = Point(x,y)
    result[row,:] .= (x,y,field(point),source(point))
end
writedlm(joinpath(folder,"result.txt"),result)
open(joinpath(folder,"metadata.txt"),"w") do io
    for (key,value) in ("julia"=>VERSION,"package"=>Base.pkgversion(Gridap),
                        "relative_l2_elevation"=>relative,
                        "source_integral"=>source_integral,
                        "boundary_integral"=>boundary_integral)
        println(io,key,"=",value)
    end
end
