using Lux, ForwardDiff, Optimisers, Random, DelimitedFiles
VERSION == v"1.10.10" || error("Untested Julia runtime")
pkgversion(Lux)==v"1.4.2" || error("Untested Lux runtime")
pkgversion(ForwardDiff)==v"0.10.39" || error("Untested ForwardDiff runtime")
pkgversion(Optimisers)==v"0.4.14" || error("Untested Optimisers runtime")
length(ARGS)==1 || error("Expected one numerical data directory")
dir=ARGS[1]
x=permutedims(readdlm(joinpath(dir,"x.txt"),Float64))
y=permutedims(readdlm(joinpath(dir,"y.txt"),Float64))
h=permutedims(readdlm(joinpath(dir,"held.txt"),Float64))
config=vec(readdlm(joinpath(dir,"config.txt"),Float64))
width,steps,seed=Int.(config[1:3]); lr=config[4]
nin,nout=size(x,1),size(y,1)
rng=MersenneTwister(seed)
first=Lux.Dense(nin=>width,tanh)
second=Lux.Dense(width=>nout,identity)
p1,s1=Lux.setup(rng,first)
p2,s2=Lux.setup(rng,second)
theta=Float64.(vcat(vec(p1.weight),p1.bias,vec(p2.weight),p2.bias))
function predict(theta,features)
    n1=width*nin
    n2=width*nout
    a=(weight=reshape(theta[1:n1],width,nin),bias=theta[n1+1:n1+width])
    j=n1+width
    b=(weight=reshape(theta[j+1:j+n2],nout,width),bias=theta[j+n2+1:end])
    hidden,_=Lux.apply(first,features,a,s1)
    result,_=Lux.apply(second,hidden,b,s2)
    result
end
loss(theta)=sum(abs2,predict(theta,x)-y)/length(y)
initial=loss(theta)
state=Optimisers.setup(Optimisers.Adam(lr),theta)
for step in 1:steps
    global theta,state
    g=ForwardDiff.gradient(loss,theta)
    state,theta=Optimisers.update(state,theta,g)
    all(isfinite,theta) || error("Nonfinite native model parameters")
end
writedlm(joinpath(dir,"train.txt"),permutedims(predict(theta,x)))
writedlm(joinpath(dir,"holdout.txt"),permutedims(predict(theta,h)))
writedlm(joinpath(dir,"parameters.txt"),theta)
writedlm(joinpath(dir,"losses.txt"),[initial,loss(theta)])
