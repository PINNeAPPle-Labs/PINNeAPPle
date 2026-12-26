# Native fixed numerical adapter: no evaluated input strings or external code.
using Lux, Random, LinearAlgebra, DelimitedFiles
VERSION == v"1.10.10" || error("Untested Julia runtime")
pkgversion(Lux) == v"1.4.2" || error("Untested Lux runtime")
length(ARGS)==1 || error("Expected temporary numeric data directory")
dir=ARGS[1]
x=readdlm(joinpath(dir,"train_x.txt"),Float64)
y=readdlm(joinpath(dir,"train_y.txt"),Float64)
h=readdlm(joinpath(dir,"holdout_x.txt"),Float64)
features=size(x,2)
outputs=size(y,2)
design=hcat(x,ones(size(x,1)))
rank(design)==size(design,2) || error("Rank deficient affine model")
coef=design\y
layer=Lux.Dense(features=>outputs,identity)
_, state=Lux.setup(MersenneTwister(0),layer)
params=(weight=Matrix(transpose(coef[1:features,:])),bias=vec(coef[end,:]))
train_prediction,_=Lux.apply(layer,permutedims(x),params,state)
holdout_prediction,_=Lux.apply(layer,permutedims(h),params,state)
writedlm(joinpath(dir,"train_prediction.txt"),permutedims(train_prediction))
writedlm(joinpath(dir,"holdout_prediction.txt"),permutedims(holdout_prediction))
writedlm(joinpath(dir,"coef.txt"),coef)
