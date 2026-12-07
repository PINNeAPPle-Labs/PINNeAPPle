import pytest
import torch
from pinneapple_neural.architectures.neural_operators.fno import FourierNeuralOperator, FNO2d, FNO3d
from pinneapple_neural.architectures.neural_operators.fno_export import export_onnx, spatial_shape, to_exportable

@pytest.mark.parametrize("cls,shape,kwargs", [
    (FourierNeuralOperator,(9,),{"modes":5}),
    (FNO2d,(8,9),{"modes1":3,"modes2":4}),
    (FNO3d,(6,7,9),{"modes1":2,"modes2":3,"modes3":4}),
])
def test_export(cls,shape,kwargs,tmp_path):
    torch.manual_seed(42)
    model = cls(1,1,width=4,layers=2,projection_hidden=8,padding=1,**kwargs).eval()
    x = torch.randn(2,1,*shape)
    with torch.no_grad():
        assert torch.allclose(model(x).y,to_exportable(model,spatial_shape(model,x))(x).y,atol=1e-5)
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    export_onnx(model,x,tmp_path/"model.onnx")
