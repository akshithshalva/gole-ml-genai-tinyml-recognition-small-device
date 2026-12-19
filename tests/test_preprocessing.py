from PIL import Image, ImageDraw
from src.preprocessing import preprocess_path
def test_preprocess_output_shape(tmp_path):
    p=tmp_path/"sample.png"
    im=Image.new("L",(300,80),"white")
    ImageDraw.Draw(im).rectangle((30,20,250,60),fill="black")
    im.save(p)
    x=preprocess_path(p)
    assert x.shape==(64,512,1)
    assert x.dtype.name=="float32"
    assert x.min()>=0 and x.max()<=1
