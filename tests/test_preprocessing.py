import io
import numpy as np
import pytest
from PIL import Image
from backend.preprocessing import read_image, preprocess, channels, quality_warnings
from backend.disease_database import records,samples
def png_bytes(img):
    b=io.BytesIO(); img.save(b,format="PNG"); return b.getvalue()
def test_scaling():
    im=read_image(png_bytes(Image.new("RGB",(300,280),(0,128,255))))
    t=preprocess(im)
    assert t.shape==(1,224,224,3) and t.dtype==np.float32
    assert np.allclose(t[0,0,0],[-1,128/127.5-1,1],atol=1e-6)
    assert channels(im)[0][:,:,1:].max()==0
def test_invalid():
    with pytest.raises(ValueError): read_image(b"not an image")
def test_sample_catalog():
    assert len(records())==38
    assert len({v["crop"] for v in records().values()})==14
    for label in records():
        assert samples(label)
        read_image(samples(label)[0].read_bytes())
def test_quality():
    assert quality_warnings(Image.new("RGB",(100,100),"black"))
