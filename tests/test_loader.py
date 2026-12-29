import json
import numpy as np
import pytest
from data_pipeline.loader import TokenStream

def test_shard_boundary_and_exhaustion(tmp_path):
    for i in range(2):
        np.arange(i*5,i*5+5,dtype="<u2").tofile(tmp_path/f"{i}.bin")
    m=tmp_path/"manifest.json"
    m.write_text(json.dumps({"train":[{"file":f"{i}.bin","tokens":5} for i in range(2)],"val":{"code":[{"file":"0.bin","tokens":5}]}}))
    s=TokenStream(m,"train")
    x,y=s.batch(1,6)
    assert x.tolist()==[[0,1,2,3,4,5]]
    assert y.tolist()==[[1,2,3,4,5,6]]
    assert s.cursor==6
    with pytest.raises(EOFError): s.batch(1,4)
    assert TokenStream(m,"val","code").ends[-1]==5
