from backend import history
def test_history_and_pdf(tmp_path):
    path=tmp_path/"test.db"
    id=history.save("owner1","Tomato","Early blight",.72,"Uncertain","Sample test metadata",path)
    assert len(history.read("owner1",path))==1 and history.read("owner2",path)==[]
    assert history.report_pdf(history.read("owner1",path)[0]).startswith(b"%PDF")
    history.delete("owner2",id,path); assert len(history.read("owner1",path))==1
    history.delete("owner1",id,path); assert history.read("owner1",path)==[]
