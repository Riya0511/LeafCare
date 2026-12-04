from streamlit.testing.v1 import AppTest
from pathlib import Path
def test_routes_and_demo():
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=35).run()
    assert not at.exception
    for page in ["Disease Encyclopedia","How AI Works","Model Performance","Diagnosis History","About the Project","Scan a Leaf"]:
        at.radio[0].set_value(page).run(); assert not at.exception
    at.radio[1].set_value("Try sample").run(); assert not at.exception
    next(x for x in at.button if x.label=="Initiate AI Diagnosis").click().run()
    assert not at.exception
    assert at.session_state.result["mode"] in ("demo","real")
    assert at.session_state.result["tensor"].shape==(1,224,224,3)
    next(x for x in at.button if x.label=="Reset laboratory").click().run()
    assert not at.exception and at.session_state.result is None
