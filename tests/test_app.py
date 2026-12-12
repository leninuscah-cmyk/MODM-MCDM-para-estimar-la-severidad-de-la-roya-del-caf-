import os
from cafemmf.cli import main as cli_main
from cafemmf.webapp import create_app


def test_cli_demo(tmp_path):
    cli_main(["demo", "--out", str(tmp_path), "--seed", "1"])
    files = sorted(os.listdir(tmp_path))
    assert len(files) == 10 and files[0].endswith(".png")


def test_web_diagnosis_baseline():
    c = create_app().test_client()
    assert c.get("/").status_code == 200
    r = c.post("/", data={"config": "Línea base", "domain": "target", "level": "2", "seed": "3",
                          "parcel": "P-01", "lat": "-5.7", "lon": "-78.8"})
    html = r.data.decode()
    assert r.status_code == 200 and "Registro georreferenciado" in html and "F4 · recomendación" in html
