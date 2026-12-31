import socket
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.app import app  # noqa: E402

client = TestClient(app)


def ask(url):
    reply = client.post("/api/predict", json={"url": url})
    assert reply.status_code == 200, (url, reply.text)
    return reply.json()


def test_pages():
    assert client.get("/").status_code == 200
    f = client.get("/api/report").json()["facts"]
    assert f["caught"] > 2 * f["base_caught"] and f["false"] < 3


def test_ordinary():
    for url in ("https://www.google.com/", "https://en.wikipedia.org/wiki/Phishing", "https://github.com/scikit-learn/scikit-learn", "https://www.paypal.com/signin",
                "https://kun.uz/", "https://my.gov.uz/uz", "https://www.bbc.com/news/articles/c0k7y2", "jamshidbek-ml.work", "https://www.amazon.com/dp/B08N5WRWNW",
                "https://stackoverflow.com/questions/11227809/why-is-processing-a-sorted-array-faster", "https://click.uz/uz", "https://t.me/durov"):
        assert ask(url)["answer"] != "phishing", url


def test_phishing():
    for url in ("http://allegrolokalnie.pl-2137895823.cfd", "https://mybusinessbtcom.square.site/", "http://paypal.com.secure-login.verify-account.xyz/signin",
                "https://www.hotmail.com-principalbrasil616781552@dsnrl1-455312475075.southamerica-east1.run.app"):
        assert ask(url)["answer"] == "phishing", url


def test_the_address_is_never_opened(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("tried to use the network")
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    ask("http://169.254.169.254/latest/meta-data/")
    ask("http://localhost.example.com:8503/health")


def test_strange_input():
    for url in ("hello world", "....", "<script>alert(1)</script>", "just-text"):
        assert client.post("/api/predict", json={"url": url}).status_code == 422, url
    a = ask("example.com/<img src=x>".replace(" ", "%20") + "a" * 900)
    assert len(a["text"]) == len(a["heat"]) <= 200
    assert client.post("/api/predict", json={"url": "a.com/" + "b" * 3000}).status_code == 422
