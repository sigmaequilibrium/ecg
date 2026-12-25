import re
import runpy
import threading
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from conftest import DATA, ROOT

from ecg_analysis import EcgError, fetch
from ecg_analysis.cli import main
from ecg_analysis.sources import PtbXl

BODY = bytes(range(256)) * 40


class Server:
    """A small file server that can misbehave on purpose.

    plan holds what to do with the next requests: "cut" sends half of the reply,
    "no length" leaves out its size, "no range" ignores a Range header, and a
    number is an error code.
    """

    def __init__(self):
        self.files, self.plan, self.requests = {}, [], []
        self.open_requests = self.most_at_once = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                outer.open_requests += 1
                outer.most_at_once = max(outer.most_at_once, outer.open_requests)
                body = outer.answer(self)
                with suppress(ConnectionError):  # the client may hang up early
                    self.wfile.write(body[:-1])
                    threading.Event().wait(0.005)  # here a second request would show
                outer.open_requests -= 1  # with the last byte the client may go on
                with suppress(ConnectionError):
                    self.wfile.write(body[-1:])

            def log_message(self, *_):
                pass

        for port in range(8320, 8330):
            try:
                self.http = ThreadingHTTPServer(("127.0.0.1", port), Handler)
                break
            except OSError:
                continue
        else:
            raise RuntimeError("All ports from 8320 to 8329 are in use.")
        self.url = f"http://127.0.0.1:{port}/"

    def answer(self, request) -> bytes:
        """Send the head of the reply, and return its body."""
        step = self.plan.pop(0) if self.plan else ""
        self.requests.append((request.path, request.headers.get("Range"), dict(request.headers)))
        body = self.files.get(request.path.lstrip("/"))
        if body is None or isinstance(step, int):
            request.send_error(step or 404)
            return b""
        start = int(re.search(r"\d+", request.headers.get("Range", "0"))[0])
        if step == "no range":
            start = 0
        if start >= len(body):
            request.send_error(416)
            return b""
        request.send_response(206 if start else 200)
        if step != "no length":
            request.send_header("Content-Length", str(len(body) - start))
        request.end_headers()
        rest = body[start:]
        return rest[:len(rest) // 2] if step == "cut" else rest

    def ranges(self):
        return [sent for _, sent, _ in self.requests]


@pytest.fixture
def server(monkeypatch):
    server = Server()
    thread = threading.Thread(target=server.http.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(fetch, "WAIT_S", 0)
    yield server
    server.http.shutdown()
    server.http.server_close()
    thread.join()


@pytest.fixture
def path(tmp_path):
    return tmp_path / "new folder" / "a.dat"


class TestDownload:
    @pytest.fixture(autouse=True)
    def one_file(self, server):
        server.files["a.dat"] = BODY

    def get(self, server, path):
        return fetch.download(server.url + "a.dat", path)

    def left(self, path):
        return [file.name for file in path.parent.iterdir()]

    def test_a_file_is_downloaded_once(self, server, path):
        assert self.get(server, path) is True
        assert path.read_bytes() == BODY and self.left(path) == ["a.dat"]
        assert self.get(server, path) is False
        assert len(server.requests) == 1

    def test_it_goes_on_where_the_connection_broke(self, server, path):
        server.plan = ["cut", "cut"]
        assert self.get(server, path) is True
        assert path.read_bytes() == BODY
        assert server.ranges() == [None, "bytes=5120-", "bytes=7680-"]

    def test_a_later_run_goes_on_too(self, server, path):
        server.plan = ["cut"] * fetch.TRIES
        with pytest.raises(EcgError, match="got 9600 bytes instead of 10240. Run the command again to go on."):
            self.get(server, path)
        assert not path.exists() and self.left(path) == ["a.dat.part"]
        assert self.get(server, path) is True
        assert path.read_bytes() == BODY and self.left(path) == ["a.dat"]
        assert server.ranges()[-1] == "bytes=9600-"

    def test_a_server_that_cannot_resume(self, server, path):
        server.plan = ["cut", "no range"]
        assert self.get(server, path) is True
        assert path.read_bytes() == BODY

    @pytest.mark.parametrize("size", (len(BODY), len(BODY) + 5))
    def test_a_part_that_does_not_fit_is_thrown_away(self, server, path, size):
        path.parent.mkdir()
        path.with_name("a.dat.part").write_bytes(b"x" * size)
        assert self.get(server, path) is True
        assert path.read_bytes() == BODY

    def test_a_reply_without_a_size_cannot_be_checked(self, server, path):
        server.plan = ["no length"]
        with pytest.raises(EcgError, match="does not say how long"):
            self.get(server, path)
        assert self.left(path) == [] and len(server.requests) == 1

    def test_a_busy_server_is_asked_again(self, server, path):
        server.plan = [503, 429]
        assert self.get(server, path) is True
        assert len(server.requests) == 3

    def test_a_missing_file_is_not_asked_for_again(self, server, path):
        with pytest.raises(EcgError, match="answered 404"):
            fetch.download(server.url + "b.dat", path)
        assert len(server.requests) == 1

    def test_no_server(self, server, path):
        with pytest.raises(EcgError, match="Could not download http://127.0.0.1:1/a.dat"):
            fetch.download("http://127.0.0.1:1/a.dat", path)

    def test_the_wait_doubles(self, server, path, monkeypatch):
        waits = []
        monkeypatch.setattr(fetch, "WAIT_S", 2.0)
        monkeypatch.setattr(fetch.time, "sleep", waits.append)
        server.plan = [500] * fetch.TRIES
        with pytest.raises(EcgError, match="answered 500"):
            self.get(server, path)
        assert waits == [2, 4, 8]


def test_a_table_for_the_comparison_that_breaks_off_is_not_used(server, monkeypatch):
    """Half a table would compare half of the records, and nobody would notice."""
    server.files["features/unig_features.csv"] = b"ecg_id,QRS_Area_II\n1,1.5\n2,2.5\n" + b"3,0\n" * 1000
    monkeypatch.setattr(fetch, "PTB_XL_PLUS", server.url)
    read_features = runpy.run_path(str(ROOT / "scripts" / "compare_features.py"))["read_features"]
    assert read_features("unig_features.csv", {"2"}, None) == {"2": {"ecg_id": "2", "QRS_Area_II": "2.5"}}
    server.plan = ["cut"]
    with pytest.raises(EcgError, match="The download of unig_features.csv broke off"):
        read_features("unig_features.csv", {"2"}, None)


class TestRecords:
    """The whole command, with record 1 on the local server."""

    @pytest.fixture(autouse=True)
    def physionet(self, server, monkeypatch):
        for part in ("ptb-xl", "ptb-xl-plus"):
            for path in (DATA / part).rglob("*"):
                if path.is_file():
                    server.files[path.relative_to(DATA).as_posix()] = path.read_bytes()
        monkeypatch.setattr(fetch, "PTB_XL", server.url + "ptb-xl/")
        monkeypatch.setattr(fetch, "PTB_XL_PLUS", server.url + "ptb-xl-plus/")

    def test_everything_that_the_analysis_needs(self, server, tmp_path, capsys):
        assert main(["fetch", "--records", "1", "--out", str(tmp_path)]) == 0
        assert "1 of 1: record 1, 15 files" in capsys.readouterr().out
        for name, body in server.files.items():
            assert (tmp_path / name).read_bytes() == body
        for per_lead in (False, True):
            source = PtbXl(tmp_path / "ptb-xl", tmp_path / "ptb-xl-plus", per_lead=per_lead)
            assert len(source.read(source.records[0]).lead) == 132
        assert len(server.requests) == 16 and server.most_at_once == 1

    def test_a_second_run_asks_for_nothing(self, server, tmp_path, capsys):
        fetch.fetch(tmp_path, ["1"])
        server.requests.clear()
        assert fetch.fetch(tmp_path, ["1"]) == []
        assert not server.requests and "already there" in capsys.readouterr().out

    def test_a_record_that_fails_is_reported_and_the_rest_goes_on(self, server, tmp_path, capsys):
        table = server.files["ptb-xl/ptbxl_database.csv"].decode()
        header, row = table.splitlines()
        second = row.replace("1,15709.0", "2,2.0", 1).replace("00001", "00002")
        server.files["ptb-xl/ptbxl_database.csv"] = "\n".join([header, second, row, ""]).encode()
        assert main(["fetch", "--records", "1-5", "--out", str(tmp_path)]) == 1
        out = capsys.readouterr().out
        assert "1 of 2: record 2 failed. The server answered 404" in out
        assert "2 of 2: record 1, 15 files" in out
        assert "Records that failed: 2." in out

    def test_a_table_cannot_send_files_to_another_folder(self, server, tmp_path):
        table = server.files["ptb-xl/ptbxl_database.csv"]
        server.files["ptb-xl/ptbxl_database.csv"] = table.replace(b"records500/00000/00001_hr", b"../../other")
        for kind in ("hea", "dat"):
            server.files[f"ptb-xl/../../other.{kind}"] = BODY
        assert fetch.fetch(tmp_path / "raw", ["1"]) == []
        assert [path.name for path in tmp_path.iterdir()] == ["raw"]
        assert (tmp_path / "raw/ptb-xl/records500/00000/00001_hr.dat").is_file()

    def test_nothing_about_the_user_is_sent(self, server, tmp_path):
        fetch.fetch(tmp_path, ["1"])
        for _, _, headers in server.requests:
            assert set(headers) == {"Accept-Encoding", "Host", "User-Agent", "Connection"}
            assert re.fullmatch(r"Python-urllib/3\.\d+", headers["User-Agent"])
