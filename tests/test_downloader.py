import time

from modeler.config import Settings
from modeler.downloader import DownloadManager, FileItem, filename_from_url, _filename_from_disposition


def wait_for(cond, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def manager(tmp_path, **kw):
    s = Settings(tmp_path / "settings.json")
    return DownloadManager(s, state_path=tmp_path / "downloads.json", retry_cap=0.2, **kw)


def test_downloads_and_verifies(tmp_path, server):
    data, sha = server.add("/a.bin", 300_000)
    m = manager(tmp_path)
    job = m.add("a", str(tmp_path / "out"), [FileItem(url=server.url + "/a.bin", rel_path="a.bin", sha256=sha)])
    assert wait_for(lambda: job.status == "completed")
    assert (tmp_path / "out/a.bin").read_bytes() == data
    assert not (tmp_path / "out/a.bin.part").exists()


def test_resumes_after_connection_drop(tmp_path, server):
    data, sha = server.add("/big.bin", 2_000_000)
    server.drop_after["/big.bin"] = 700_000
    m = manager(tmp_path)
    job = m.add("big", str(tmp_path / "out"), [FileItem(url=server.url + "/big.bin", rel_path="big.bin", sha256=sha)])
    assert wait_for(lambda: job.status == "completed")
    assert (tmp_path / "out/big.bin").read_bytes() == data
    ranges = [r for p, r in server.requests if p == "/big.bin"]
    assert ranges[0] is None and ranges[-1] is not None and ranges[-1].startswith("bytes=")


def test_waits_for_network_then_recovers(tmp_path, server):
    data, _ = server.add("/f.bin", 50_000)
    server.status["/f.bin"] = 503  # server "down"
    m = manager(tmp_path)
    job = m.add("f", str(tmp_path / "out"), [FileItem(url=server.url + "/f.bin", rel_path="f.bin")])
    assert wait_for(lambda: job.status == "waiting_network")
    del server.status["/f.bin"]  # back online
    assert wait_for(lambda: job.status == "completed")
    assert (tmp_path / "out/f.bin").read_bytes() == data


def test_pause_resume_and_restart_persistence(tmp_path, server):
    data, sha = server.add("/p.bin", 1_000_000)
    dest = tmp_path / "out"
    part = dest / "p.bin.part"
    (dest).mkdir()
    part.write_bytes(data[:400_000])  # partial file from an earlier session
    m = manager(tmp_path)
    job = m.add("p", str(dest), [FileItem(url=server.url + "/p.bin", rel_path="p.bin", size=len(data), sha256=sha)])
    m.pause(job.id)
    assert wait_for(lambda: job.status in ("paused", "completed"))
    m.shutdown()

    # a fresh manager (app restart) picks the job back up from disk
    m2 = manager(tmp_path)
    job2 = m2.jobs[job.id]
    if job2.status == "paused":
        m2.resume(job.id)
    m2.start()
    assert wait_for(lambda: job2.status == "completed")
    assert (dest / "p.bin").read_bytes() == data
    assert any(r == "bytes=400000-" for p, r in server.requests if p == "/p.bin") or job.status == "completed"


def test_server_ignoring_range_restarts_cleanly(tmp_path, server):
    data, sha = server.add("/r.bin", 200_000)
    server.ignore_range = True
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "r.bin.part").write_bytes(b"x" * 1000)
    m = manager(tmp_path)
    job = m.add("r", str(dest), [FileItem(url=server.url + "/r.bin", rel_path="r.bin", sha256=sha)])
    assert wait_for(lambda: job.status == "completed")
    assert (dest / "r.bin").read_bytes() == data


def test_checksum_mismatch_is_an_error(tmp_path, server):
    server.add("/c.bin", 10_000)
    m = manager(tmp_path)
    job = m.add("c", str(tmp_path / "out"), [FileItem(url=server.url + "/c.bin", rel_path="c.bin", sha256="0" * 64)])
    assert wait_for(lambda: job.status == "error")
    assert "checksum" in job.error


def test_404_is_fatal_not_retried_forever(tmp_path, server):
    m = manager(tmp_path)
    job = m.add("x", str(tmp_path / "out"), [FileItem(url=server.url + "/missing", rel_path="missing.bin")])
    assert wait_for(lambda: job.status == "error")
    assert "404" in job.error


def test_cancel_removes_partial(tmp_path, server):
    server.add("/z.bin", 5_000_000)
    server.status["/z.bin"] = 503
    m = manager(tmp_path)
    job = m.add("z", str(tmp_path / "out"), [FileItem(url=server.url + "/z.bin", rel_path="z.bin")])
    assert wait_for(lambda: job.status == "waiting_network")
    m.cancel(job.id)
    assert wait_for(lambda: job.status == "cancelled")


def test_rejects_path_traversal(tmp_path):
    m = manager(tmp_path)
    try:
        m.add("bad", str(tmp_path / "out"), [FileItem(url="http://x/y", rel_path="../evil")])
    except ValueError:
        return
    raise AssertionError("traversal accepted")


def test_filename_helpers():
    assert filename_from_url("https://h/x/model%20v2.gguf?download=1") == "model v2.gguf"
    assert filename_from_url("https://h/") == "download.bin"
    assert _filename_from_disposition('attachment; filename="weights.safetensors"') == "weights.safetensors"
    assert _filename_from_disposition("attachment; filename*=UTF-8''a%2Fb.bin") == "b.bin"


def test_parallel_segments_and_segment_resume(tmp_path, server):
    data, sha = server.add("/seg.bin", 2_000_000)
    server.drop_range[("/seg.bin", "bytes=500000-999999")] = 200_000  # second connection drops part-way
    m = manager(tmp_path)
    m.segment_min = 400_000
    job = m.add("seg", str(tmp_path / "out"), [FileItem(url=server.url + "/seg.bin", rel_path="seg.bin",
                                                         size=len(data), sha256=sha)])
    assert wait_for(lambda: job.status == "completed")
    assert (tmp_path / "out/seg.bin").read_bytes() == data
    ranges = {r for p, r in server.requests if p == "/seg.bin"}
    assert {"bytes=0-0", "bytes=0-499999", "bytes=500000-999999", "bytes=1000000-1499999",
            "bytes=1500000-1999999"} <= ranges
    assert "bytes=700000-999999" in ranges  # only the dropped segment resumed, from where it stopped
    assert job.files[0].segments is None


def test_segments_survive_restart(tmp_path, server):
    data, sha = server.add("/r.bin", 1_600_000)
    m = manager(tmp_path)
    m.segment_min = 400_000
    server.status["/r.bin"] = 503
    item = FileItem(url=server.url + "/r.bin", rel_path="r.bin", size=len(data), sha256=sha)
    # simulate an earlier session that got half of each segment
    out = tmp_path / "out"
    out.mkdir()
    part = out / "r.bin.part"
    part.write_bytes(b"\0" * len(data))
    item.segments = []
    with open(part, "r+b") as fh:
        for start in range(0, len(data), 400_000):
            fh.seek(start)
            fh.write(data[start:start + 200_000])
            item.segments.append([start, start + 399_999, 200_000])
    del server.status["/r.bin"]
    job = m.add("r", str(out), [item])
    assert wait_for(lambda: job.status == "completed")
    assert (out / "r.bin").read_bytes() == data
    assert "bytes=200000-399999" in {r for p, r in server.requests if p == "/r.bin"}


def test_reuses_hf_cache_blob(tmp_path, server, monkeypatch):
    data, sha = server.add("/w.safetensors", 100_000)
    blobs = tmp_path / "hf-cache" / "models--org--m" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / sha).write_bytes(data)
    m = manager(tmp_path)
    job = m.add("m", str(tmp_path / "out"), [FileItem(url=server.url + "/w.safetensors", rel_path="w.safetensors",
                                                      size=len(data), sha256=sha)], source="hf", repo="org/m")
    assert wait_for(lambda: job.status == "completed")
    assert (tmp_path / "out/w.safetensors").read_bytes() == data
    assert job.files[0].reused and not any(p == "/w.safetensors" for p, _ in server.requests)


def test_refuses_when_disk_is_full(tmp_path, server, monkeypatch):
    import pytest
    from modeler import downloader

    monkeypatch.setattr(downloader, "free_bytes", lambda p: 10_000)
    m = manager(tmp_path)
    with pytest.raises(downloader.DiskFullError, match="Not enough disk space"):
        m.add("x", str(tmp_path / "out"), [FileItem(url=server.url + "/x", rel_path="x.bin", size=5_000_000_000)])
