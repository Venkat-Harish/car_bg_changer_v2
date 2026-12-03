"""[hosted] privacy hooks: uploads are the plain plate-masked frames (no people blur since Dec 2026), the redact
seam kept for a future face blur, the plate gate, cache retention. Fake HTTP session: no model, no network."""

import base64
import os
import time

import numpy as np

import change_background as cb
import hosted.pipeline as hp
from hosted.fal import FalClient, encode_image
from test_hosted_fal import FakeSession
from test_hosted_pipeline import SETTINGS


def noise(h=80, w=120, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


def sent_bytes(session) -> bytes:
    url = session.posts[-1][1]["image_url"]
    return base64.b64decode(url.split(",", 1)[1])


def test_upload_is_the_plain_frame(tmp_path):
    img = noise(200, 300)
    keep = img.copy()
    s = FakeSession({"ok": 1})
    c = FalClient("k", cache_dir=tmp_path, session=s, poll_s=0)
    assert c.redact is None
    c.run("fal-ai/sam-3/image", {"prompt": "car"}, images={"image_url": img})
    assert np.array_equal(img, keep)  # the caller's photo is untouched
    assert sent_bytes(s) == encode_image(img)[0]  # exactly the frame as encoded, nothing redacted


def test_redact_hook_still_applies_to_every_frame(tmp_path):
    """The seam a face blur will use: called on each frame of a list (VGGT) and on a single image."""
    seen = []
    red = lambda im: seen.append(im.shape) or im  # noqa: E731
    c = FalClient("k", cache_dir=tmp_path, session=FakeSession({"ok": 1}), poll_s=0, redact=red)
    c.run("fal-ai/vggt-1b", {}, images={"image_urls": [noise(seed=1), noise(seed=2)]}, cost=0.002)
    c.run("fal-ai/sam-3/image", {"prompt": "car"}, images={"image_url": noise(seed=3)})
    assert len(seen) == 3


def test_hosted_run_uploads_without_a_redactor(tmp_path, monkeypatch):
    """No people detection on the hosted path: the client HostedRun builds has no redact step."""
    monkeypatch.setenv("FAL_KEY", "k")
    hr = hp.HostedRun({**SETTINGS, "keep_cache_days": 0}, tmp_path / "out", tmp_path / "cache", tmp_path / ".env",
                      ("m", 1, 1), 1)
    assert isinstance(hr.client, FalClient) and hr.client.redact is None


def test_prune_cache_removes_only_old_files(tmp_path):
    c = FalClient("k", cache_dir=tmp_path)
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text("{}")
    new.write_text("{}")
    t = time.time()
    os.utime(old, (t - 40 * 86400, t - 40 * 86400))
    assert c.prune_cache(0) == 0 and old.exists()  # 0 = keep forever
    assert c.prune_cache(30, now=t) == 1
    assert not old.exists() and new.exists()


def test_plate_gate(tmp_path):
    on = dict(cb.HOSTED_DEFAULTS)
    assert not cb.plates_masked(tmp_path, on)
    (tmp_path / "detections.csv").write_text("file\n", encoding="utf-8")
    assert cb.plates_masked(tmp_path, on)
    assert cb.plates_masked(tmp_path / "nowhere", {**on, "require_masked_plates": False})
