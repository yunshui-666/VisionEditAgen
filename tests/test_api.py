from io import BytesIO
import time

from fastapi.testclient import TestClient
from PIL import Image

from backend.config import Settings
from backend.demo import DEMO_INSTRUCTION, demo_room
from backend.main import create_app


def test_api_endpoints_sse_ownership_and_rollback(tmp_path):
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.post("/api/images/demo").status_code == 401
        session = client.post("/api/session").json()
        assert session["cloud_available"] is False
        assert session["retry_limits"] == {"default_per_task": 4, "max_per_task": 8}
        with BytesIO() as file:
            Image.fromarray(demo_room()).save(file, format="PNG")
            upload = client.post("/api/images/upload", files={"file": ("../room.png", file.getvalue(), "image/png")})
        assert upload.status_code == 201, upload.text
        assert client.get(upload.json()["url"]).headers["content-type"] == "image/png"
        created = client.post("/api/jobs", json={"image_id": upload.json()["image_id"],
                                                 "instruction": DEMO_INSTRUCTION, "provider": "mock"})
        assert created.status_code == 202
        job = created.json()["job_id"]
        base = f"/api/jobs/{job}"
        with client.stream("GET", base + "/events") as stream:
            content = "".join(stream.iter_text())
        assert '"kind": "reflection"' in content
        assert 'event: end' in content
        view = client.get(base).json()
        assert view["status"] == "succeeded"
        versions = client.get(base + "/versions").json()
        bad = next(version for version in versions if version["status"] == "rejected")
        assert client.get(bad["image_url"]).is_success
        assert client.get(bad["overlay_url"]).is_success
        assert client.post(base + "/rollback", json={"version_id": bad["version_id"]}).status_code == 409
        assert client.post(base + "/rollback", json={"version_id": "V0"}).json()["status"] == "restored"
        assert client.get(base + "/report").json()["reflections"]
        assert client.post(base + "/cancel").status_code == 409
        other = TestClient(app)
        other.post("/api/session")
        for url in (base, base + "/events", base + "/report", bad["image_url"], upload.json()["url"]):
            assert other.get(url).status_code == 404
        assert other.post("/api/jobs", json={"image_id": upload.json()["image_id"],
                                           "instruction": DEMO_INSTRUCTION}).status_code == 404


def test_invalid_file_size_origin_and_unconfigured_cloud(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path, max_upload_mb=1))) as client:
        assert client.post("/api/session", headers={"Origin": "https://example.net"}).status_code == 403
        client.post("/api/session")
        assert client.post("/api/images/upload", files={"file": ("test.png", b"bad")}).status_code == 422
        oversized = client.post("/api/images/upload", files={"file": ("test.png", b"a" * 1_100_000)})
        assert oversized.status_code == 413
        demo = client.post("/api/images/demo").json()
        assert client.post("/api/jobs", json={"image_id": demo["image_id"], "instruction": DEMO_INSTRUCTION,
                                               "provider": "wanx"}).status_code == 422


def test_cancel_keeps_latest_accepted_and_stops_updates(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path))) as client:
        client.post("/api/session")
        uploaded = client.post("/api/images/demo").json()
        job = client.post("/api/jobs", json={"image_id": uploaded["image_id"], "instruction": DEMO_INSTRUCTION}).json()
        base = f"/api/jobs/{job['job_id']}"
        assert client.post(base + "/cancel").status_code == 200
        with client.stream("GET", base + "/events") as stream:
            assert '"status":"canceled"' in "".join(stream.iter_text())
        assert client.get(base).json()["status"] == "canceled"
