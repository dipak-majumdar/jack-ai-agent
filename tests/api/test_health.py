async def test_health(client):
    r = await client.get("/api/v1/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


async def test_ready(client):
    r = await client.get("/api/v1/health/ready")
    assert r.status_code == 200 and r.json()["database"] == "up"
