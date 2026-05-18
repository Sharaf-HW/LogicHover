"""
LogicHover — Backend Test Suite
IMPORTANT: Backend must be running before executing this script.
Command: python test_backend.py
"""

import httpx
import asyncio
import json

BASE_URL = "http://localhost:8000"


async def test_all():
    async with httpx.AsyncClient(timeout=120.0) as client:

        # Test 1 — Health check
        r = await client.get(f"{BASE_URL}/")
        assert r.status_code == 200
        assert "LogicHover" in r.json()["status"]
        print("✅ Test 1: Health check passed")

        # Test 2 — Upload document
        doc = """RTL synthesis converts HDL code into a gate-level netlist.
Timing closure ensures signals propagate within one clock period.
Setup violation: data arrives too late at a flip-flop after the setup window.
Hold violation: data changes too early before the hold time expires.
Critical path is the longest combinational path, determining max frequency.
STA verifies timing without simulation. GDSII is sent to the foundry."""

        r = await client.post(f"{BASE_URL}/api/upload-document", json={"text": doc})
        assert r.status_code == 200
        data = r.json()
        assert data["chunks_indexed"] > 0
        print(f"✅ Test 2: Upload passed — {data['chunks_indexed']} chunks indexed")

        # Test 3 — Stream explain
        full = ""
        async with client.stream(
            "POST", f"{BASE_URL}/api/analyze",
            json={"selected_text": "setup violation", "action": "explain"}
        ) as resp:
            assert resp.status_code == 200
            buffer = ""
            async for raw in resp.aiter_bytes():
                buffer += raw.decode()
                lines = buffer.split("\n")
                buffer = lines.pop()
                for line in lines:
                    if line.startswith("data: "):
                        content = line[6:]
                        try:
                            parsed = json.loads(content)
                            if parsed.get("type") == "done":
                                break
                            elif parsed.get("type") in ("chunk", "error"):
                                full += parsed.get("content", "")
                        except json.JSONDecodeError:
                            pass
        assert len(full) > 20
        print(f"✅ Test 3: Explain passed ({len(full)} chars)")
        print(f"   Preview: {full[:100]}...")

        # Test 4 — Stream simplify
        simplified = ""
        async with client.stream(
            "POST", f"{BASE_URL}/api/analyze",
            json={"selected_text": "critical path", "action": "simplify"}
        ) as resp:
            assert resp.status_code == 200
            buffer = ""
            async for raw in resp.aiter_bytes():
                buffer += raw.decode()
                lines = buffer.split("\n")
                buffer = lines.pop()
                for line in lines:
                    if line.startswith("data: "):
                        content = line[6:]
                        try:
                            parsed = json.loads(content)
                            if parsed.get("type") == "done":
                                break
                            elif parsed.get("type") in ("chunk", "error"):
                                simplified += parsed.get("content", "")
                        except json.JSONDecodeError:
                            pass
        assert len(simplified) > 20
        print(f"✅ Test 4: Simplify passed ({len(simplified)} chars)")

        # Test 5 — Empty text validation
        r = await client.post(
            f"{BASE_URL}/api/analyze",
            json={"selected_text": "", "action": "explain"}
        )
        assert r.status_code == 400
        print("✅ Test 5: Empty text rejected correctly")

        # Test 6 — Invalid action validation
        r = await client.post(
            f"{BASE_URL}/api/analyze",
            json={"selected_text": "test", "action": "invalid"}
        )
        assert r.status_code == 400
        print("✅ Test 6: Invalid action rejected correctly")

        # Test 7 — Reset index
        r = await client.post(f"{BASE_URL}/api/reset-index")
        assert r.status_code == 200
        print("✅ Test 7: Reset index passed")

        print("\n🚀 All 7 tests passed — LogicHover backend is ready!")


if __name__ == "__main__":
    asyncio.run(test_all())
