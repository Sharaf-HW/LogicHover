"""
LogicHover — Competition Demo Script
Demonstrates document upload + 4 AI actions with streaming output.
IMPORTANT: Backend must be running before executing this script.
Command: python demo.py
"""

import httpx
import asyncio
import time
import json

BASE_URL = "http://localhost:8000"

DEMO_DOCUMENT = """
RTL synthesis converts HDL code into a gate-level netlist using standard cells from a PDK.
Timing closure ensures all signals propagate within one clock period.
Setup violation: data arrives too late at a flip-flop after the setup time window.
Hold violation: data changes too early before the hold time expires.
The critical path is the longest combinational path determining maximum operating frequency.
STA (Static Timing Analysis) verifies timing without simulation.
Clock gating reduces dynamic power by disabling the clock to unused flip-flops.
GDSII is the final layout format sent to the foundry for fabrication.
"""

DEMO_QUERIES = [
    {"selected_text": "setup violation", "action": "explain"},
    {"selected_text": "critical path", "action": "simplify"},
    {"selected_text": "RTL synthesis", "action": "summarize"},
    {"selected_text": "GDSII", "action": "translate"},
]


async def run_demo():
    async with httpx.AsyncClient(timeout=30.0) as client:

        print("=" * 60)
        print("  🚀 LogicHover Demo — Powered by Gemma 4 + LangChain")
        print("=" * 60)

        # Upload demo document
        r = await client.post(
            f"{BASE_URL}/api/upload-document",
            json={"text": DEMO_DOCUMENT}
        )
        if r.status_code != 200:
            print(f"❌ Upload failed: {r.text}")
            return
        data = r.json()
        print(f"\n📄 Document indexed: {data['chunks_indexed']} chunks\n")

        # Run demo queries
        for q in DEMO_QUERIES:
            print(f"{'─' * 60}")
            print(f"🔍 Selected: '{q['selected_text']}' | Action: {q['action'].upper()}")
            print("💡 LogicHover:")

            start = time.time()
            full = ""
            buffer = ""

            async with client.stream("POST", f"{BASE_URL}/api/analyze", json=q) as resp:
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
                                    text = parsed.get("content", "")
                                    print(text, end="", flush=True)
                                    full += text
                            except json.JSONDecodeError:
                                pass

            elapsed = time.time() - start
            print(f"\n⏱️  {elapsed:.2f}s | {len(full)} chars\n")

        print("=" * 60)
        print("  ✅ LogicHover Demo Complete!")
        print("=" * 60)


if __name__ == "__main__":
    asyncio.run(run_demo())
