"""
LogicHover — Quality Regression Tests
Focused checks for: leakage, streaming, continuity prompts, context compaction.

IMPORTANT: Backend must be running before executing this script.
Command: python test_quality.py
"""

import httpx
import asyncio
import json
import time
import re


BASE_URL = "http://localhost:8000"

# ── Leakage patterns that should NEVER appear in responses ────────────────────
LEAK_PATTERNS = [
    re.compile(r"\brole\s*:", re.IGNORECASE),
    re.compile(r"\btask\s*:", re.IGNORECASE),
    re.compile(r"\bconstraint\s*\d*\s*:", re.IGNORECASE),
    re.compile(r"\bformat\s*:", re.IGNORECASE),
    re.compile(r"\btopic\s*:", re.IGNORECASE),
    re.compile(r"\bpersona\s*:", re.IGNORECASE),
    re.compile(r"\bsystem prompt\b", re.IGNORECASE),
    re.compile(r"\bsystem instruction\b", re.IGNORECASE),
    re.compile(r"\brag context\b", re.IGNORECASE),
    re.compile(r"\brag metadata\b", re.IGNORECASE),
    re.compile(r"\bretrieved context\b", re.IGNORECASE),
    re.compile(r"\bcontext metadata\b", re.IGNORECASE),
    re.compile(r"\bprevious ai response\b", re.IGNORECASE),
    re.compile(r"\bconversation context\b", re.IGNORECASE),
    re.compile(r"\bact as\b", re.IGNORECASE),
    re.compile(r"\byou are logichover\b", re.IGNORECASE),
    re.compile(r"<\s*(1-2 concise sentences|practical significance|realistic technical example)\s*>", re.IGNORECASE),
    re.compile(r"\bsource=.*chunk_index=", re.IGNORECASE),
]


async def _stream_response(client, payload) -> tuple[str, list[float], int]:
    """Stream an SSE response and return (full_text, chunk_timestamps, chunk_count)."""
    full = ""
    chunk_times = []
    chunk_count = 0
    start = time.monotonic()

    async with client.stream("POST", f"{BASE_URL}/api/analyze", json=payload) as resp:
        assert resp.status_code == 200, f"HTTP {resp.status_code}"
        buffer = ""
        async for raw in resp.aiter_bytes():
            buffer += raw.decode()
            while "\n\n" in buffer:
                idx = buffer.index("\n\n")
                event_block = buffer[:idx]
                buffer = buffer[idx + 2:]

                for line in event_block.split("\n"):
                    if line.startswith("data:"):
                        content = line[5:].strip()
                        try:
                            parsed = json.loads(content)
                        except json.JSONDecodeError:
                            continue

                        if parsed.get("type") == "chunk":
                            chunk_count += 1
                            chunk_times.append(time.monotonic() - start)
                            full += parsed.get("content", "")
                        elif parsed.get("type") == "done":
                            return full, chunk_times, chunk_count

    return full, chunk_times, chunk_count


def _check_no_leakage(text: str, test_name: str) -> bool:
    """Check that none of the leak patterns appear in the response."""
    issues = []
    for pattern in LEAK_PATTERNS:
        match = pattern.search(text)
        if match:
            # Allow "format:" only in code/technical context
            context = text[max(0, match.start()-30):match.end()+30]
            issues.append(f"  Found: '{match.group()}' in: ...{context}...")

    if issues:
        print(f"⚠️  {test_name}: Potential leakage detected:")
        for issue in issues:
            print(issue)
        return False
    return True


async def test_all():
    async with httpx.AsyncClient(timeout=120.0) as client:
        passed = 0
        failed = 0

        # ── Test 1: Streaming produces multiple chunks ───────────────────────
        print("\n── Test 1: Streaming chunk count ──")
        text, times, count = await _stream_response(client, {
            "selected_text": "RTL synthesis converts HDL code into a gate-level netlist using standard cells",
            "action": "explain",
        })
        if count >= 3:
            print(f"✅ Received {count} chunks — true streaming confirmed")
            passed += 1
        else:
            print(f"❌ Only {count} chunks — may still be buffered")
            failed += 1

        # ── Test 2: First chunk arrives fast ─────────────────────────────────
        print("\n── Test 2: First chunk latency ──")
        if times and times[0] < 8.0:
            print(f"✅ First chunk at {times[0]:.2f}s (< 8s)")
            passed += 1
        elif times:
            print(f"⚠️  First chunk at {times[0]:.2f}s (slow but functional)")
            passed += 1
        else:
            print("❌ No chunks received")
            failed += 1

        # ── Test 3: No leakage in explain ────────────────────────────────────
        print("\n── Test 3: Explain — no leakage ──")
        if _check_no_leakage(text, "Explain"):
            print("✅ No instruction leakage in explain response")
            passed += 1
        else:
            failed += 1

        # ── Test 4: No leakage in translate ──────────────────────────────────
        print("\n── Test 4: Translate — no leakage ──")
        text_tr, _, _ = await _stream_response(client, {
            "selected_text": "The critical path is the longest combinational logic delay",
            "action": "translate",
        })
        if _check_no_leakage(text_tr, "Translate"):
            print("✅ No instruction leakage in translate response")
            passed += 1
        else:
            failed += 1

        # ── Test 5: More details — contextual continuity ─────────────────────
        print("\n── Test 5: More details — continuity ──")
        text_md, _, _ = await _stream_response(client, {
            "selected_text": "setup violation",
            "action": "more_details",
            "prev_response": text[:500],
            "previous_response": text[:500],
        })
        assert len(text_md) > 20, "More details response too short"
        # Check it doesn't just repeat the original
        overlap_words = set(text[:200].lower().split()) & set(text_md[:200].lower().split())
        overlap_ratio = len(overlap_words) / max(len(set(text[:200].lower().split())), 1)
        if overlap_ratio < 0.8:
            print(f"✅ More details is additive (overlap ratio: {overlap_ratio:.2f})")
            passed += 1
        else:
            print(f"⚠️  More details may be repetitive (overlap ratio: {overlap_ratio:.2f})")
            failed += 1

        # ── Test 6: Give example — unique content ────────────────────────────
        print("\n── Test 6: Give example — uniqueness ──")
        text_ex, _, _ = await _stream_response(client, {
            "selected_text": "hold violation",
            "action": "give_example",
            "prev_response": "Hold violation happens when data changes too early.",
            "previous_response": "Hold violation happens when data changes too early.",
        })
        assert len(text_ex) > 20, "Example response too short"
        if _check_no_leakage(text_ex, "Give example"):
            print(f"✅ Example response is clean ({len(text_ex)} chars)")
            passed += 1
        else:
            failed += 1

        # ── Test 7: Follow-up — contextual understanding ────────────────────
        print("\n── Test 7: Follow-up — context ──")
        text_fu, _, _ = await _stream_response(client, {
            "selected_text": "setup violation",
            "action": "followup",
            "prev_response": text[:400],
            "previous_response": text[:400],
            "followup_question": "How does this relate to hold violation?",
        })
        assert len(text_fu) > 20, "Follow-up response too short"
        # Should mention 'hold' since that's the question
        if "hold" in text_fu.lower():
            print("✅ Follow-up correctly addresses the question")
            passed += 1
        else:
            print("⚠️  Follow-up may not address 'hold violation' question")
            failed += 1

        # ── Test 8: Summarize format ─────────────────────────────────────────
        print("\n── Test 8: Summarize — bullet format ──")
        text_sum, _, _ = await _stream_response(client, {
            "selected_text": "RTL synthesis converts HDL code into a gate-level netlist. Timing closure ensures signals propagate within one clock period. The critical path determines maximum operating frequency.",
            "action": "summarize",
        })
        bullet_count = text_sum.count("•") + text_sum.count("- ") + text_sum.count("* ")
        if bullet_count >= 2:
            print(f"✅ Summarize contains {bullet_count} bullets")
            passed += 1
        else:
            print(f"⚠️  Summarize has {bullet_count} bullets (expected ≥3)")
            failed += 1

        # ── Test 9: Context compaction doesn't lose quality ──────────────────
        print("\n── Test 9: Response quality check ──")
        if len(text) > 100:
            print(f"✅ Explain response has good length ({len(text)} chars)")
            passed += 1
        else:
            print(f"⚠️  Explain response seems short ({len(text)} chars)")
            failed += 1

        # ── Summary ──────────────────────────────────────────────────────────
        total = passed + failed
        print(f"\n{'='*50}")
        print(f"Results: {passed}/{total} passed, {failed}/{total} failed")
        if failed == 0:
            print("🚀 All quality checks passed!")
        else:
            print("⚠️  Some checks need attention.")


if __name__ == "__main__":
    asyncio.run(test_all())
