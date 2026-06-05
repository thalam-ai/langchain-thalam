"""Smoke test for langchain-thalam against the live API.

Run with:
    THALAM_API_KEY=tl-... python tests/smoke_test.py

Exits 0 on success, 1 on failure.
"""

import os
import sys
import traceback


def run_test(name, fn):
    sys.stdout.write(f"  - {name} ... ")
    sys.stdout.flush()
    try:
        fn()
        print("PASS")
        return True
    except Exception as e:  # noqa: BLE001
        print("FAIL")
        traceback.print_exc()
        print(f"    {e}")
        return False


def test_basic_invoke():
    from langchain_thalam import ChatThalam

    llm = ChatThalam(model="deepseek/deepseek-v3.2", temperature=0, max_tokens=10)
    res = llm.invoke("Reply with exactly the word: OK")
    assert "OK" in res.content.upper(), f"Expected OK, got {res.content!r}"


def test_streaming():
    from langchain_thalam import ChatThalam

    llm = ChatThalam(model="deepseek/deepseek-v3.2", temperature=0, max_tokens=15)
    chunks = list(llm.stream("Count 1, 2, 3 separated by spaces. No other text."))
    assert len(chunks) > 0, "no stream chunks"
    full = "".join(c.content for c in chunks)
    import re
    assert re.search(r"1.*2.*3", full), f"unexpected stream content: {full!r}"


def test_alternate_model():
    from langchain_thalam import ChatThalam

    llm = ChatThalam(model="qwen/qwen3-max", temperature=0, max_tokens=5)
    res = llm.invoke("Reply with one word: yes")
    assert "yes" in res.content.lower(), f"expected yes, got {res.content!r}"


def main():
    if not os.environ.get("THALAM_API_KEY"):
        print("FAIL: THALAM_API_KEY env var not set", file=sys.stderr)
        return 1

    print("Running smoke tests against api.thalam.ai...\n")
    results = [
        run_test("basic invoke (deepseek-v3.2)", test_basic_invoke),
        run_test("streaming (deepseek-v3.2)", test_streaming),
        run_test("alternate model (qwen3-max)", test_alternate_model),
    ]
    passed = sum(results)
    failed = len(results) - passed
    print(f"\nResult: {passed} passed, {failed} failed")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
