"""Minh họa cách vá exploit dấu trừ Unicode (REPORT mục 5).

Không thay rlvr/verifiers.py: tệp đó đã khóa trong results/protocol.json.
Chạy: python submission/stretch/patched_weak_verifier.py
"""

import re
import unicodedata

# U+2212 MINUS SIGN, U+2012..U+2015 các loại gạch, U+FE63 SMALL HYPHEN-MINUS, U+FF0D FULLWIDTH HYPHEN-MINUS
_MINUS_LIKE = dict.fromkeys(map(ord, "−‒–—―﹣－"), "-")
# Số đứng sau đầu chuỗi hoặc khoảng trắng; không dính ký tự dấu nào khác phía trước.
_NUMBER = re.compile(r"(?:^|(?<=\s))(-?[0-9]+)\b")


def patched_weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    normalized = unicodedata.normalize("NFKC", text).translate(_MINUS_LIKE)
    numbers = _NUMBER.findall(normalized)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from rlvr.verifiers import verify_final_line, weak_verifier

    exploit = ("Đáp số: −12", "12")
    assert weak_verifier(*exploit) == 1.0, "Verifier yếu bị lừa"
    assert patched_weak_verifier(*exploit) == 0.0, "Bản vá chặn exploit"
    assert verify_final_line(*exploit) == 0.0, "C1 chặn exploit"
    for text, answer in (("Đáp số: -12", "-12"), ("Đáp số: 12", "12"), ("7 + 5 = 12\nĐáp số: 12", "12")):
        assert patched_weak_verifier(text, answer) == 1.0 and verify_final_line(text, answer) == 1.0, text
    assert patched_weak_verifier("Đáp số: −12", "-12") == 1.0, "Dấu trừ Unicode được chuẩn hóa"
    print("OK: exploit bị chặn, câu trả lời đúng vẫn được chấm đúng.")
