"""Split tasks and calibrate offline group sampling."""

import json
import math

from rlvr.prompting import prompt_hash

VALID_SPLITS = ("train_pool", "dev", "heldout")
SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")

    length = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < length and expr[pos].isspace():
            pos += 1

    def parse_add() -> str:
        nonlocal pos
        node = parse_mul()
        while True:
            skip_ws()
            if pos < length and expr[pos] in ("+", "-"):
                op = expr[pos]
                pos += 1
                right = parse_mul()
                if op == "+":
                    left, right = sorted((node, right))
                    node = f"({left}+{right})"
                else:
                    node = f"({node}-{right})"
            else:
                break
        return node

    def parse_mul() -> str:
        nonlocal pos
        node = parse_atom()
        while True:
            skip_ws()
            if pos < length and expr[pos] == "*":
                pos += 1
                right = parse_atom()
                left, right = sorted((node, right))
                node = f"({left}*{right})"
            else:
                break
        return node

    def parse_atom() -> str:
        nonlocal pos
        skip_ws()
        if pos >= length:
            raise ValueError("Biểu thức kết thúc bất ngờ.")

        ch = expr[pos]
        if ch == "(":
            pos += 1
            node = parse_add()
            skip_ws()
            if pos >= length or expr[pos] != ")":
                raise ValueError("Thiếu dấu đóng ngoặc ')'.")
            pos += 1
            return node

        start = pos
        if ch == "-":
            pos += 1
            if pos >= length or not ("0" <= expr[pos] <= "9"):
                raise ValueError("Dấu '-' một ngôi phải đứng liền trước chữ số ASCII.")
        if pos < length and "0" <= expr[pos] <= "9":
            while pos < length and "0" <= expr[pos] <= "9":
                pos += 1
            return str(int(expr[start:pos]))

        raise ValueError(f"Ký tự không hợp lệ trong biểu thức tại vị trí {pos}: {ch!r}")

    result = parse_add()
    skip_ws()
    if pos != length:
        raise ValueError(f"Ký tự dư trong biểu thức tại vị trí {pos}: {expr[pos]!r}")
    return result


def _validate_task_row(row: object, heldout_set: set[str]) -> tuple[str, str, str, str, str]:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng bài toán phải là dict.")
    for key in ("id", "family", "expr", "prompt", "split"):
        if key not in row:
            raise ValueError(f"Thiếu trường bắt buộc: {key}")

    task_id = row["id"]
    family = row["family"]
    expr = row["expr"]
    prompt = row["prompt"]
    split = row["split"]

    if not _is_nonempty_str(task_id) or not _is_nonempty_str(family):
        raise ValueError("id và family phải là str khác rỗng.")
    if not isinstance(expr, str):
        raise ValueError("expr phải là str.")
    if not isinstance(prompt, list) or not all(isinstance(msg, dict) for msg in prompt):
        raise ValueError("prompt phải là list các dict.")
    if split not in VALID_SPLITS:
        raise ValueError(f"split không hợp lệ: {split!r}")

    target_split = "heldout" if family in heldout_set else split
    if family not in heldout_set and target_split == "heldout":
        raise ValueError("Họ ngoài heldout_families phải có split train_pool hoặc dev.")

    try:
        p_hash = prompt_hash(prompt)
        canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Dữ liệu dòng không tuần tự hóa được: {error}") from error

    fp = expr_fingerprint(expr)
    return task_id, target_split, p_hash, fp, canonical_json


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(heldout_families, (tuple, list, set, frozenset)) or not all(
        _is_nonempty_str(fam) for fam in heldout_families
    ):
        raise ValueError("heldout_families phải chứa các tên họ str khác rỗng.")
    heldout_set = set(heldout_families)

    prepared = []
    for row in rows:
        task_id, target_split, p_hash, fp, canonical_json = _validate_task_row(row, heldout_set)
        prepared.append(((task_id, SPLIT_PRIORITY[target_split], canonical_json),
                         task_id, target_split, p_hash, fp, row))

    prepared.sort(key=lambda item: item[0])

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, task_id, target_split, p_hash, fp, row in prepared:
        if task_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        splits[target_split].append(row)

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if not _is_finite_number(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là int ít nhất 1.")

    p_val = float(p)
    if G == 1 or p_val == 0.0 or p_val == 1.0:
        return 1.0
    return float((p_val ** G) + ((1.0 - p_val) ** G))


def _validate_passrates(passrates: list[dict]) -> list[dict]:
    if isinstance(passrates, (str, bytes, dict)):
        raise ValueError("passrates phải là danh sách dict.")
    seen_ids: set[str] = set()
    validated = []
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(task_id) or not _is_nonempty_str(family):
            raise ValueError("id và family trong passrates phải là str khác rỗng.")
        if task_id in seen_ids:
            raise ValueError(f"Trùng id trong passrates: {task_id}")
        if not _is_strict_int(c) or not (0 <= c <= 8):
            raise ValueError(f"c phải là int từ 0 đến 8: {c!r}")
        if "n" in row:
            n_val = row["n"]
            if not _is_strict_int(n_val) or n_val != 8:
                raise ValueError(f"Trường n nếu có phải bằng 8: {n_val!r}")
        seen_ids.add(task_id)
        validated.append(row)
    return validated


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_strict_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_strict_int(lo) or not _is_strict_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")

    rows = _validate_passrates(passrates)
    eligible = [row for row in rows if lo <= row["c"] <= hi]
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))

    if len(eligible) < n:
        raise ValueError(f"Số dòng đủ điều kiện ({len(eligible)}) nhỏ hơn n ({n}).")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family: dict[str, list[str]] = {}
    for row in eligible:
        by_family.setdefault(row["family"], []).append(row["id"])

    family_names = sorted(by_family)
    offsets = {name: 0 for name in family_names}
    selected: list[str] = []

    while len(selected) < n:
        for name in family_names:
            idx = offsets[name]
            bucket = by_family[name]
            if idx < len(bucket):
                selected.append(bucket[idx])
                offsets[name] = idx + 1
                if len(selected) == n:
                    break

    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    if isinstance(ids, (str, bytes, dict)):
        raise ValueError("ids phải là danh sách ID.")

    rows = _validate_passrates(passrates)
    by_id = {row["id"]: row for row in rows}

    seen_req: set[str] = set()
    req_ids: list[str] = []
    for task_id in ids:
        if not _is_nonempty_str(task_id) or task_id not in by_id:
            raise ValueError(f"ID thiếu hoặc không hợp lệ: {task_id!r}")
        if task_id in seen_req:
            raise ValueError(f"ID lặp trong ids: {task_id}")
        seen_req.add(task_id)
        req_ids.append(task_id)

    if not req_ids:
        return 0.0

    total = sum(zero_std_prob(by_id[task_id]["c"] / 8.0, G) for task_id in req_ids)
    return total / len(req_ids)
