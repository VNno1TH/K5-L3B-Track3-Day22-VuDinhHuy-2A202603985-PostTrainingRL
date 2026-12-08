"""Pass-at-k and paired, family-stratified intervals."""

import math
import random

_STR = ("checkpoint", "family", "id")
_INT = ("sample_idx", "length")
_BOOL = ("greedy", "formatted", "truncated")


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    for x in (n, c, k):
        if not _is_int(x):
            raise ValueError("n, c, k phải là int")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    for data in (a, b, families):
        if not isinstance(data, dict) or not data:
            raise ValueError("a, b, families phải là dict không rỗng")
    if not (set(a) == set(b) == set(families)):
        raise ValueError("Ba dict phải có cùng tập ID")
    if not all(isinstance(i, str) and i for i in a):
        raise ValueError("ID phải là str khác rỗng")
    if not all(_is_num(v) for d in (a, b) for v in d.values()):
        raise ValueError("a và b phải chứa số hữu hạn")
    if not all(isinstance(f, str) and f for f in families.values()):
        raise ValueError("Tên họ phải là str khác rỗng")
    if not _is_int(iters) or iters < 1 or not _is_int(seed):
        raise ValueError("iters phải là int dương, seed là int")
    by_family = {}
    for i in sorted(a):
        by_family.setdefault(families[i], []).append(a[i] - b[i])
    groups = [by_family[f] for f in sorted(by_family)]
    total = sum(len(g) for g in groups)
    estimate = math.fsum(d for g in groups for d in g) / total
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = []
        for g in groups:
            m = len(g)
            drawn.extend(g[rng.randrange(m)] for _ in range(m))
        means.append(math.fsum(drawn) / total)
    means.sort()
    lo = means[-(-25 * iters // 1000) - 1]
    hi = means[-(-975 * iters // 1000) - 1]
    return (estimate, lo, hi)


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if (not isinstance(k_list, (list, tuple)) or not k_list
            or not all(_is_int(k) and k > 0 for k in k_list) or len(set(k_list)) != len(k_list)):
        raise ValueError("k_list phải là dãy int dương duy nhất")
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list")
    if not rows:
        return {}
    pairs = {}
    for row in rows:
        if not isinstance(row, dict) or any(key not in row for key in _STR + _INT + _BOOL + ("correct",)):
            raise ValueError("Dòng thiếu trường bắt buộc")
        if not all(isinstance(row[key], str) and row[key] for key in _STR):
            raise ValueError("checkpoint, family, id phải là str khác rỗng")
        if not all(_is_int(row[key]) and row[key] >= 0 for key in _INT):
            raise ValueError("sample_idx và length phải là int không âm")
        if not all(isinstance(row[key], bool) for key in _BOOL):
            raise ValueError("greedy, formatted, truncated phải là bool")
        if not _is_int(row["correct"]) or row["correct"] not in (0, 1):
            raise ValueError("correct phải là 0 hoặc 1")
        pairs.setdefault((row["checkpoint"], row["id"]), []).append(row)
    for group in pairs.values():
        indexes = [r["sample_idx"] for r in group]
        regular = sum(not r["greedy"] for r in group)
        if len({r["family"] for r in group}) != 1 or len(set(indexes)) != len(indexes):
            raise ValueError("Mỗi cặp checkpoint và id cần một họ, sample_idx không trùng")
        if sum(r["greedy"] for r in group) != 1 or regular < 1:
            raise ValueError("Mỗi cặp cần đúng một greedy và ít nhất một mẫu thường")
        if any(k > regular for k in k_list):
            raise ValueError("k vượt số mẫu thường")

    def mean(values):
        values = list(values)
        return math.fsum(values) / len(values)

    def stats(group_rows):
        by_id = {}
        for r in group_rows:
            by_id.setdefault(r["id"], []).append(r)
        out = {}
        for k in k_list:
            scores = []
            for items in by_id.values():
                regular = [r for r in items if not r["greedy"]]
                scores.append(pass_at_k(len(regular), sum(r["correct"] for r in regular), k))
            out[f"pass_at_{k}"] = mean(scores)
        out["greedy_accuracy"] = mean(r["correct"] for r in group_rows if r["greedy"])
        out["format_rate"] = mean(r["formatted"] for r in group_rows)
        out["truncation_rate"] = mean(r["truncated"] for r in group_rows)
        out["mean_length"] = mean(r["length"] for r in group_rows)
        return out

    result = {}
    for checkpoint in sorted({r["checkpoint"] for r in rows}):
        mine = [r for r in rows if r["checkpoint"] == checkpoint]
        entry = stats(mine)
        entry["by_family"] = {f: stats([r for r in mine if r["family"] == f])
                              for f in sorted({r["family"] for r in mine})}
        result[checkpoint] = entry
    return result
