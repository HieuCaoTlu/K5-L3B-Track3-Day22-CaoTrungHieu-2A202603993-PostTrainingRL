"""Pass-at-k and paired, family-stratified intervals."""


import math
import random

def _average(values):
    return math.fsum(values) / len(values)


def _aggregate(rows, k_list):
    by_id = {}
    for row in rows:
        by_id.setdefault(row["id"], []).append(row)
    counts = [(sum(not row["greedy"] for row in group),
               sum(row["correct"] for row in group if not row["greedy"]))
              for _, group in sorted(by_id.items())]
    result = {f"pass_at_{k}": _average([pass_at_k(n, c, k) for n, c in counts]) for k in k_list}
    result["greedy_accuracy"] = _average([row["correct"] for row in rows if row["greedy"]])
    result["format_rate"] = _average([row["formatted"] for row in rows])
    result["truncation_rate"] = _average([row["truncated"] for row in rows])
    result["mean_length"] = _average([row["length"] for row in rows])
    return result


def _validate_rows(rows, k_list):
    families, samples, greedy = {}, {}, {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        if not all(isinstance(row.get(key), str) and row[key]
                   for key in ("checkpoint", "family", "id")):
            raise ValueError("checkpoint, family, id phải là str khác rỗng.")
        if not all(type(row.get(key)) is bool for key in ("greedy", "formatted", "truncated")):
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if not all(type(row.get(key)) is int and row[key] >= 0
                   for key in ("sample_idx", "length", "correct")) or row["correct"] > 1:
            raise ValueError("sample_idx, length, correct ngoài miền.")
        pair = row["checkpoint"], row["id"]
        if families.setdefault(pair, row["family"]) != row["family"]:
            raise ValueError(f"Một ID thuộc nhiều họ: {pair}")
        seen = samples.setdefault(pair, {})
        if row["sample_idx"] in seen:
            raise ValueError(f"Trùng sample_idx: {pair}")
        seen[row["sample_idx"]] = row["greedy"]
        greedy[pair] = greedy.get(pair, 0) + row["greedy"]
    for pair, seen in samples.items():
        sampled = sum(not flag for flag in seen.values())
        if greedy[pair] != 1 or sampled < 1 or any(k > sampled for k in k_list):
            raise ValueError(f"Cần đúng một greedy và đủ mẫu thường: {pair}")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not all(type(value) is int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần int với 1 <= k <= n và 0 <= c <= n.")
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
    if not all(isinstance(data, dict) for data in (a, b, families)):
        raise ValueError("a, b, families phải là dict.")
    if not a or not a.keys() == b.keys() == families.keys():
        raise ValueError("Ba dict phải có cùng tập ID khác rỗng.")
    if not all(isinstance(key, str) and key and isinstance(families[key], str) and families[key]
               for key in a):
        raise ValueError("ID và tên họ phải là str khác rỗng.")
    if not all(type(value) in (int, float) and math.isfinite(value)
               for data in (a, b) for value in data.values()):
        raise ValueError("Điểm phải là số hữu hạn.")
    if type(iters) is not int or iters < 1 or type(seed) is not int:
        raise ValueError("iters phải là int dương, seed là int.")
    grouped = {}
    for key in sorted(a):
        grouped.setdefault(families[key], []).append(a[key] - b[key])
    strata = [grouped[family] for family in sorted(grouped)]
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        draw = [deltas[rng.randrange(len(deltas))] for deltas in strata for _ in deltas]
        means.append(_average(draw))
    means.sort()
    low, high = (means[math.ceil(p * iters) - 1] for p in (0.025, 0.975))
    return _average([a[key] - b[key] for key in sorted(a)]), low, high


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
    k_list = tuple(k_list)
    if (not all(type(k) is int and k > 0 for k in k_list)
            or len(set(k_list)) != len(k_list)):
        raise ValueError("k_list phải là các int dương duy nhất.")
    rows = list(rows)
    if not rows:
        return {}
    _validate_rows(rows, k_list)
    result = {}
    for checkpoint in sorted({row["checkpoint"] for row in rows}):
        subset = [row for row in rows if row["checkpoint"] == checkpoint]
        summary = _aggregate(subset, k_list)
        summary["by_family"] = {
            family: _aggregate([row for row in subset if row["family"] == family], k_list)
            for family in sorted({row["family"] for row in subset})
        }
        result[checkpoint] = summary
    return result
