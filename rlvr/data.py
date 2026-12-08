"""Split tasks and calibrate offline group sampling."""


import json
import math
import re

from .prompting import prompt_hash

_TOKEN = re.compile(r"\s*(?:(-?[0-9]+)|([+*()-]))")
_SPLITS = ("train_pool", "dev", "heldout")


def _tokenize(expr):
    """Tách token; dấu '-' liền trước chữ số là dấu âm khi đang chờ một toán hạng."""
    tokens, pos, expect_operand = [], 0, True
    end = len(expr.rstrip())
    while pos < end:
        match = _TOKEN.match(expr, pos)
        if not match:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {expr!r}")
        number, symbol = match.groups()
        if number is not None and number.startswith("-") and not expect_operand:
            tokens.append("-")
            number = number[1:]
        if number is not None:
            tokens.append(int(number))
            expect_operand = False
        else:
            tokens.append(symbol)
            expect_operand = symbol != ")"
        pos = match.end()
    return tokens


def _canonical(tokens):
    """Parser đệ quy: expr -> term (+|- term)*, term -> atom (* atom)*."""
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take():
        nonlocal pos
        token = peek()
        pos += 1
        return token

    def atom():
        token = take()
        if isinstance(token, int):
            return str(token)
        if token == "(":
            node = expression()
            if take() != ")":
                raise ValueError("Thiếu ngoặc đóng.")
            return node
        raise ValueError("Biểu thức thiếu toán hạng.")

    def term():
        node = atom()
        while peek() == "*":
            take()
            left, right = sorted((node, atom()))
            node = f"({left}*{right})"
        return node

    def expression():
        node = term()
        while peek() in ("+", "-"):
            operator = take()
            right = term()
            left = node
            if operator == "+":
                left, right = sorted((left, right))
            node = f"({left}{operator}{right})"
        return node

    result = expression()
    if pos != len(tokens):
        raise ValueError("Thừa token ở cuối biểu thức.")
    return result


def _passrate_table(passrates):
    """Kiểm schema calibration và trả dict id -> (family, c)."""
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    table = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng calibration phải là dict.")
        task_id, family, correct = row.get("id"), row.get("family"), row.get("c")
        if not (isinstance(task_id, str) and isinstance(family, str) and family):
            raise ValueError("id và family phải là str.")
        if type(correct) is not int or not 0 <= correct <= 8:
            raise ValueError(f"c ngoài miền: {task_id}")
        if "n" in row and (type(row["n"]) is not int or row["n"] != 8):
            raise ValueError(f"n phải bằng 8: {task_id}")
        if task_id in table:
            raise ValueError(f"ID trùng: {task_id}")
        table[task_id] = (family, correct)
    return table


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
    try:
        return _canonical(_tokenize(expr))
    except RecursionError as error:
        raise ValueError("Biểu thức lồng quá sâu.") from error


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
    keyed = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        if not all(isinstance(row.get(key), str) and row[key] for key in ("id", "family")):
            raise ValueError("id và family phải là str khác rỗng.")
        if not isinstance(row.get("expr"), str) or not isinstance(row.get("prompt"), list):
            raise ValueError(f"expr hoặc prompt sai kiểu: {row['id']}")
        if row.get("split") not in _SPLITS:
            raise ValueError(f"split không hợp lệ: {row['id']}")
        split = "heldout" if row["family"] in heldout_families else row["split"]
        if row["family"] not in heldout_families and split == "heldout":
            raise ValueError(f"Họ không thuộc held-out phải là train_pool hoặc dev: {row['id']}")
        try:
            digest = prompt_hash(row["prompt"])
        except (TypeError, KeyError, AttributeError) as error:
            raise ValueError(f"prompt sai cấu trúc: {row['id']}") from error
        # Cùng id: ưu tiên heldout, rồi dev, rồi train_pool, rồi JSON chuẩn của dòng.
        order = (row["id"], -_SPLITS.index(split),
                 json.dumps(row, ensure_ascii=False, sort_keys=True))
        keyed.append((order, split, digest, expr_fingerprint(row["expr"]), row))
    result = {name: [] for name in _SPLITS}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for _, split, digest, fingerprint, row in sorted(keyed, key=lambda item: item[0]):
        if row["id"] in seen_ids or digest in seen_prompts or fingerprint in seen_exprs:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(digest)
        seen_exprs.add(fingerprint)
        result[split].append(dict(row))
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số trong [0, 1].")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int >= 1.")
    if G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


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
    if type(n) is not int or n < 0:
        raise ValueError("n phải là int không âm.")
    if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")
    table = _passrate_table(passrates)
    eligible = sorted((task_id for task_id, (_, c) in table.items() if lo <= c <= hi),
                      key=lambda task_id: (abs(table[task_id][1] - 4), task_id))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, cần {n}.")
    if not per_family:
        return eligible[:n]
    queues = {}
    for task_id in eligible:
        queues.setdefault(table[task_id][0], []).append(task_id)
    selected, turn = [], 0
    while len(selected) < n:
        for family in sorted(queues):
            if turn < len(queues[family]) and len(selected) < n:
                selected.append(queues[family][turn])
        turn += 1
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    table = _passrate_table(passrates)
    if len(set(ids)) != len(ids) or any(task_id not in table for task_id in ids):
        raise ValueError("ids bị lặp hoặc thiếu trong passrates.")
    probs = [zero_std_prob(table[task_id][1] / 8, G) for task_id in ids]
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int >= 1.")
    return math.fsum(probs) / len(probs) if probs else 0.0
