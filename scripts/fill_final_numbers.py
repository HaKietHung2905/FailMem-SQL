"""In ra mọi con số còn để \\tbd trong các chương (không gọi LLM).
Chạy từ thư mục gốc repo:  python scripts/fill_final_numbers.py
"""
import collections, glob, json
from math import comb

R = "results/ablation_v2c/spider/online/full"
L = lambda p: {json.loads(l)["idx"]: json.loads(l) for l in open(p) if l.strip()}
pv = lambda b, c: min(1, 2 * sum(comb(b + c, k) for k in range(min(b, c) + 1)) / 2 ** (b + c)) if b + c else 1
vn = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")

tr = L(f"{R}/seed-none.trace.jsonl")
run = L(f"{R}/eval/seed-none.per_item.jsonl")                       # greedy
full = L(glob.glob("results/eval_exemplar/full/*per_item.jsonl")[0])  # đầu ra cuối cùng
ref = L("results/ablation/spider/online/layer_rag/eval/seed-none.per_item.jsonl")
n = len(full)
A = lambda i: (tr.get(i, {}).get("memory_arbitration") or {})

calls = [(tr[i].get("llm") or {}).get("calls") or 0 for i in tr]
cov = sum(1 for i in tr if tr[i].get("strategies_meta"))
stored = sum(len((tr[i].get("llm_memory") or {}).get("stored") or []) for i in tr)
c = collections.Counter((A(i).get("reason", "no_memory"), A(i).get("choice", "-")) for i in tr)
same = c[("same_result", "memory")]
judge_mem, judge_base, unparsed = c[("judge", "memory")], c[("judge", "base")], c[("judge_unparsed", "base")]
other = c[("memory_sql_failed", "base")] + c[("base_sql_failed", "memory")] + c[("both_failed", "base")]
differ = judge_mem + judge_base + unparsed + other
jm = collections.Counter("đúng thêm" if run[i]["ex"] else "sai thêm" for i in run
                         if A(i).get("reason") == "judge" and A(i).get("choice") == "memory"
                         and bool(run[i]["ex"]) != bool(ref[i]["ex"]))

print("== Chi phí (Experiments 5.6, Discussion 6.4, Conclusion 7.1.2/7.2) ==")
print(f"lượt gọi LLM/câu: {vn(sum(calls)/len(calls),2)}  -> tăng khoảng {vn(sum(calls)/len(calls)/1.02,0)} lần")
print("\n== Discussion 6.3.5 ==")
print(f"câu có bộ nhớ trong prompt: {cov}/{len(tr)} = {vn(100*cov/len(tr))}%")
print(f"số mục bộ nhớ cuối lượt chạy (tổng mục được lưu): {stored}")
print(f"cùng kết quả: {same} câu ({vn(100*same/len(tr))}%)")
print(f"khác kết quả: {differ} câu -> chọn bộ nhớ {judge_mem}, chọn không bộ nhớ {judge_base}, "
      f"không đọc được {unparsed}, một SQL lỗi thực thi {other}")
print(f"judge/memory khác layer_rag: đúng thêm {jm['đúng thêm']} / sai thêm {jm['sai thêm']}")

print("\n== Experiments 5.5: McNemar Full System vs phương pháp cơ sở ==")
paths = [p for p in glob.glob("results/**/*per_item.jsonl", recursive=True)
         if any(k in p.lower() for k in ("zero", "din", "dail")) and "majority" not in p]
for p in sorted(paths):
    B = L(p)
    if len(B) != n:
        print(f"(bỏ qua {p}: {len(B)} câu)"); continue
    b = sum(bool(full[i]["ex"]) and not B[i]["ex"] for i in full)
    o = sum(bool(B[i]["ex"]) and not full[i]["ex"] for i in full)
    print(f"{p}\n   chỉ hệ thống đề xuất đúng={b}  chỉ phương pháp cơ sở đúng={o}  p={pv(b,o):.2e}")