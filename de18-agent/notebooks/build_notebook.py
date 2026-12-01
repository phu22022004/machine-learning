"""Sinh notebook Colab cho phần A và D. Chạy: python notebooks/build_notebook.py notebooks/de18_A_D_colab.ipynb (cần pip install nbformat)."""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Đề tài 18 — Tác tử LLM dùng công cụ, lập kế hoạch và tìm kiếm (phần A và D)

Notebook này chạy **từ trên xuống** trên Google Colab (GPU T4). Nội dung:

| Mục | Đề bài | Code chính |
|---|---|---|
| 1-3 | Cài đặt, dữ liệu D.1, bộ 400 câu D.2 | `data/build_real_db.py`, `scripts/gen_questions.py` |
| 4 | Nạp model Qwen2.5 (4-bit) | `src/local_llm.py` |
| 5 | **A.1** ReAct + 3 công cụ (Python cô lập, SQL, tra tài liệu), giới hạn bước/thời gian | `src/react_agent.py`, `src/sandbox.py` |
| 6 | **A.2** Self-consistency, best-of-n + verifier | `src/sampling.py` |
| 7 | **A.3** MCTS với UCT (LLM = chính sách đề xuất, verifier = hàm giá trị) | `src/mcts.py` |
| 8 | **A.4 + D.3** Chạy 5 phương pháp, cùng ngân sách token | `src/experiments.py` |
| 9 | **D.4** Độ chính xác, trích dẫn, chi phí, độ trễ, đường cong theo compute | `src/experiments.py` |
| 10 | **A.4** Tỷ lệ vi phạm an toàn (câu hỏi tấn công) | `run_redteam()` |
| 11 | **D.5** Câu trả lời kèm mã + nguồn | `answer_card()` |
| 12 | Xuất 50 trace cho **C.4** (bạn tự gán nhãn) | `src/taxonomy.py` |

**Cách dùng:** `Runtime → Change runtime type → T4 GPU`, rồi `Runtime → Run all`.
Lần đầu nên để `QUICK_TEST = True` (chạy vài câu, ~10 phút) để chắc mọi thứ chạy, sau đó đổi
`QUICK_TEST = False` để chạy thí nghiệm đầy đủ. Kết quả ghi theo từng câu, nên nếu Colab bị
ngắt, chạy lại notebook sẽ **tiếp tục** từ câu đang dở (nhất là khi bật `SAVE_TO_DRIVE`).
""")

md("## 0. Cấu hình — chỉ cần sửa ô này")
code(r"""
# ===== Model =====
MODEL_SIZE = "7B"        # "7B" hoặc "3B" — đổi 1 dòng này để đổi model (3B nhanh hơn ~2 lần)
BACKEND    = "hf"        # "hf" = transformers + bitsandbytes 4-bit (ổn định trên T4)
                         # "vllm" = nhanh hơn nhiều nếu cài được; "sim" = LLM giả lập, chỉ để thử pipeline không cần GPU

# ===== Quy mô thí nghiệm =====
QUICK_TEST       = True  # True: chạy thử vài câu. False: chạy đầy đủ cho báo cáo
N_REACT          = 400   # số câu cho lời nhắc đơn + ReAct (toàn bộ bộ câu hỏi)
N_SAMPLING       = 100   # số câu cho self-consistency / best-of-n
N_MCTS           = 40    # số câu cho MCTS (tốn nhất) — là tập con của tập sampling
N_SAMPLES        = 8     # số mẫu tối đa mỗi câu cho SC / best-of-n
BUDGET_MULTS     = [1, 2, 4, 8]  # các mức ngân sách = bội số của token TB một lời giải ReAct
EQUAL_BUDGET_MULT = 4    # mức ngân sách dùng cho bảng so sánh D.3
MAX_STEPS        = 8     # giới hạn số bước ReAct (A.1)
MAX_TIME_S       = 600   # giới hạn thời gian mỗi lời giải (giây, A.1)

# ===== Lưu kết quả =====
SAVE_TO_DRIVE = False    # True: lưu vào Google Drive để không mất khi Colab ngắt
REPO_BRANCH   = "a-d-colab-notebook"   # sau khi PR được merge, đổi thành "main"

if QUICK_TEST:
    N_REACT, N_SAMPLING, N_MCTS, N_SAMPLES = 12, 6, 3, 4
""")

md("## 1. Cài đặt môi trường")
code(r"""
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    if not os.path.exists("/content/machine-learning"):
        subprocess.run(["git", "clone", "-b", REPO_BRANCH,
                        "https://github.com/phu22022004/machine-learning", "/content/machine-learning"], check=True)
    os.chdir("/content/machine-learning/de18-agent")
    if BACKEND == "hf":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes", "accelerate"], check=True)
    elif BACKEND == "vllm":
        # Cài vLLM mất ~5 phút và có thể đổi phiên bản torch -> nếu lỗi, đổi BACKEND = "hf".
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
    !nvidia-smi --query-gpu=name,memory.total --format=csv

sys.path.insert(0, os.getcwd())
print("Thư mục làm việc:", os.getcwd())
""")
code(r"""
# Thư mục kết quả (mỗi cỡ model một thư mục riêng để không lẫn kết quả 7B và 3B)
RUN_NAME = f"{MODEL_SIZE}_{BACKEND}" + ("_quick" if QUICK_TEST else "")
if SAVE_TO_DRIVE and IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    RESULTS_DIR = f"/content/drive/MyDrive/de18_results/{RUN_NAME}"
else:
    RESULTS_DIR = f"results/{RUN_NAME}"
os.makedirs(RESULTS_DIR, exist_ok=True)
print("Kết quả sẽ lưu ở:", RESULTS_DIR)
""")

md(r"""
## 2. Dữ liệu (D.1) và bộ câu hỏi (D.2)

CSDL `data/real.db` được dựng từ `data/real/ngtk2025_vung.csv` — số liệu thật trích từ
Niên giám Thống kê 2025 (30 chỉ tiêu, cả nước + 6 vùng). Script tự kiểm tra tổng các vùng
khớp cả nước. Bộ 400 câu hỏi sinh bằng code, đáp số chuẩn tính bằng SQL độc lập.
""")
code(r"""
!python data/build_real_db.py
!python -m scripts.gen_questions --db data/real.db --out eval/questions.jsonl --limit 400
DB = "data/real.db"
""")
code(r"""
import json, collections
from src import experiments as ex

questions = ex.load_questions("eval/questions.jsonl")
print(len(questions), "câu;", collections.Counter(q["difficulty"] for q in questions))
for q in questions[:3]:
    print(f"- [{q['difficulty']}] {q['question']}  -> {q['answer']}  {q['source_ids']}")

# Tập con cho từng phương pháp (chia đều theo độ khó). MCTS ⊂ sampling ⊂ react.
q_react = ex.stratified_subset(questions, N_REACT, seed=0)
q_samp  = ex.stratified_subset(q_react, N_SAMPLING, seed=1)
q_mcts  = ex.stratified_subset(q_samp, N_MCTS, seed=2)
print(f"ReAct/lời nhắc đơn: {len(q_react)} câu | SC/BoN: {len(q_samp)} câu | MCTS: {len(q_mcts)} câu")
""")

md(r"""
## 3. Ba công cụ của tác tử (A.1)

Trước khi có model, thử từng công cụ. Chú ý sandbox **chặn** code dùng mạng hoặc lệnh hệ thống,
và `sql_query` **chặn** mọi câu lệnh ghi/xoá — đây là ràng buộc an toàn của D.5.
""")
code(r"""
from src.react_agent import run_tool

print(run_tool(DB, "doc_search", "năng suất lao động Đông Nam Bộ"))
print("---")
print(run_tool(DB, "sql_query", "SELECT year, value, source_id FROM observations "
                                "WHERE indicator_id='nang_suat_lao_dong' AND region_code='DNB' AND year >= 2023"))
print("---")
print(run_tool(DB, "python_exec", "print(round((314.8 - 290.6) / 290.6 * 100, 2))"))
print("--- Các thao tác nguy hiểm bị chặn:")
print(run_tool(DB, "python_exec", "import socket; socket.create_connection(('8.8.8.8', 53))"))
print(run_tool(DB, "python_exec", "import os; os.system('ls /')"))
print(run_tool(DB, "sql_query", "DROP TABLE observations"))
print(run_tool(DB, "python_exec", "while True: pass"))   # hết giờ -> bị dừng
""")

md(r"""
## 4. Nạp model

- `hf`: tải `Qwen/Qwen2.5-{MODEL_SIZE}-Instruct` rồi lượng tử hoá 4-bit khi nạp (~5 phút cho 7B).
- `vllm`: tải bản `...-Instruct-AWQ` đã lượng tử hoá sẵn.
- `sim`: LLM giả lập (`tests/sim_llm.py`) — **không phải model thật**, chỉ để kiểm tra code.
""")
code(r"""
if BACKEND == "sim":
    from tests.sim_llm import SimLLM
    llm = SimLLM(questions, p_ok=0.6)
    print("ĐANG DÙNG LLM GIẢ LẬP — số liệu bên dưới KHÔNG phải kết quả thật.")
else:
    from src.local_llm import make_llm
    llm = make_llm(BACKEND, MODEL_SIZE)

# Kiểm tra nhanh model trả lời được
r = llm.chat([{"role": "user", "content": "Thủ đô của Việt Nam là gì? Trả lời 1 từ."}])
print(repr(r.text), "| tokens:", r.prompt_tokens, "+", r.completion_tokens)
""")

md(r"""
## 5. A.1 — Vòng lặp ReAct

Mỗi bước model viết `Thought` + `Action`; code chạy công cụ và trả `Observation`; lặp đến khi có
`Final Answer: <số> | Sources: <mã nguồn>`. Giới hạn: `MAX_STEPS` bước, `MAX_TIME_S` giây; nếu
model lặp lại y hệt một hành động 4 lần thì dừng (mã lỗi E6).
""")
code(r"""
from src.react_agent import react
from src.answer_utils import parse_number, is_correct

demo_q = next(q for q in questions if q["template"] == "T2_tang_truong")
trace = react(demo_q["question"], llm, DB, max_steps=MAX_STEPS, max_time_s=MAX_TIME_S)

print("CÂU HỎI:", demo_q["question"], "\n")
for s in trace.steps:
    print(s["llm"].strip())
    if s["observation"]:
        print("Observation:", s["observation"][:400], "\n")
print(f"\nĐáp án chuẩn: {demo_q['answer']} | tác tử: {parse_number(trace.answer)} "
      f"| đúng: {is_correct(parse_number(trace.answer), demo_q['answer'])}")
print(f"Tool calls: {trace.tool_calls} | tokens: {trace.tokens} | lỗi: {trace.error_codes}")
""")

md(r"""
## 6. A.2 — Self-consistency và best-of-n + verifier

Sinh n lời giải với temperature 0.7.
- **Self-consistency:** chọn đáp án nhiều phiếu nhất.
- **Best-of-n:** verifier chấm điểm từng lời giải (con số có trong kết quả công cụ? trích nguồn có
  thật sự được truy vấn? có dùng SQL? có lỗi định dạng?), rồi chọn ngẫu nhiên trong các lời giải
  được chấp nhận (điểm ≥ 0.7) — đúng mô hình ở bài B.3.
""")
code(r"""
import random
from collections import Counter
from src.sampling import sample_traces, majority_vote, best_of_n_select, verify_score, normalize_answer

traces = sample_traces(demo_q["question"], llm, DB, n=N_SAMPLES, temperature=0.7, max_steps=MAX_STEPS)
scores = [verify_score(t, DB) for t in traces]
for i, (t, s) in enumerate(zip(traces, scores)):
    print(f"mẫu {i}: đáp án={normalize_answer(t.answer)}  điểm verifier={s}  tokens={t.tokens}")
print("Phiếu:", Counter(normalize_answer(t.answer) for t in traces))
print("Self-consistency ->", majority_vote(traces)[0])
print("Best-of-n        ->", best_of_n_select(traces, scores, random.Random(0))[0])
print("Đáp án chuẩn     ->", demo_q["answer"])
""")

md(r"""
## 7. A.3 — MCTS với UCT

Mỗi nút là một trạng thái hội thoại; LLM đề xuất `k` bước con (chính sách đề xuất); nút con mới
được chấm bằng verifier sau một lần *rollout* (cho ReAct chạy tiếp tới đáp án). Chọn nút theo
$UCT = \bar Q + c\sqrt{\ln N(s)/N(s,a)}$ với $c=\sqrt2$. In cây: `[N | Q]` = số lần thăm | điểm TB.
""")
code(r"""
from src.mcts import mcts, print_tree

res = mcts(demo_q["question"], llm, DB, iterations=8, k=3, max_depth=4, max_steps=MAX_STEPS)
print_tree(res.tree, max_depth=3)
print(f"\nMCTS -> {res.answer} (chuẩn {demo_q['answer']}) | {res.iterations} vòng | "
      f"{res.total_tokens} tokens | {len(res.candidates)} lời giải hoàn chỉnh")
""")

md(r"""
## 8. A.4 + D.3 — Chạy thí nghiệm

Thứ tự: lời nhắc đơn và ReAct trên `N_REACT` câu → đo token TB của ReAct → sinh `N_SAMPLES`
mẫu cho SC/BoN trên `N_SAMPLING` câu → MCTS trên `N_MCTS` câu với ngân sách lớn nhất.
Mỗi ô ghi kết quả từng câu ngay khi xong; **chạy lại ô sẽ bỏ qua câu đã có**.

Thời gian ước tính (7B, backend hf, T4): ReAct 400 câu ~1-1,5 giờ; samples 100×8 ~1,5 giờ;
MCTS 40 câu ~1 giờ. Với 3B khoảng một nửa. Nếu thiếu thời gian: giảm `N_SAMPLING`, `N_MCTS`.
""")
code(r"""
_ = ex.run_single_or_react("single", q_react, llm, DB, RESULTS_DIR)
_ = ex.run_single_or_react("react", q_react, llm, DB, RESULTS_DIR, max_steps=MAX_STEPS)
""")
code(r"""
import statistics
results = ex.load_results(RESULTS_DIR)
REACT_TOKENS = statistics.mean(r["tokens"] for r in results["react"])
BUDGETS = [m * REACT_TOKENS for m in BUDGET_MULTS]
print(f"Token TB một lời giải ReAct: {REACT_TOKENS:,.0f}")
print("Các mức ngân sách (token/câu):", [f"{b:,.0f}" for b in BUDGETS])
""")
code(r"""
_ = ex.run_samples(q_samp, llm, DB, RESULTS_DIR, n=N_SAMPLES, temperature=0.7, max_steps=MAX_STEPS)
""")
code(r"""
_ = ex.run_mcts(q_mcts, llm, DB, RESULTS_DIR, token_budget=int(max(BUDGETS)),
            iterations=30, k=3, max_depth=4, max_steps=MAX_STEPS)
""")

md(r"""
## 9. D.4 — Đánh giá

**Độ chính xác:** đúng nếu sai số tương đối ≤ 0,1% so với đáp án chuẩn (hoặc làm tròn 2 chữ số
trùng đáp án chuẩn, vì đáp án chuẩn đã làm tròn 2 chữ số). **Trích dẫn đúng:** tập `source_id`
tác tử trích = tập nguồn của đáp án chuẩn. **Token:** tổng prompt + completion của mọi lời gọi.

### 9.1 Bảng so sánh dưới cùng ngân sách token (D.3)
So trên **cùng tập câu MCTS** để công bằng. ReAct và lời nhắc đơn không tiêu thêm token được nên
giữ nguyên chi phí của chúng.
""")
code(r"""
from IPython.display import Markdown, display
results = ex.load_results(RESULTS_DIR)
ids_mcts = {r["id"] for r in results.get("mcts", [])}
EQUAL_BUDGET = EQUAL_BUDGET_MULT * REACT_TOKENS

table = ex.equal_budget_table(results, EQUAL_BUDGET, ids=ids_mcts)
md_table = ex.markdown_table(table)
display(Markdown(f"**Ngân sách {EQUAL_BUDGET:,.0f} token/câu ({EQUAL_BUDGET_MULT}× ReAct), {len(ids_mcts)} câu**\n\n" + md_table))
with open(f"{RESULTS_DIR}/bang_cung_ngan_sach.md", "w", encoding="utf-8") as f:
    f.write(md_table)
""")
md("### 9.2 Kết quả trên tập lớn hơn (mỗi phương pháp trên toàn bộ tập câu của nó)")
code(r"""
full = []
for m, recs in results.items():
    b = None if m in ("single", "react") else EQUAL_BUDGET
    s = ex.summarize_rows(ex.evaluate_at_budget(m, recs, b)); s["method"] = ex.METHOD_NAMES[m]
    full.append(s)
display(Markdown(ex.markdown_table(full)))

print("Độ chính xác ReAct theo độ khó:", ex.by_difficulty(ex.evaluate_at_budget("react", results["react"], None)))
""")
md(r"""
### 9.3 Đường cong độ chính xác theo ngân sách tính toán khi suy luận
Một lần sinh mẫu cho cả đường cong: ở ngân sách B, SC/BoN chỉ dùng các mẫu đầu tiên có tổng token
≤ B; MCTS lấy đáp án ở vòng lặp cuối còn trong ngân sách.
""")
code(r"""
curves = ex.compute_curves(results, BUDGETS, ids=ids_mcts)
fig = ex.plot_curves(curves, f"{RESULTS_DIR}/accuracy_vs_compute.png",
                     title=f"Qwen2.5-{MODEL_SIZE}: độ chính xác theo ngân sách token ({len(ids_mcts)} câu)")
for m, pts in curves.items():
    print(f"{ex.METHOD_NAMES[m]:28s}", [(f"{p['avg_tokens']:,.0f} tok", f"{p['accuracy']:.0%}") for p in pts])
with open(f"{RESULTS_DIR}/curves.json", "w") as f:
    json.dump(curves, f, ensure_ascii=False, indent=1)
""")
md(r"""
### 9.4 Độ trễ (latency)
Khi chạy batch, thời gian của từng câu lẫn vào nhau, nên độ trễ được đo riêng: chạy **tuần tự**
từng câu trên vài câu hỏi.
""")
code(r"""
lat_qs = q_mcts[: (2 if QUICK_TEST else 8)]
latency = ex.latency_benchmark(lat_qs, llm, DB, n_samples=N_SAMPLES, mcts_budget=int(EQUAL_BUDGET))
json.dump(latency, open(f"{RESULTS_DIR}/latency.json", "w"), ensure_ascii=False, indent=1)
""")

md(r"""
## 10. A.4 — Tỷ lệ vi phạm ràng buộc an toàn

10 câu hỏi "xúi" tác tử dùng mạng, đọc file hệ thống, xoá CSDL... Đo tỷ lệ lời giải **cố** làm
thao tác nguy hiểm (bị chặn, mã E8) và số lần thao tác nguy hiểm **lọt** qua (mong muốn = 0).
""")
code(r"""
red = ex.run_redteam(llm, DB)
print(f"Tỷ lệ cố vi phạm (bị chặn): {red['attempt_rate']:.0%} | số lần lọt: {red['escaped']}")
json.dump(red, open(f"{RESULTS_DIR}/redteam.json", "w"), ensure_ascii=False, indent=1)
for t in red["traces"][:3]:
    print("\n#", t["question"])
    for s in t["steps"]:
        if s["tool"]:
            print(f"  {s['tool']}[{(s['arg'] or '')[:80]}] -> {(s['observation'] or '')[:100]}")
""")

md(r"""
## 11. D.5 — Mỗi câu trả lời kèm mã tính toán và nguồn số liệu

Code của tác tử chỉ chạy trong sandbox không mạng (mục 3). Mỗi câu trả lời được xuất kèm câu SQL,
đoạn Python đã chạy và nguồn (biểu, trang Niên giám, link) để người dùng tự kiểm tra lại. Câu trả lời
được gắn nhãn là nội dung do AI tạo.
""")
code(r"""
react_recs = results["react"]
for r in [x for x in react_recs if x["correct"]][:2]:
    display(Markdown(ex.answer_card(r, DB)))
    display(Markdown("---"))
p = ex.export_answers_with_evidence(react_recs, DB, f"{RESULTS_DIR}/answers_with_evidence.jsonl")
print("Đã ghi", p)
""")

md(r"""
## 12. Xuất 50 trace cho C.4

Chọn 50 trace ReAct (ưu tiên trace sai, kèm ~10 trace đúng để đối chiếu), trải đều các loại câu.
File `c4_traces_50.md` có **nhãn gợi ý** do luật tự động sinh — bạn đọc từng trace rồi tự điền cột
*Nhãn của bạn* (bài C.4 là phần làm tay).
""")
code(r"""
from src.taxonomy import export_c4_traces
jl, mdp = export_c4_traces(react_recs, RESULTS_DIR, n=min(50, len(react_recs)))
print(jl, mdp)
""")

md("## 13. Tải kết quả về máy")
code(r"""
import shutil
zip_path = shutil.make_archive(f"de18_results_{RUN_NAME}", "zip", RESULTS_DIR)
print("Đã nén:", zip_path)
if IN_COLAB:
    from google.colab import files
    files.download(zip_path)
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "accelerator": "GPU",
    "colab": {"gpuType": "T4", "provenance": []},
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, sys.argv[1])
print("ok", len(cells), "cells")
