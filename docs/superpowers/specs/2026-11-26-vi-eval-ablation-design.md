# PolyBookRAG: Bộ đánh giá tiếng Việt và Ablation C1–C3

- **Ngày:** 2026-11-26
- **Nhóm:** Nhóm 26, CS2311.11.CH (Võ Duy Tân, Lê Hoàng Thiện)
- **Trạng thái:** Thiết kế đã duyệt, chờ lập plan

## 1. Bối cảnh và mục tiêu

Slide báo cáo giữa kỳ trình bày 4 cải tiến của PolyBookRAG so với BookRAG (VLDB 2026):

| Mã | Cải tiến | Trạng thái trong code |
|---|---|---|
| C1 | Contextual breadcrumbs + tóm tắt nút cha trước khi embed/rerank | Đã có, có cờ `enrich_context` |
| C2 | Đồng bộ ngôn ngữ tiếng Việt (tóm tắt, KG, câu trả lời) | Đã có, chưa có cờ |
| C3 | Tăng độ bền truy xuất (fallback mapping, section, lọc KG nhiễu) | Đã có, chưa có cờ |
| C4 | Triển khai cục bộ và pipeline chịu lỗi | Đã có |

Slide 20 nêu hạn chế lớn nhất: **chưa có số liệu định lượng**. Chưa có bộ câu hỏi cho sách tiếng Việt, và chưa so sánh baseline với PolyBookRAG.

**Mục tiêu của sub-project này:** tạo ra một bảng kết quả đáng tin cậy, gồm EM / F1 / LLM-judge Accuracy của 5 biến thể (`baseline`, `full`, `-C1`, `-C2`, `-C3`) trên khoảng 100 câu hỏi tiếng Việt thuộc 5 cuốn sách. Kết quả chia theo loại câu hỏi, kèm chi phí token/thời gian và tỷ lệ hoàn thành (dùng để đánh giá C4).

**Ngoài phạm vi:** các cải tiến mới như hybrid BM25 + vector, hay giảm phân rã quá mức của planner. Mỗi hướng này sẽ có spec riêng và dùng chính bộ đánh giá được xây ở đây.

## 2. Kiến trúc

```
 ① QA Builder        ② Feature Flags        ③ Ablation Runner       ④ Vi Evaluator + Report
 sinh + duyệt QA  →  cờ C1/C2/C3       →    build index + rag   →   EM/F1 + LLM-judge,
                     trong config/code       cho 5 biến thể          bootstrap, report.md
```

| Khối | File |
|---|---|
| ① QA Builder | `Scripts/vi_eval/book_stats.py`, `Scripts/vi_eval/generate_qa.py`, `Scripts/vi_eval/finalize_qa.py` |
| ② Feature Flags | `Core/configs/polybook_config.py`, `Core/utils/polybook_flags.py`, các điểm rẽ nhánh ở §4 |
| ③ Ablation Runner | `Scripts/vi_eval/run_ablation.py` |
| ④ Evaluator/Report | `Eval/utils/vi_eval.py`, `Scripts/vi_eval/report.py` |
| Test | `tests/test_polybook_flags.py`, `tests/test_vi_eval.py` |

## 3. Bộ QA tiếng Việt

### 3.1 Chọn sách

`book_stats.py` đọc cây đã build của 20 sách và in ra số trang, số section, số bảng, số hình, cùng tỷ lệ nút text có nội dung khác rỗng. Nhóm chọn **5 sách** theo các tiêu chí:
- thể loại đa dạng;
- ít nhất 2 sách có bảng hoặc hình;
- loại những sách MinerU đọc lỗi nặng (tỷ lệ nút text rỗng cao). Mục đích là để kết quả không bị chất lượng OCR làm nhiễu.

### 3.2 Phân bố câu hỏi (mỗi sách khoảng 20 câu)

| `question_type` | Số câu | Cách sinh |
|---|---|---|
| `single` | 9 | Chọn ngẫu nhiên 1 nút lá (text/bảng/hình). Câu hỏi chỉ trả lời được từ nút đó |
| `multi` | 5 | Chọn 2 nút ở hai section khác nhau, có chung thực thể hoặc chủ đề. Câu hỏi bắt buộc cần cả hai |
| `global` | 4 | Chọn 1 section và đặt câu hỏi dạng **COUNT hoặc LIST** (không dùng SUMMARIZE vì không chấm được bằng EM/F1) |
| `unanswerable` | 2 | Câu hỏi hợp chủ đề nhưng không có trong sách, đáp án `Not answerable` |

Mọi đáp án đều ngắn: số, tên, cụm từ, hoặc danh sách tối đa 5 mục.

### 3.3 Schema

Schema mở rộng từ MMLongBench để dùng lại `Eval/utils/mmlong_eval.py`:

```json
{
  "question": "Theo tác giả, bước đầu tiên của quy trình bán hàng là gì?",
  "answer": "Tìm kiếm khách hàng tiềm năng",
  "answer_format": "Str",
  "question_type": "single",
  "evidence_pages": "[12]",
  "evidence_sources": "['Pure-text']",
  "doc_uuid": "12-tuyet-ky-ban-hang-brian-tracy",
  "doc_path": "data/sach/12-tuyet-ky-ban-hang-brian-tracy.pdf",
  "source_node_ids": [143],
  "verified": false,
  "reviewer_note": ""
}
```

- `answer_format` ∈ {`Str`, `Int`, `Float`, `List`, `None`}. Câu `unanswerable` dùng `None`.
- `evidence_pages` đánh số từ 1, dạng chuỗi giống MMLongBench.
- `evidence_sources` ∈ {`Pure-text`, `Table`, `Figure`, `Layout`}.

### 3.4 Quy trình

1. **Sinh:** `generate_qa.py --doc <uuid>` sinh **dư gấp 2** (khoảng 40 câu/sách) vào `outputs/vi_qa/drafts/<doc_uuid>.json`. Model sinh mặc định là **Gemini** (hoặc Groq `llama-3.3-70b-versatile` qua `--provider groq`), khác model trả lời (model trả lời) để tránh thiên vị. Đầu vào là cây đã build (nội dung nút + `page_idx` + đường dẫn section).
   Với 4 draft `unanswerable` sinh dư mỗi sách, mỗi job dùng section trọng tâm (focus) khác nhau nên không bị trùng lặp.
2. **Duyệt tay:** Tân và Thiện chia sách cho nhau. Một câu đạt yêu cầu khi có bằng chứng đúng trang, đáp án không mơ hồ, và tiếng Việt tự nhiên. Người duyệt sửa trực tiếp trong JSON và đặt `verified: true`.
3. **Finalize:** `finalize_qa.py` thực hiện các việc sau:
   - lọc các câu có `verified: true`;
   - validate schema;
   - cảnh báo nếu phân bố của một sách lệch khỏi §3.2 quá ±1 câu ở bất kỳ loại nào;
   - chuyển `doc_path` thành đường dẫn tương đối;
   - xuất `cfg/sach_vi_qa_dataset.json` và `cfg/sach_vi_qa.yaml`.

## 4. Cờ tính năng

### 4.1 Cấu hình

Block mới ở gốc system config. Mặc định bật hết, nghĩa là mặc định chạy PolyBookRAG:

```yaml
polybook:
  c1_enrich_context: true
  c2_language_sync: true
  c3_robust_retrieval: true
```

- `PolyBookConfig` (pydantic) nằm trong `Core/configs/polybook_config.py` và được gắn vào `SystemConfig`.
- **Tương thích ngược:** nếu YAML có `rag.enrich_context` mà không có `polybook.c1_enrich_context`, giá trị cũ sẽ được map sang cờ mới kèm log cảnh báo. Nếu có cả hai, `polybook` được ưu tiên.
- Mọi chỗ trong code đều đọc cờ qua `polybook_flags(cfg)` trong `Core/utils/polybook_flags.py`. Không có chỗ nào tự đọc cờ theo cách riêng.

### 4.2 Điểm rẽ nhánh

| Cờ | Vị trí | Bật | Tắt (mô phỏng BookRAG gốc) |
|---|---|---|---|
| C1 | `Core/pipelines/vdb_index.py` `enrich_node_content` / `_resolve_enrich_context` | breadcrumb + tóm tắt nút cha ≤300 ký tự | chỉ nội dung gốc |
| C1 | `Core/rag/gbc_retrieval.py` `text_reranker`, `Core/rag/gbc_rag.py` (truyền `enrich_context`) | như trên | như trên |
| C2 | `Core/pipelines/tree_node_summary.py` (chỗ tính `lang_name`) | ngôn ngữ lấy từ `mineru.lang` | `"English"` |
| C2 | `Core/prompts/language_rule.py` `kg_language_rule()`, áp dụng cho các prompt KG | giữ nguyên quy tắc "same language" | sau `.format()`, hàm viết lại các quy tắc "same language" thành "Return output in English" / "MUST be written in English."; file template không đổi |
| C2 | `Core/pipelines/kg_extractor.py` (khối ép mô tả tiêu đề sang tiếng Việt, ~dòng 1217) | chạy | bỏ qua |
| C2 | `Core/rag/gbc_answer.py` `_language_instruction`, `Core/prompts/gbc_prompt.py` (`ITER_GENERATION_SYS_PROMPT` và prompt tương tự) | yêu cầu trả lời đúng ngôn ngữ câu hỏi | chuỗi rỗng |
| C3 | `Core/rag/gbc_rag.py` `_entity_map`: truy vấn lại VDB bằng tên thực thể thô | có | không |
| C3 | `Core/rag/gbc_rag.py` `_get_query_entity`: mapping rỗng → seed top-3 thực thể từ truy vấn | có | không |
| C3 | `Core/rag/gbc_rag.py` `llm_section_selection` và `_retrieve`: fallback về nút gốc | có | ngữ cảnh rỗng: khi tắt C3 mà không tìm được section/thực thể nào thì không gọi `get_GBC_info` (có guard), context truy xuất rỗng |
| C3 | `Core/pipelines/kg_extractor.py` `_is_noisy_entity` và `_normalize_relation_name` (trong `res_repair`) | lọc và chuẩn hoá | giữ nguyên |

### 4.3 Luôn bật (không đưa vào cờ)

- **Chống crash (thuộc C4):** bỏ qua kết quả VDB thiếu metadata (`gbc_rag._entity_map`); mặc định filter/`SUMMARIZE` khi plan global thiếu trường (`gbc_plan._process_global_query`). Nếu tắt các chỗ này thì pipeline crash chứ không chỉ cho kết quả kém hơn. C4 được đo bằng tỷ lệ hoàn thành (§6.3), không đưa vào ablation độ chính xác.
- **`_clean_kg_text` giữ dấu Unicode:** bộ làm sạch kiểu ASCII sẽ xoá sạch thực thể tiếng Việt, khiến baseline vô nghĩa. Đây là **giới hạn của thực nghiệm** và phải ghi trong báo cáo: baseline của chúng ta là "BookRAG + các sửa lỗi tối thiểu để chạy được trên tiếng Việt và mô hình cục bộ", không phải code gốc 100%.
- **Skyline fallback top-5** (`gbc_retrieval.skyline_filter`) có sẵn trong code gốc, nên giữ nguyên.

## 5. Ablation Runner

### 5.1 Biến thể

| Biến thể | C1 | C2 | C3 |
|---|---|---|---|
| `full` | ✓ | ✓ | ✓ |
| `-C1` | ✗ | ✓ | ✓ |
| `-C2` | ✓ | ✗ | ✓ |
| `-C3` | ✓ | ✓ | ✗ |
| `baseline` | ✗ | ✗ | ✗ |

Tên thư mục: `full`, `no_c1`, `no_c2`, `no_c3`, `baseline`.

### 5.2 Cây phụ thuộc và tái sử dụng index

```
MinerU extract ─┬─ tree+summary[C2=on] ─┬─ graph[C3=on] ─┬─ vdb[C1=on]  → full
                │                        │                └─ vdb[C1=off] → -C1
                │                        └─ graph[C3=off] ── vdb[C1=on]  → -C3
                └─ tree+summary[C2=off] ─┬─ graph[C3=on]  ── vdb[C1=on]  → -C2
                                         └─ graph[C3=off] ── vdb[C1=off] → baseline
```

Với mỗi sách: 1 lần extract, 2 lần tree, 4 lần graph, 5 lần vdb. Quy trình:

1. Build biến thể gốc của mỗi nhánh.
2. Copy thư mục kết quả của sách sang biến thể con.
3. Xoá các artifact của stage cần build lại và mọi stage phía sau (bao gồm status file tương ứng).
4. Chạy `main.py index --stage <tree|graph|vdb>`.

Danh sách tên artifact của từng stage được xác định trong plan, bằng cách xem layout `save_path` thật sau một lần build.

### 5.3 Bố cục thư mục

```
outputs/vi_ablation/
  configs/<variant>.yaml            # system config sinh tự động, có block polybook
  configs/<variant>_dataset.yaml    # working_dir = outputs/vi_ablation/<variant>/
  <variant>/<doc>/...               # index như layout hiện tại của main.py
  <variant>/<doc>/eval_<dataset_name>_gbc_<variant>/   # kết quả RAG; dataset_name = sach_vi_qa
  judge_cache.json
  run_status.json
  report.md, report.csv
```

### 5.4 CLI và hành vi

`python Scripts/vi_eval/run_ablation.py -c config/gbc.yaml --variants all --docs all --stages index,rag,eval [--dry-run]`

- **Tham số main.py:** `dataset_name = sach_vi_qa` (trường `dataset_name` của dataset YAML sinh ra). Runner luôn truyền `--num 1 --nsplit 1` (mặc định của main.py là 2/2) và chạy stage `vdb` với `--no-resume`.
- **Kiểm tra index:** sau mỗi bước index, runner xác minh index đầy đủ (`tree.pkl`, `graph_data*.json`, thư mục vdb). Biến thể con bị bỏ qua nếu index của biến thể cha chưa đủ hoặc bị lỗi; stage `tree` chỉ chạy cho biến thể gốc (`full`).
- **Resumable:** stage đã xong được bỏ qua nhờ status file sẵn có; câu hỏi đã có `result.json` cũng được bỏ qua (`Core/inference.py`).
- **Không dừng toàn bộ khi lỗi:** biến thể hoặc sách nào lỗi (kể cả lỗi của executor) thì ghi vào `outputs/vi_ablation/run_status.json`, rồi chạy tiếp phần còn lại.
- **`--dry-run`:** chỉ in kế hoạch copy/xoá và các lệnh sẽ chạy, không thực thi.

## 6. Đánh giá và báo cáo

### 6.1 `Eval/utils/vi_eval.py`

- Judge (Groq) làm cả hai việc trong **một lần gọi**: rút câu trả lời ngắn (`extracted`) và quyết định `correct`. EM/F1 được tính trên `extracted`, chấm theo `answer_format`.
- **Chuẩn hoá:** Unicode NFC, lowercase, bỏ dấu câu, gộp khoảng trắng. **Không bỏ dấu thanh.**
- **Quy đồng nghĩa "không trả lời được":** các cụm "không tìm thấy", "không có thông tin", "tài liệu không đề cập", "không được nhắc đến", "not answerable" đều quy về `Not answerable`. Danh sách đặt trong một hằng số và có test.
- **Phát hiện `Not answerable`:** đáp án chuẩn là Not-answerable chỉ khi `answer_format == "None"` hoặc đáp án bằng `Not answerable`. Câu trả lời của hệ thống chỉ tính là "không tìm thấy" nếu BẮT ĐẦU bằng một cụm đã biết, dài <= 15 từ và không chứa từ đối lập (nhưng/tuy/however/but).
- **LLM-judge (Groq):** đầu vào gồm câu hỏi, đáp án chuẩn và câu trả lời của hệ thống. Đầu ra là JSON gồm `extracted`, `correct` và `reason`. Kết quả được cache theo `sha256(model|question|gold|prediction)` (có cả model judge) trong `judge_cache.json`, ghi nguyên tử. Nếu Groq bị rate-limit thì chờ và thử lại, dùng logic rate-limit đã có trong `Core/provider/llm.py`.

Bộ ba model không trùng nhau: **sinh QA = Gemini**, **trả lời = gemma4:e4b**, **judge = Groq**.

### 6.2 `Scripts/vi_eval/report.py`

Báo cáo xuất ra `report.md` và `report.csv`, gồm:

1. **Bảng độ chính xác:** EM, F1, Judge-Acc theo từng biến thể × `{all, single, multi, global, unanswerable}`.
2. **Paired bootstrap:** 1000 lần lấy mẫu lại theo câu hỏi, seed cố định = 0. Báo cáo khoảng tin cậy 95% của Δ Judge-Acc giữa `full` và từng biến thể còn lại.
3. **Tỷ lệ "không tìm thấy"** trên các câu trả lời được (`question_type ≠ unanswerable`), theo từng biến thể.
4. **Chi phí:**
   - token và thời gian offline cho mỗi sách và mỗi stage;
   - bảng chi phí có cột `parent`; chi phí offline của biến thể con chỉ là phần rebuild tăng thêm (0 = tái sử dụng hoàn toàn);
   - mục "4b": chi phí offline theo (biến thể, sách), gồm thời gian tree/kg và token theo stage;
   - token và độ trễ trung bình cho mỗi câu hỏi (lấy từ `TokenTracker`, `token_cost.json`);
   - độ dài trung bình của nội dung embed khi C1 bật so với khi tắt.
5. **C4:**
   - tỷ lệ sách index thành công;
   - tỷ lệ câu hỏi có output khác rỗng;
   - bảng C4 gồm `rate_limit_retries`, `ollama_fallbacks`, `skipped_steps` và `failed_steps` (số dòng log WARNING/ERROR thật của các bước LLM/VLM thất bại; đếm dòng log chứ không đếm số lỗi duy nhất).

## 7. Kiểm thử

Repo chưa có test suite. Sub-project này thêm `pytest` và các test sau, tất cả **không gọi LLM**:

- **`tests/test_polybook_flags.py`:**
  - Với mỗi cờ: tắt và bật cho ra prompt hoặc nội dung khác nhau, đúng theo bảng §4.2. Test dùng tree/node giả.
  - Map tương thích ngược từ `rag.enrich_context`.
  - Mọi template KG có quy tắc ngôn ngữ đều được chuyển sang tiếng Anh khi C2 tắt.
- **`tests/test_vi_eval.py`:**
  - chuẩn hoá NFC và trường hợp dấu thanh;
  - quy đồng nghĩa `Not answerable`;
  - chấm điểm theo từng `answer_format`;
  - bootstrap ổn định khi dùng cùng seed.
- **Kiểm thử thủ công:**
  - `run_ablation.py --dry-run`;
  - **smoke run** 1 sách × 3 câu × 5 biến thể, chạy từ đầu đến cuối và có `report.md`.

## 8. Thứ tự thực hiện

1. Cờ C1/C2/C3 kèm test (§4, §7).
2. Build cây cho 20 sách, chạy `book_stats.py`, chọn 5 sách.
3. Sinh QA → duyệt tay → finalize (§3). Bước duyệt tay là việc của người, có thể làm song song với bước 4–5.
4. Viết Vi Evaluator kèm test (§6.1).
5. Viết Ablation Runner, chạy dry-run và smoke run (§5).
6. Chạy đầy đủ 5 biến thể × 5 sách và xuất report (§6.2).

## 9. Rủi ro

| Rủi ro | Giảm thiểu |
|---|---|
| Thời gian chạy cục bộ lớn (khoảng 12 phút tree+summary cho mỗi sách, chưa tính KG) | Tái sử dụng theo cây phụ thuộc; chỉ 5 sách; runner resumable |
| Quota Gemini/Groq khi sinh QA và khi judge | Cache judge; sinh QA theo từng sách; dùng logic chờ rate-limit sẵn có |
| ~100 câu là ít, chênh lệch có thể là nhiễu | Báo cáo khoảng tin cậy bootstrap, không kết luận khi khoảng tin cậy chứa 0 |
| Baseline không phải code gốc 100% | Ghi rõ trong báo cáo (§4.3) |
| `data/sach/` trên máy local hiện đang trống | Copy 20 PDF vào `data/sach/` trước bước 2. Dataset YAML/JSON do script sinh ra dùng đường dẫn tương đối với gốc repo, nên mọi lệnh phải chạy từ gốc repo. Runner kiểm tra `os.getcwd()` và báo lỗi sớm nếu chạy sai thư mục |

### 9.1 Giới hạn thực nghiệm

- Hiệu ứng C1 trong GBC đến từ bước rerank (`gbc_retrieval.text_reranker`), không phải từ `Tree_vdb` (GBC chỉ dùng `entity_vdb`). Do đó `no_c1` build lại vdb chỉ để giữ nhất quán, và "độ dài embed" trong báo cáo mô tả nội dung dùng khi rerank.
- Biến thể `no_c2` build lại cả cây (kể cả `pdf_refiner`/outline dùng LLM), nên nhiễu không tất định bị trộn lẫn với hiệu ứng C2.
- EM/F1 của `no_c2`/`baseline` bị ảnh hưởng bởi ngôn ngữ câu trả lời (judge không ép `extracted` cùng ngôn ngữ với đáp án chuẩn). Dùng Judge-Acc làm số chính.
- Nếu index của một sách trong một biến thể chưa hoàn tất, runner bỏ qua rag/eval của cả biến thể đó (và hậu duệ). Cách xử lý: chạy lại, hoặc loại sách đó bằng `--docs`.
- `failed_steps` đếm dòng log, không phải số bước thất bại duy nhất.
