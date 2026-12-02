# Tiền xử lý dữ liệu — Data Mining

**Sinh viên:** Cao Hoàng Long · **MSSV:** 24127442

Repository cá nhân: <https://github.com/DRAGON-1312/24127442>

GitHub Pages: <https://dragon-1312.github.io/24127442/>

Phase 1 đã xuất bản index thành công. Đặc tả hiện hành là **Design V3.2**, thay
V3.1. Phase 2B áp dụng các quyết định G2 sinh viên đã duyệt: chuẩn bị dữ liệu,
split/CV và chẩn đoán leakage trên development. Phase 2 đã được sinh viên phê
duyệt; chưa thực hiện Phase 3. Push Phase 2 chỉ chạy CI development, không deploy Pages.

## Dữ liệu và phạm vi

| Phần | Dữ liệu | Nguồn công khai | Cố định dữ liệu ở Phase 2 |
| --- | --- | --- | --- |
| (a) Bảng | Credit Risk Dataset; target `loan_status`, 7 thuộc tính số và 4 phân loại | [Kaggle version 1](https://www.kaggle.com/datasets/laotse/credit-risk-dataset/versions/1) | `laotse/credit-risk-dataset/versions/1`; SHA-256 CSV: `ce3c6d2167717bf1627d1c0c81cbccd28323cd4aa7b96d542599366d5ff6aac8` |
| (b) Văn bản | IMDb; hai nhãn cảm xúc; giữ train/test từ nguồn | [Hugging Face](https://huggingface.co/datasets/stanfordnlp/imdb) | Revision: `e6281661ce1c48d982bc483cf8a173c1bbeb5d31` |

Không làm ảnh hoặc chuỗi thời gian. Các bảng raw audit vẫn dùng file gốc; các bảng
`data_audit_phase2b_*.csv` mô tả dữ liệu đã chuẩn bị. `G2_DECISIONS` trong
`src/config.py` ghi rõ: bỏ trùng hoàn toàn, chỉ loại dòng thâm niên > tuổi, split
phân tầng 80/20 và CV 5-fold seed 42; intent_grade chỉ thử nghiệm ở 4.6; G2-5 chỉ
chẩn đoán trên development và không tự động bỏ cột. Revision mô hình
`sentence-transformers/all-MiniLM-L6-v2` phải được cố định trước khi sử dụng ở
Phase 6. Cần xác nhận của giảng viên về `tokenizers` và `sentence-transformers`
trước Phase 6 theo V3; việc có pin trong môi trường không thay thế xác nhận đó.

Nguồn Credit Risk trên Kaggle không cung cấp nguồn gốc, phương pháp thu thập hoặc
trích dẫn. Không khẳng định dữ liệu là thật hay mô phỏng; kết luận chỉ áp dụng cho
dataset này. `loan_grade` và `loan_int_rate` do bên cho vay gán, có thể phản ánh mô
hình rủi ro của bên cho vay. Giới hạn này cũng được ghi trong mục 3.1 notebook 01;
phải đưa vào report ở phase báo cáo.

## Phase 2B — Chuẩn bị theo V3.2

Thứ tự Credit Risk: giữ dòng đầu khi trùng hoàn toàn → loại dòng
`person_emp_length > person_age` → `train_test_split(test_size=0.2, stratify=y,
random_state=42)`. Không đổi giá trị của bất kỳ ô nào được giữ lại, không điền
khuyết hoặc xử lý ngoại lai khác. `row_id` giữ vị trí dòng trong raw CSV và không
được dùng làm thuộc tính mô hình. `intent_grade` chưa thêm vào dữ liệu cơ sở.

IMDb áp dụng đúng mục 3.2 trên train/test gốc, giữ `source_row_id` để truy vết.
Không bỏ trùng nội bộ test ngoài các text giao với train. CV của cả hai dataset
chỉ trên development: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.

Các file xử lý (Git ignore) được tái tạo từ raw:

- `data/processed/full/credit_clean.csv`, `credit_development.csv`, `credit_holdout.csv`.
- `data/processed/full/imdb_development.csv`, `imdb_holdout.csv`.
- `data/processed/credit_split.csv` (`row_id, split`) và `credit_cv_folds.csv`.
- `data/processed/imdb_split.csv` (`source_split, source_row_id, split`) và `imdb_cv_folds.csv`.

Mỗi file có `.meta.json` đi kèm, chứa FAST, SEED, thiết kế, nguồn/checksum/revision,
bước, tham số và SHA-256 output. Code luôn tái tạo từ raw, không đọc lại cache xử
lý chưa được kiểm tra metadata. Dùng `float_precision='round_trip'` nếu đọc lại
CSV số để giữ nguyên biểu diễn float đã lưu; cột ID là index, không phải feature.

G2-5 lưu AUC gốc theo giá trị tăng dần của 7 biến số trên các dòng không thiếu.
Với 4 biến phân loại, dùng tỷ lệ vỡ nợ unsmoothed tính out-of-fold 5-fold; category
chưa gặp dùng mean target của riêng train fold. Không dùng holdout, không đưa
intent_grade vào chẩn đoán này. Theo sửa R2, dùng `warning_auc = max(AUC, 1-AUC)`
và chỉ gắn cảnh báo khi `warning_auc >0,95`, để phát hiện cả hai chiều liên hệ;
không tự động bỏ cột.

Tái lập bằng lệnh notebook ở dưới, hoặc gọi `src.data.run_phase2b()` từ thư mục
gốc. Notebook còn chạy lại vào thư mục output tạm rỗng, chặn socket và DNS, so sánh
checksum và DataFrame để kiểm tra tái lập offline. Dừng trước EDA mục 4.1–4.2.

Kết quả thực đo Phase 2B (02/12/2026):

| Dữ liệu | Số dòng | Nhãn 0 | Nhãn 1 |
| --- | ---: | ---: | ---: |
| Credit Risk sạch | 32.414 | 25.326 | 7.088 |
| Credit development | 25.931 | 20.261 | 5.670 |
| Credit holdout | 6.483 | 5.065 | 1.418 |
| IMDb development | 24.904 | 12.432 | 12.472 |
| IMDb holdout | 24.877 | 12.405 | 12.472 |

- Đã bỏ 165 dòng trùng và 2 dòng thâm niên > tuổi, không đổi ô nào còn giữ.
  Credit vẫn có 11 thuộc tính, 7 số/4 phân loại; thiếu `loan_int_rate` là
  3.095 ô (9,548343%), thâm niên 887 ô (2,736472%). Cả hai dataset sau xử lý
  vẫn đạt điều kiện đề bài. Tuổi tối đa 144, 387 dòng lệch tỷ lệ được giữ lại.
- `intent_grade` vẫn có 42 tổ hợp, chỉ được duyệt cho mục 4.6; chưa thêm vào base.
  IMDb giữ 199 text trùng nội bộ test theo đúng mục 3.2.
- G2-5 trên development: không có cột `max(AUC, 1-AUC) >0,95`; warning AUC cao nhất là
  `loan_int_rate` 0,724286. Không tự động loại cột; đây không phải chứng minh
  rằng dữ liệu không có leakage.
- 30 kiểm tra isolation/coverage/stratification đạt; 3 CSV raw và manifest IMDb
  đang dùng giữ nguyên SHA-256. R3 đã đối chiếu nội dung trước khi xóa cache dư;
  bản raw integrity hiện theo dõi 4 file này thay vì các artifact tải trung gian.
  Các CSV đã lưu đọc lại khớp từng ô và các fold tái tạo đúng từ seed 42.
- Notebook có 13 ô code chạy tuần tự, không có output lỗi. Lượt chuẩn bị trong
  notebook mất 2,880 giây. Lần chạy offline vào output mới có 0 lần gọi socket/DNS;
  5 DataFrame khớp chính xác, 27 checksum CSV/metadata/report khớp.
- Bằng chứng ở `data_audit_phase2b_*.csv`; toàn bộ 27 CSV audit bắt buộc có đủ.
  `git diff --check` đạt; không đổi dependencies.

Kiểm tra sau sửa R1–R5: 20 ca kiểm thử gate workflow đạt; development không xuất
bản, final vẫn chặn các bản thiếu output, sai FAST/count, thiếu CSV/chương/report
hoặc có output lỗi. Cảnh báo AUC chiều nghịch được kiểm thử với AUC=0 → warning
AUC=1. Đã xóa 12 artifact tải dư/metadata stale (42.211.746 byte), sau khi đối
chiếu nội dung ZIP/Parquet với CSV raw. Ba CSV nguồn và manifest IMDb đang dùng
giữ nguyên checksum; 9 CSV xử lý/split/CV giống từng byte với trước khi sửa.
Provenance, raw integrity và metadata dùng đường dẫn POSIX tương đối với repo.
Notebook 13 ô code, replay offline và build local đều đạt. Sau push, kiểm tra
workflow development thành công, bước upload/deploy bị bỏ qua và Pages giữ nguyên.

## Hồ sơ Phase 2A trước phê duyệt G2

Trạng thái Phase 2A: đã tải, kiểm tra và lưu audit cả hai dataset trong
`results/data_audit_*.csv`, có output trong notebook 01. Lỗi ban đầu
`datasets==3.2.0: ExpectedMoreSplitsError: {'unsupervised'}` đã được xử lý bằng
**phương án sinh viên duyệt ngày 02/12/2026**: `load_dataset(..., streaming=True)`
chỉ train/test, đọc hết và kiểm tra trực tiếp đủ 25.000 dòng mỗi split, schema,
nhãn và missing/empty text. Không đổi nguồn/revision, không tắt verification,
không tải hoặc dùng unsupervised. `data_audit_imdb_status.csv` ghi trạng thái hoàn tất.

Chạy lại phần kiểm tra trong notebook bằng môi trường đã cài:

```powershell
& .\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace book/01_EDA_tabular.ipynb
```

`src/data.py` cung cấp `acquire_credit_risk`, `audit_credit_risk`, `acquire_imdb`,
`audit_imdb` và `run_acquisition_and_audit`. Sau lần tải đầu, đọc lại CSV nguyên
trạng đã kiểm tra checksum từ `data/raw/`; audit có thể chạy lại offline. Không
lưu split ở Phase 2A; Phase 2B hiện có `run_phase2b()` để tạo các file nêu trên.

Kết quả đo Phase 2A:

- Credit Risk: 32.581 dòng, 11 thuộc tính + target; G2-1 đạt. `loan_int_rate` thiếu
  3.116 ô (9,563856%); `person_emp_length` thiếu 895 ô (2,747000%); các cột còn lại
  không thiếu. Có 165 dòng trùng sau dòng đầu, không có nhóm cùng thuộc tính khác nhãn.
- Vỡ nợ: 7.108/32.581 (21,816396%); chỉ để so sánh, sau bỏ trùng giả định là
  7.089/32.416 (21,868830%). Chưa áp dụng phương án bỏ trùng.
- Bất thường: tuổi tối đa 144, thâm niên tối đa 123; 2 dòng thâm niên > tuổi,
  0 dòng thu nhập ≤0; 388 dòng sai lệch tỷ lệ khoản vay/thu nhập quá 0,01.
  Các phân vị và top-10 giá trị phân biệt mỗi biến nằm trong CSV audit; chưa xử lý.
- Cardinality bốn cột phân loại: 4, 6, 7, 2 theo thứ tự ở `CREDIT_CATEGORICAL`.
  Có 42 tổ hợp `intent_grade`, đáp ứng điều kiện >20 nhưng chưa thêm vào dữ liệu.
- IMDb: train/test đều 25.000 dòng, mỗi nhãn 12.500; không thiếu hoặc rỗng text,
  không thiếu nhãn. Train có 96 text trùng sau dòng đầu; test có 199 text trùng
  nội bộ (chỉ báo cáo và giữ nguyên); 123 dòng test xuất hiện trong train.
  Dedupe theo mục 3.2 trong bộ nhớ còn 24.904 train và 24.877 test, không lưu split.

Tại thời điểm Phase 2A, G2-2 đến G2-4 còn chờ duyệt và G2-5 được hoãn. Các mục này
đã được sinh viên phê duyệt và thực hiện trong Phase 2B theo phần trên.

Kiểm tra cuối: đủ 17 CSV audit; notebook 01 chạy offline có 10 ô code với
execution_count tuần tự, không có output lỗi và ô đầu in `FAST=False`.
Lượt thu thập/audit hoàn tất mất 17,497 giây; audit chạy lại từ raw cache trong
notebook mất 0,985 giây. Checksum và DataFrame gốc không đổi; kiểm thử phát hiện
file Credit Risk hoặc IMDb cache sai checksum đều đạt. Không cài thêm thư viện,
không tạo file trong `data/processed/`, không stage, commit hoặc push Phase 2A.

```text
24127442/
├── .github/workflows/deploy.yml
├── .gitignore
├── .python-version
├── README.md
├── requirements.txt
├── constraints.txt      # Pin dependency bắc cầu tương thích
├── book/
│   ├── _config.yml
│   ├── _toc.yml
│   ├── index.md
│   ├── 01_EDA_tabular.ipynb
│   ├── 02_preprocessing_tabular.ipynb
│   ├── 03_EDA_text.ipynb
│   ├── 04_preprocessing_text.ipynb
│   └── report.md
├── src/                 # Phase 2: config.py và data.py; chỉ 5 file V3.2 được phép
├── results/             # CSV nhỏ được commit ở các phase thí nghiệm
└── data/
    ├── raw/             # Không commit
    └── processed/       # Không commit; cache fast/ và full/ tách biệt
```

Notebook 01 có phần audit và chuẩn bị Phase 2A/2B; ba notebook khác vẫn là khung
rỗng và report chưa có nội dung. R5 đã xóa `data/manifest.json` rỗng; manifest IMDb
đang dùng trong `data/raw/imdb/<revision>/manifest.json` được giữ nguyên.
Các khung ảnh/chuỗi thời gian cũ đã được xác nhận rỗng trước khi bỏ để khớp V3.
Nguồn dữ liệu và cache nằm trong `data/raw/`, được Git ignore. Chỉ các CSV audit
nhỏ trong `results/` được đưa vào bàn giao; split và dữ liệu sạch nằm trong
`data/processed/` và không đưa vào Git.

## Cài đặt trên Windows (PowerShell)

Dùng **Python 3.11**, môi trường 64 bit. Lần thiết lập này dùng Python 3.11.9
trong `.python311/`, không thay đổi PATH hệ thống. Máy khác có Python 3.11 có thể
thay lệnh tạo venv bằng `py -3.11 -m venv .venv`.

```powershell
# Chạy từ thư mục gốc repository 24127442.
& .\.python311\python.exe -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe --version
```

Không cần activate hay đổi ExecutionPolicy: gọi trực tiếp Python của `.venv`.
Chọn `.venv\Scripts\python.exe` làm kernel trong trình soạn thảo notebook.
Các gói trực tiếp đều được pin `==`; dependency bắc cầu do pip giải quyết và có
thể thay đổi theo thời điểm/nền tảng. `constraints.txt` khóa `pyarrow==18.1.0`,
dependency của `datasets`: bản 26.0.1 đã gây lỗi import vì yêu cầu NumPy ≥2,
trong khi môi trường tham chiếu dùng NumPy 1.26.4. Không import trực tiếp thư viện ngoài danh
sách V3. CI chỉ cài công cụ build vì không chạy lại notebook.

## Build index ở Phase 1

```powershell
& .\.venv\Scripts\jupyter-book.exe build book/ --all --warningiserror --keep-going
Start-Process .\book\_build\html\index.html
```

`book/_toc.yml` hiện chỉ có index. `only_build_toc_files: true` loại các khung chưa
có nội dung khỏi build. `execute_notebooks: 'off'` giữ đúng V3: book dùng output
đã lưu, không chạy thí nghiệm trong CI. Cấu hình này theo
[Jupyter Book v1](https://jupyterbook.org/v1/content/execute.html).

## Triển khai index lên GitHub Pages

Thực hiện sau khi đã duyệt diff và cho phép commit/push:

1. Vào repository **Settings → Pages → Build and deployment → Source → GitHub Actions**.
2. Push thông thường chỉ chạy chế độ `development`: kiểm tra cấu trúc và build
   preview, không upload Pages artifact, không chạy deploy. Cho phép commit các
   notebook chưa có output hoặc còn trong quá trình phát triển.
3. Chỉ khi cần xuất bản, vào **Actions → Build and deploy Jupyter Book → Run workflow**,
   chọn `publication_stage=setup` cho bộ khung Phase 1 hoặc `final` cho bản hoàn chỉnh.
   `setup` bị chặn trên repository hiện tại vì đã có nội dung Phase 2.
4. Theo dõi workflow; job `deploy` chỉ chạy khi kiểm tra xuất bản thành công.
   Repository variable `PUBLICATION_STAGE` cũ không còn điều khiển workflow.
5. Mở <https://dragon-1312.github.io/24127442/>, kiểm tra trang có tiêu đề
   **Tiền xử lý dữ liệu**, tên **Cao Hoàng Long — MSSV 24127442** và ghi chú Phase 1.
   Xác nhận URL công khai trả HTTP 200 và các tài nguyên hiển thị đúng.

Workflow dùng `actions/upload-pages-artifact` và `actions/deploy-pages`, theo
[hướng dẫn GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).
Không cần nhánh `gh-pages` hay token cá nhân trong repo. Nếu cấu hình Pages hoặc
quyền repository chặn deploy, báo lỗi thực tế trước khi đổi thiết kế.

## Quy trình xuất bản cuối theo V3 (Phase 7)

Mặc định mọi push là `development`, không xuất bản. Chạy workflow thủ công và chọn
`final` để yêu cầu xuất bản; tất cả kiểm tra FAST, output lỗi, execution_count,
CSV bắt buộc, mục lục và report vẫn được giữ nguyên. `setup` chỉ được phép với
bốn notebook rỗng, report rỗng, không có mã triển khai/CSV và mục lục chỉ có index.
Không dùng development hoặc setup để bỏ qua kiểm tra bản cuối.

Các phase sau phải bổ sung đúng `src/config.py`, `data.py`, `stats_utils.py`,
`tabular.py`, `text.py`. Trong `config.py`, khai báo `FAST` và danh sách đầy đủ
`REQUIRED_RESULTS` chứa đường dẫn `results/*.csv` bắt buộc. Danh sách phải được
chốt theo các thí nghiệm V3; không tự suy đoán tên file ở Phase 1. Trước xuất bản:

1. Hoàn thiện bốn notebook và report; thêm cả năm chương vào `_toc.yml`.
2. Đặt `FAST=False`, cố định seed 42, checksum/revision và tham số V3.
3. Xác minh đường dẫn cache `data/processed/full/` trong repo trước khi xóa cache;
   chạy lại từ đầu theo thứ tự 01 → 04, mỗi notebook tự tạo lại dữ liệu cần thiết.
4. Chạy từng lệnh dưới đây từ thư mục gốc; chọn kernel của môi trường `.venv`.
5. Build local; kiểm tra mọi output, ghi runtime thực đo. Mục tiêu 90 phút trên CPU
   chưa được xác minh ở Phase 1.
6. Commit notebook có output và CSV bắt buộc, push, xác nhận CI development rồi
   chạy workflow thủ công với `publication_stage=final`. Kiểm tra deploy và toàn
   bộ chương trên Pages. Giữ link ổn định đến hết kỳ chấm điểm.

```powershell
& .\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace book/01_EDA_tabular.ipynb
& .\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace book/02_preprocessing_tabular.ipynb
& .\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace book/03_EDA_text.ipynb
& .\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace book/04_preprocessing_text.ipynb
& .\.venv\Scripts\jupyter-book.exe build book/ --all --warningiserror --keep-going
```

Chế độ final trong CI từ chối output lỗi, ô code không rỗng có execution_count thiếu hoặc không tuần
tự từ 1, ô đầu không in đúng dòng `FAST=False`, config FAST sai, thiếu CSV bắt buộc,
thiếu chương hoặc report rỗng. CI build từ output đã commit. CPU là môi trường
tham chiếu; CUDA chỉ dùng cho Word2Vec/Sentence Transformer theo V3, kết quả GPU
có thể lệch nhỏ ở chữ số cuối.

## Hàm tự cài đặt ở các phase sau

| File | Hàm/lớp theo V3 |
| --- | --- |
| `src/stats_utils.py` | `little_mcar_test`, `vif_table` |
| `src/tabular.py` | `BinaryEncoder`, `FrequencyEncoder`, `AttributeSelector` |
| `src/text.py` | `draw_wordcloud`, `train_word2vec`, `normalize_steps`; chỉ thêm `bpe_train` khi giảng viên không cho dùng tokenizers |

Chưa cài đặt các hàm này ở Phase 1. Tải dữ liệu thuộc `src/data.py` từ Phase 2.

## Lệnh Git đề xuất (chỉ chạy khi được duyệt)

```powershell
git status --short --branch
git diff --check
git diff --stat
git diff
git add -- .gitignore .python-version README.md requirements.txt constraints.txt .github/workflows/deploy.yml book/_config.yml book/_toc.yml book/index.md book/01_EDA_tabular.ipynb book/02_preprocessing_tabular.ipynb book/03_EDA_text.ipynb book/04_preprocessing_text.ipynb results/.gitkeep
git add -u -- book/03_temporal_preprocessing.ipynb book/04_EDA_image.ipynb book/05_preprocessing_image.ipynb book/06_text_preprocessing.ipynb
git diff --cached --stat
git diff --cached
git commit -m "Set up V3 Python environment and initial Jupyter Book deployment"
git push origin main
```

Không dùng `git add .`: không đưa raw/processed data, venv, runtime cục bộ hoặc
output build vào Git. Commit Phase 2 chỉ gồm code, notebook, README, workflow và
27 CSV audit; các split và dữ liệu xử lý được tái tạo từ raw theo nguồn đã pin.

## Kết quả kiểm tra Phase 1 — 02/12/2026

- Python 3.11.9, kernel `python3` trỏ đến `.venv`; import offline đủ 18 gói đã pin.
  Kiểm tra import mất 7,20 giây; `TargetEncoder`, `imblearn.Pipeline` khả dụng;
  tensor PyTorch tính tổng `[1, 2, 3]` được 6; `torch.cuda.is_available()` là False.
- `python -m pip check`: `No broken requirements found.` Lần import đầu phát hiện
  lỗi pyarrow 26.0.1/NumPy 1.26.4; đã khắc phục bằng constraint 18.1.0 và kiểm tra lại.
- `jupyter-book build book/ --all --warningiserror --keep-going`: exit 0,
  `build succeeded`; lệnh mất khoảng 4,65 giây. Chỉ build index, loại năm file ngoài TOC.
- Script kiểm tra publication lấy trực tiếp từ workflow: setup đạt trên repo thật;
  final bị chặn vì chưa có config. Fixture tạm đạt nhánh final hợp lệ và bị chặn
  đúng khi có error output, count null/sai, FAST=True hoặc thiếu CSV. Fixture đã xóa.
- `git diff --check` đạt; index Git chưa được stage; HEAD vẫn là `17894f8`.
- URL Pages trả **HTTP 404** lúc **19:38:01 ngày 02/12/2026 (Asia/Saigon)**.
  Workflow chưa chạy trên GitHub; Phase 1 **chưa hoàn tất** cho đến khi index công
  khai trả HTTP 200 và nội dung được xác minh sau commit/push được phê duyệt.

Chưa xác minh môi trường Linux của Actions, thí nghiệm, runtime toàn bộ notebook
hoặc kết quả mô hình. SHA-256/revision dữ liệu thuộc Phase 2; xác nhận thư viện và
revision mô hình thuộc Phase 6. Không có dữ liệu được tải trong Phase 1.
