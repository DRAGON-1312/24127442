# Tiền xử lý dữ liệu — Data Mining

**Sinh viên:** Cao Hoàng Long · **MSSV:** 24127442

Repository cá nhân: <https://github.com/DRAGON-1312/24127442>

GitHub Pages: <https://dragon-1312.github.io/24127442/>

Phase 1 has published the index. The current specification is **Design V3.4**.
Phase 2 is accepted, with approved G2 decisions, preparation and split/CV manifests.
**Phase 3 (Tabular EDA) is accepted and committed** at
`938d79c3bee118d59ce3921187c85fd5b1bda99e`.
**Checkpoint 4A.1 has passed technical review and awaits final documentation
verification.** Sections 4.4 onward have not been implemented.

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

## Phase 3 — Tabular EDA

`src/stats_utils.py` triển khai `little_mcar_test` và `vif_table`. Notebook 01
có lý thuyết, công thức, code, output và diễn giải cho mục 4.1–4.2. Bootstrap kiểm
tra nguồn raw, checksum, metadata và cấu trúc các hồ sơ Phase 2. Khi output thiếu
hoặc sai, notebook gọi lại các hàm acquisition/audit/preparation đã duyệt với cùng
G2, seed và phiên bản nguồn; cache hợp lệ được tái sử dụng. Sau bootstrap, EDA chỉ
đọc mẫu development và row_id trong manifest. G2 và dữ liệu/split hợp lệ giữ nguyên.

Artifact Phase 2 giữ metadata **V3.2** và `DESIGN_VERSION` không đổi: nội dung đã
duyệt của chúng không thay đổi dưới V3.4. Không đổi nhãn metadata hoặc tái tạo
split chỉ để khớp số phiên bản tài liệu; checksum, nguồn và G2 vẫn được kiểm tra.

Sau chuẩn bị có điều kiện và trước EDA, D2 đọc riêng cột nhãn trong phạm vi hàm
cục bộ để kiểm tra trực tiếp năm bộ số đếm dưới đây, kể cả khi tái sử dụng cache.
Sai bất kỳ số đếm nào sẽ báo `D2 integrity failure`, nêu expected/observed và dừng.
Chỉ số đếm tổng hợp được in; mẫu holdout không đi vào EDA hoặc chọn mô hình.

| Artifact | Dòng | Lớp 0 | Lớp 1 |
| --- | ---: | ---: | ---: |
| Credit clean | 32414 | 25326 | 7088 |
| Credit development | 25931 | 20261 | 5670 |
| Credit holdout | 6483 | 5065 | 1418 |
| IMDb development | 24904 | 12432 | 12472 |
| IMDb holdout | 24877 | 12405 | 12472 |

Kết quả trên 25.931 dòng development:

- Cả 7 biến số bác bỏ chuẩn sau BH. Luật mô tả gợi ý 5 Quantile(normal), 1 Robust
  (`loan_amnt`) và 1 Min-Max (`loan_int_rate`); chưa fit scaler cho mô hình.
- Không có cặp |r|>0,9. Tuổi/lịch sử tín dụng có Pearson 0,852544 và Spearman
  0,804890; không bỏ cột hoặc triển khai CorrelationFilter ở Phase 3.
- Thiếu thâm niên: 720 ô (2,776599%); thiếu lãi suất: 2.468 ô (9,517566%).
- Little gốc: d²=378,106231, df=17, p=6,917392e-70. Normal-score: d²=562,026845,
  df=17, p=1,539520e-108. Cả hai hội tụ 7 vòng, không suy biến; không ưu tiên bản
  nào. Cả hai bác bỏ MCAR chung, không chứng minh MAR/MNAR.
- 22 kiểm định chỉ báo thiếu được BH chung; 2 phép tự so không thể kiểm định được
  ghi rõ NaN. Thiếu thâm niên có 8/11 kiểm định đạt ngưỡng, nổi bật liên hệ thu nhập
  (rank-biserial −0,407584); thiếu lãi suất có 0/11, phù hợp với MCAR trong phạm vi
  các kiểm định bổ trợ, nhưng không chứng minh MCAR. Little toàn cục bác bỏ MCAR.
  Loan_status chỉ để chẩn đoán.
  Hai bảng chi-square (thâm niên × home ownership/grade) có ô kỳ vọng <5, được
  ghi rõ là hạn chế xấp xỉ, không tự gộp category hoặc thay kiểm định.

Năm kiểm thử Little đều đạt: MCAR 200 seed bác bỏ 12/200 (0,06); MAR p=1,897664e-248;
không thiếu trả df=0/p=NaN và cảnh báo; EM khớp mean/covariance ML, sai số tối đa
6,661338e-16; đổi thang giữ d² với sai khác 7,105427e-15. VIF trực giao=1 và phụ
thuộc tuyến tính=inf; VIF thực nghiệm trên ma trận đã tiền xử lý thuộc mục 4.6.

Xác minh: 24 ô code chạy tuần tự, không có output lỗi; 4 hình đã kiểm tra; 12 CSV
EDA giống từng byte giữa hai kernel mới offline, 0 lần gọi mạng/DNS. 49 file
raw/processed/split/kết quả Phase 2 giữ nguyên checksum. Đã đối chiếu độc lập BH,
rank-sum/U/effect size, chi-square/Cramér's V, tương quan và d²/df/p Little. Lượt
EDA sau chạy lại mất 5,504 giây (không gồm khởi tạo kernel). Local book build có
chương EDA đạt với warnings-as-errors; execute_notebooks vẫn off.

Kiểm tra lại F1/F2/F3/F5 ngày 03/12/2026 trên bản sao cô lập, với raw cache hợp lệ
và chặn socket/DNS cho toàn notebook: đầu ra trống **20,010 giây**, tái sử dụng
cache **10,802 giây**, khôi phục artifact lỗi **15,510 giây** (đều gồm khởi tạo
kernel). Lượt lỗi gồm CSV sai checksum, metadata sai seed/thiếu và CSV audit rỗng.
Cả ba lượt có **0 lần gọi mạng/DNS**, khớp SHA-256 của **62 file** đối chiếu, gồm
49 file dữ liệu/hồ sơ Phase 2, 12 CSV EDA và `.gitkeep`. Cache hợp lệ không đổi
mtime của dữ liệu/hồ sơ Phase 2. Notebook chính chạy lại **10,735 giây**, đủ
24 ô code, không có output lỗi; 5 kiểm thử Little và kiểm tra toán độc lập vẫn đạt.
Diễn giải Markdown đã bổ sung số đo, effect size và giới hạn giả định; công thức
`\rho=0.5` và liên kết DOI Little đã sửa và kiểm tra trong HTML build thành công.

Kiểm tra tuân thủ V3.4 (D2/D3/D5) ngày 03/12/2026: notebook chạy đầy đủ trên bản
sao thiếu output **17,507 giây**, cache hợp lệ **9,943 giây**, đều có 0 lần gọi
mạng/DNS. Mười ca cố ý sai (mất một dòng hoặc đổi một nhãn, cho từng artifact
trong năm artifact) đều bị `D2 integrity failure` chặn trước EDA. Checksum sidecar
của bản sao bị sửa cũng được cập nhật để chứng minh D2 kiểm tra nội dung, không
chỉ dựa vào metadata. Lượt cache hợp lệ không ghi lại dữ liệu/hồ sơ Phase 2.
Notebook chính chạy **10,073 giây**, 24 ô code tuần tự, không có output lỗi/stderr,
4 hình và đủ 5 kiểm thử Little đạt. Toàn bộ 62 file đối chiếu vẫn khớp từng byte;
các file dự án ngoài Notebook 01 và README không thay đổi trong đợt sửa này.
Các thời gian trên gồm khởi tạo kernel. Markdown sau hai ô kiểm chứng Little/VIF
diễn giải số đo thực tế và giới hạn suy luận; không thêm thí nghiệm hay đổi thuật toán.

Kết quả nằm trong `results/tabular_eda_*.csv`, được đăng ký trong `PHASE3_RESULTS`.
Chạy lại notebook bằng lệnh ở dưới từ repo root. Normal-score chỉ là kiểm tra
độ nhạy, không bảo đảm chuẩn đa biến; kết luận MCAR vẫn cần đọc cùng các giới hạn
giả định và effect size. Chưa triển khai Little/VIF nào cho holdout.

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

Notebook 01 contains the Phase 2 audit and accepted Phase 3 EDA. Notebook 02
contains Checkpoint 4A.1 shared infrastructure and Section 4.3 imputation.
Notebooks 03 and 04 remain empty skeletons; report.md has no content.
R5 đã xóa `data/manifest.json` rỗng; manifest IMDb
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

`book/_toc.yml` hiện có index và notebook 01. `only_build_toc_files: true` loại các khung chưa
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

## Hàm tự cài đặt theo V3.2

| File | Hàm/lớp theo V3 |
| --- | --- |
| `src/stats_utils.py` | `little_mcar_test`, `vif_table` |
| `src/tabular.py` | `BinaryEncoder`, `FrequencyEncoder`, `AttributeSelector` |
| `src/text.py` | `draw_wordcloud`, `train_word2vec`, `normalize_steps`; chỉ thêm `bpe_train` khi giảng viên không cho dùng tokenizers |

`little_mcar_test` và `vif_table` đã triển khai và kiểm thử ở Phase 3. Các hàm còn
lại thuộc các phase sau. Tải/chuẩn bị dữ liệu thuộc `src/data.py` từ Phase 2.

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


## Checkpoint 4A.1 — independent review fixes

**Status:** Technical review passed; awaiting final documentation verification.

Section 4.3 uses the accepted 25,931-row development population, seven numeric
features, one shared 17,832-cell mask, and the existing five manifest folds.
MICE remains selected exclusively by unrounded mean NRMSE: 0.718302529
(fold SD 0.035781323). The original uncached invocation took 42.577 seconds;
review-rerun timing and numerical comparisons are recorded in
`data/processed/full/phase4/review_fixes/full_rerun.json` and
`results/tabular_phase4_verification.csv`. No downstream F1 reselection is used.
Notebook 02 discusses weak gains for loan_int_rate/person_emp_length, variance
shrinkage, negative imputations, KNN-3 versus Mean, and convergence limitations.

Phase 2 FAST=False, V3.2 provenance, source revisions, G2 and manifests remain
unchanged. Missing raw data or partial IMDb caches invoke approved acquisition
in an isolated child, followed by staged preparation and selective restoration.
Credit source SHA-256 is byte-strict. IMDb accepts only the exact pinned LF/CRLF
CSV exports, with manifest checksums matching actual bytes. Generated textual
artifacts are checked with canonical LF content hashes and typed metadata,
so Git LF/CRLF conversion is accepted while genuine edits are rejected.
Valid accepted artifacts retain their bytes and mtimes. src/data.py is unchanged.

Use the pinned existing environment, from repository root:

```powershell
.venv/Scripts/python.exe -B -m src.tabular --verify --full
# Separate actual network acquisition, always in a new empty fixture:
.venv/Scripts/python.exe -B -m src.tabular --live
```

On Linux with the same pinned environment, use `python -B -m src.tabular` with
the same flags. The verifier source is retained in src/tabular.py, and accepted
scientific comparison contracts are in src/config.py; ignored historical scripts
are not required. The full verifier checks simulated LF/CRLF recovery, malformed
cache metadata, genuine corruption, arithmetic, leakage, deterministic smoke,
all 40 full method-fold evaluations, exact masks/folds/population, fresh kernels,
book builds with warnings-as-errors, git diff --check, and artifact preservation.
Generated verification data stays under the mode-specific Phase 4 directories.
The generated checkpoint TOC tests chapter 02 without changing book/_toc.yml.

Actual Kaggle/IMDb acquisition and simulated acquisition are reported separately.
The WSL Python available for this review has no pinned numerical dependencies:
native Linux full preparation/experiments were not run. LF/CRLF serializer cases
were simulated on Windows through unchanged Phase 2 functions. A separate native
Linux standard-library check verifies text contracts and strict Credit checksums:

```python
# Run with python3 in the repository on Linux; no analysis dependencies needed.
import ast, hashlib, json, runpy
from pathlib import Path
cfg = runpy.run_path('src/config.py')
node = next(n for n in ast.parse(Path('src/tabular.py').read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == 'canonical_text_sha256')
ns = {'Path': Path, 'hashlib': hashlib}
exec(compile(ast.Module(body=[node], type_ignores=[]), '<retained canonical helper>', 'exec'), ns)
base = Path('data/processed/full/phase4/review_fixes')
base.mkdir(parents=True, exist_ok=True)
for label, payload in [('lf', b'a,b\n1,2\n'), ('crlf', b'a,b\r\n1,2\r\n')]:
    (base / (label + '.txt')).write_bytes(payload)
assert ns['canonical_text_sha256'](base/'lf.txt') == ns['canonical_text_sha256'](base/'crlf.txt')
(base/'corrupt.txt').write_bytes(b'a,b\n1,3\n')
assert ns['canonical_text_sha256'](base/'lf.txt') != ns['canonical_text_sha256'](base/'corrupt.txt')
for name, expected in cfg['PHASE4_PHASE2_CANONICAL_HASHES'].items():
    assert ns['canonical_text_sha256'](name) == expected
assert hashlib.sha256(Path('data/raw/credit_risk/v1/credit_risk_dataset.csv').read_bytes()).hexdigest() == cfg['CREDIT_SHA256']
(base/'native_linux_text.json').write_text(json.dumps({'status':'PASS', 'scope':'native Linux text contracts only; not numerical recovery'}))
```

OPENBLAS_NUM_THREADS, OMP_NUM_THREADS, MKL_NUM_THREADS, BLIS_NUM_THREADS,
VECLIB_MAXIMUM_THREADS and NUMEXPR_NUM_THREADS are forced to 1 before numerical
imports in supported CLI/notebook entry points and recorded in cache identities.
Restart an existing kernel before running Notebook 02. No dependency or approved
experimental parameter changes, clipping, extra sampling or later sections are
introduced by these fixes.


## Manual verification evidence (six findings)

These six findings were manually recorded during the independent review fixes.
They are preserved separately from `results/tabular_phase4_verification.csv`,
which contains exactly the 11 reproducible automated verifier rows. The manual
findings are not additional automated PASS rows. No tests were rerun for these
final documentation corrections.

| Manual finding | Previously recorded evidence |
| --- | --- |
| `B1_actual_live_cold_acquisition` | Pinned Kaggle + IMDb acquired from network in empty fixture; 4 source files and 35 prepared/audit artifacts restored; see live_acquisition.json and live_final.log |
| `B2_native_Linux_text_contracts` | native Linux text contracts only; not numerical recovery; numerical recovery covered by LF/CRLF simulations only |
| `N5_existing_thread_settings_overridden` | Fresh child began with OPENBLAS/OMP=8; retained module forced all six settings to 1 |
| `N2_per_feature_interpretation` | Notebook reports rate/tenure NRMSE and VR, negative imputations, KNN-3 vs Mean, and preserves aggregate MICE criterion |
| `N3_convergence_limitations` | MICE iterations 5,5,4,4,6; posterior runs each 10 with early stopping disabled; no claim that zero warnings establishes convergence |
| `N6_README_status_and_reproduction_commands` | Corrected manual finding: the earlier row inaccurately asserted that README already reported Phase 3 as accepted and the current checkpoint status accurately. README still contained the stale statements that Phase 3 was uncommitted and Phase 4 was not implemented. R2 now states that Phase 3 is accepted and committed, and Checkpoint 4A.1 has passed technical review and awaits final documentation verification. The retained reproduction commands, Linux limitation and thread setup remain documented. This is manual documentation evidence. |

**Deferred to Phase 7:** native Linux numerical verification, cross-platform
numerical tolerance and staging cleanup. The historical native Linux text-only
check above is separate from the deferred numerical verification.


## Checkpoint 4A.2 ? Outlier detection and treatment (Section 4.4)

Implemented against the assignment, Design V3.5 and the approved Phase 4A
Implementation Specification, limited by the current request to Section 4.4.
The confirmed pre-existing deletion of the Phase 2?3 history was restored from
accepted HEAD 6d3e3b8. No other earlier README history was rewritten.

Full development: 25,931 rows, seven numeric features. Descriptive MICE +
StandardScaler is separate from fold-local treatment CV. Detection counts:
IQR 4,505 (17.373028%); Z-score 1,426 (5.499209%); IF at .01/.05/.1:
260 / 1,297 / 2,593; LOF at 10/20/50: 37 / 49 / 81; DBSCAN: 118 (0.455054%).
DBSCAN explicitly includes self in the 14-neighbour query, with linear 0.99
quantile eps=2.0375440089963037. Common space has 416 duplicate rows beyond
the first (832 participating rows, 25,515 unique points).

| Treatment | Mean F1-macro | Fold sample SD | Gap to maximum |
| --- | ---: | ---: | ---: |
| Keep | 0.781834620128 | 0.007997349164 | 0.002253089787 |
| Capping | 0.784087709915 | 0.007669032810 | 0 |
| Remove | 0.781050315340 | 0.009454461443 | 0.003037394575 |

**Selected: Keep**, the simplest method within 0.005 of the maximum unrounded
mean F1. Saved CSV values determine selection; displayed rounding does not.
All 15 treatment-folds preserve every validation row. Remove deletes 208
training rows per fold; retained class counts and Capping train/validation cell
counts appear in the CV CSV and Notebook 02. No correlation columns were dropped.
The first completed uncached full invocation measured 20.864 seconds on the
single-thread reference CPU setup. Full detector/CV warnings: zero. The complete
project's 90-minute runtime target remains unverified.

Notebook 02 contains executed theory/formulas, all rates, Jaccard and size bounds,
63 KS tests with one planned BH family, D/pi, k-distance curve, overlap matrices,
fold details, selection arithmetic and analytical Markdown. Nested before/after
samples invalidate ordinary independent-sample KS inference; BH does not repair
this. IF rates are imposed approximately by contamination; DBSCAN's high-quantile
heuristic tends toward about 1% noise or less. LOF auto uses offset -1.5. Jaccard
is bounded by set-size ratios. Remove uses IF and Capping uses IQR, so their F1
difference confounds detector and treatment. No verified anomaly labels exist.

Reproduce the full experiment or all checkpoint checks from repository root:

```powershell
.venv/Scripts/python.exe -B -m src.tabular --outlier --full
.venv/Scripts/python.exe -B -m src.tabular --outlier --verify --full
```

The verifier appends `4A2_` evidence to `results/tabular_phase4_verification.csv`
while retaining its eleven accepted rows. Tests cover independent scoring and
selection arithmetic, fit-ID leakage checks, X/y alignment, validation-row
preservation, empty branches, cache invalidation/corruption, deterministic
uncached smoke repetitions, isolated approved recovery, two fresh full kernels,
original/checkpoint TOC warnings-as-errors builds and `git diff --check`.
Heavy evidence and logs use `data/processed/{full,fast}/phase4/outlier/`; seven
approved `results/tabular_outlier_*.csv` files hold the full measured outputs.
Smoke results cannot overwrite these files or supply an accepted selection.

Accepted raw/prepared data, splits/folds, Phase 1?3 outputs and 4A.1 CSVs retain
bytes and mtimes; the original verification evidence is retained. Section 4.3
is validated and loaded without rewriting accepted experiment artifacts.
Native Linux numerical checks remain deferred to Phase 7 as previously recorded.
Checkpoint 4A.2 stops here for approval; Section 4.5 onward is not implemented.
No commit, push or publication has been performed.


## Checkpoint 4A.3 - Scaling (Section 4.5)

**Status: full technical verification complete; awaiting user approval.**
Accepted baseline: 038d144089ac643f03e03c616dd7eccf37209244. Upstream MICE and
Keep remain unchanged. Section 4.5 implements Standard, MinMax, Robust,
Quantile-uniform, Quantile-normal and Rule with original F0 manifest folds,
One-Hot and LogisticRegression(max_iter=2000, random_state=42). All Quantile
branches use n_quantiles=1000, subsample=None, random_state=42. No library,
holdout analysis or Section 4.6+ is introduced.

| Scaler | Full mean F1-macro | Fold sample SD | Gap to maximum |
| --- | ---: | ---: | ---: |
| Standard | 0.781834620128 | 0.007997349164 | 0.000000000000 |
| MinMax | 0.780452933233 | 0.007512461738 | 0.001381686894 |
| Robust | 0.781659628568 | 0.008147115038 | 0.000174991559 |
| Quantile-uniform | 0.750585842752 | 0.010145933555 | 0.031248777376 |
| Quantile-normal | 0.768376724839 | 0.009260786616 | 0.013457895289 |
| Rule | 0.772607597858 | 0.008942865034 | 0.009227022270 |

**Selected: Standard.** Its unrounded mean is 0.7818346201275137, the maximum;
the inclusive tolerance threshold is 0.7768346201275137. Standard, MinMax and
Robust qualify. Standard is the first in the approved simplicity order. The
Standard fold scores exactly match accepted 4A.2 Keep. No candidate is excluded.
All six variants complete five valid evaluations and preserve all 25,931
validation predictions per variant. No correlation column is dropped.

The user completed the full experiment locally in **10.407396399998106 seconds**
with all 36 descriptive/CV entries initially computed. Numeric warnings: **0**.
The original run metadata is retained in user_full_run.json. Later fresh-kernel
invocations reuse valid caches, and their elapsed times are separate. These
timings do not establish the complete-project 90-minute runtime target.

Descriptive analysis uses one full 25,931-row post-Keep population: class counts
20,261 / 5,670 are unchanged. All 42 median-centred Levene tests and effect ratios
are defined. BH covers one planned family of 42; 34 adjusted p-values are below
0.05 (five each for Standard, MinMax, Robust and Quantile-uniform; seven each for
Quantile-normal and Rule). Affine scalers preserve raw Levene p-values and
class-1/class-0 mean absolute median-deviation ratios, including Rule's affine
branches. Quantile transformations can change them. Significance and ratios near
1 do not establish predictive superiority; regularized LogisticRegression can
produce different F1 even under affine transformations with identical Levene
results. Fold SD is descriptive, not a significance test.

Descriptive and all five training-fold Rule fits agree: loan_amnt -> Robust,
loan_int_rate -> MinMax; the other five features -> Quantile-normal. Full normality
uses D'Agostino-Pearson and BH within each seven-feature family. All reject
normality. Reported zero p-values reflect floating-point underflow. Income's IQR
rate is below 5%, so skewness routes it to Quantile-normal; loan_amnt's rate is
above 5%, so Robust takes precedence. With accepted Keep, no treatment-induced
Rule switch is claimed. Capping/Remove could alter rates but are not rerun.
Seven violin figures use one persisted deterministic 5,000-ID sample; fitting,
Levene/normality and CV use all applicable rows. MICE uncertainty and source
provenance limit interpretation/generalization. Notebook 02 contains full theory,
formulas, measured tables, per-feature analysis, figures and limitations.

Full output files:

- results/tabular_scaling_levene.csv
- results/tabular_scaling_cv.csv
- results/tabular_scaling_choices.csv
- results/tabular_scaling_selection.csv

Heavy caches, prediction traces, shared IDs, progress.log, run.json and
verification logs remain under data/processed/full/phase4/scaling/.
User-run originals and finalization snapshots are retained there. Smoke evidence
remains explicitly provisional under data/processed/fast/phase4/scaling/ and in
seven 4A3_SMOKE_ verifier rows. It did not provide the full scaler selection.

Final verification validates all source/prepared/upstream/mode/code/environment
contracts, six variants, 30 scores, 42 Levene/BH tests and 5,000 shared IDs without
model fitting. It independently reconstructs F1 from confusion counts, means,
sample SDs, tolerance selection, Levene/effect/F-tail/BH arithmetic, Rule decisions
and fitting-population hashes. Prior valid smoke tests cover leakage, unseen and
extreme validation inputs, alignment, empty branches, undefined statistics,
invalid/default candidate handling, deterministic repeats and cache corruption/
invalidation/recovery; those valid experiments are not unnecessarily repeated.
Two fresh full notebook kernels reuse all 36 scaling entries. Original/checkpoint
TOCs build with warnings as errors, and git diff --check passes. All 15 accepted
imputation/outlier/scaling CSVs retain bytes. The 548 previously accepted files
and 108 user full-result/cache/prediction files retain bytes and mtimes; the 27
prior accepted/smoke verification rows remain an exact byte prefix. New full
acceptance evidence is appended as 4A3_FULL_ rows.

Read-only validation of saved full outputs, from repository root:

```powershell
Set-Location -LiteralPath 'C:\HCMUS\Data Mining\Preprocessing\24127442'
& .\.venv\Scripts\python.exe -B -u -X utf8 -m src.tabular --scaling --verify --full
```

Reproduce full technical acceptance using valid caches:

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 -c "from src.tabular import run_scaling_full_verification; run_scaling_full_verification()"
```

It executes two fresh full notebook kernels and both saved-output builds, checks
preservation and appends full verification evidence. It does not refit valid CV
entries. For an explicitly requested experiment on missing/invalid new caches,
use `.venv/Scripts/python.exe -B -u -X utf8 -m src.tabular --scaling --full`;
completed valid entries remain reusable. Do not delete accepted caches.

No specification blocker remains. Native Linux numerical checks and whole-project
runtime remain deferred to Phase 7 as previously documented. Stop at Checkpoint
4A.3 for approval. No commit, push, publication or Section 4.6+ is performed.
