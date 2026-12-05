# Tiền xử lý dữ liệu — Data Mining

**Sinh viên:** Cao Hoàng Long · **MSSV:** 24127442

Repository cá nhân: <https://github.com/DRAGON-1312/24127442>

GitHub Pages: <https://dragon-1312.github.io/24127442/>

Phase 1 has published the index. The authoritative implementation specification is **Design V3.6**, officially approved and frozen.
Phase 2 is accepted, with approved G2 decisions, preparation and split/CV manifests.
**Phase 3 (Tabular EDA) is accepted and committed** at
`938d79c3bee118d59ce3921187c85fd5b1bda99e`.
**Phase 4A Sections 4.3-4.5 are officially accepted**, following Claude Code's
final independent **ACCEPT** recommendation as communicated by the student.
Checkpoint commits are `6d3e3b8` (4A.1), `038d144` (4A.2) and `2f456a3` (4A.3).
Phase 4A closeout is committed at `57cc48b`; push and CI completion are
confirmed by the student. V3.6's older pending-closeout status is historical. MICE, Keep and Standard remain selected. Cooperlake is the canonical
exact scientific reference; tested Haswell execution and scientific-conclusion
stability are accepted under the approved profile-specific policy. Comprehensive
cross-hardware numerical equivalence remains **NOT_CERTIFIED**; all 536 differences,
including 76 KNN-related fields, remain disclosed. The Section 4.4 candidate-
exclusion/schema gate **G-01 / OPEN_PRE_PHASE4B is RESOLVED** by the isolated
verification documented below. Section 4.6 full execution and scientific verification are complete (F1-E1);
scientific closeout is submitted for student acceptance;
Section 4.7 onward is not implemented.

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
3. Preserve accepted scientific CSVs, valid caches and reviewed notebook outputs.
   Verify regeneration in isolated clones/fixtures; do not clear main caches.
4. Use the appropriate pinned kernel in the isolated clone, retain regenerated
   results separately and review integrity/numerical evidence before promotion.
5. Build local; kiểm tra mọi output, ghi runtime thực đo. Mục tiêu 90 phút trên CPU
   chưa được xác minh ở Phase 1.
6. Propose result/output changes only after explicit review and approval. Retain
   immutable accepted baselines; commit/push and final workflow dispatch remain
   separate student-authorized publication actions. After authorization, confirm
   development CI, dispatch `publication_stage=final`, verify deployment/all
   chapters on Pages and retain the stable link through grading.

```powershell
# Build saved, reviewed outputs; execute only in an isolated clone.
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

**Status: accepted.** The following checkpoint record is historical; final Phase 4A
independent acceptance and its approved limitations are recorded in the closeout report.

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
which originally contained 11 reproducible automated verifier rows at this
checkpoint and now includes later append-only verification/acceptance evidence. The manual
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
staging cleanup and unrelated native Linux numerics. Windows cross-hardware
numerical reporting is addressed by B2 below. The historical native Linux text-only
check above is separate from the deferred numerical verification.


## Checkpoint 4A.2 — Outlier detection and treatment (Section 4.4)

Implemented against the assignment, Design V3.5 and the approved Phase 4A
Implementation Specification, limited by the current request to Section 4.4.
The confirmed pre-existing deletion of the Phase 2–3 history was restored from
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

Accepted raw/prepared data, splits/folds, Phase 1–3 outputs and 4A.1 CSVs retain
bytes and mtimes; the original verification evidence is retained. Section 4.3
is validated and loaded without rewriting accepted experiment artifacts.
Native Linux numerical checks remain deferred to Phase 7 as previously recorded.
Checkpoint 4A.2 is accepted at `038d144`; Section 4.5 was subsequently accepted
at `2f456a3`. These are historical checkpoint records. Phase 4B was unimplemented at that checkpoint;
Section 4.6 is now fully executed and verified below, pending closeout acceptance,
and the former Section 4.4 `OPEN_PRE_PHASE4B` task is resolved by G-01 below.


## Checkpoint 4A.3 - Scaling (Section 4.5)

**Status: accepted at `2f456a3`, with final Phase 4A independent ACCEPT confirmed.**
Accepted baseline: 038d144089ac643f03e03c616dd7eccf37209244. Upstream MICE and
Keep remain unchanged. Section 4.5 implements Standard, MinMax, Robust,
Quantile-uniform, Quantile-normal and Rule with original F0 manifest folds,
One-Hot and LogisticRegression(max_iter=2000, random_state=42). All Quantile
branches use n_quantiles=1000, subsample=None, random_state=42. This historical checkpoint introduced no new library,
holdout analysis or Section 4.6+ implementation.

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
Set-Location -LiteralPath (git rev-parse --show-toplevel)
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

Phase 4A is officially accepted within the approved profile-specific scope.
Native Linux numerical checks and whole-project runtime remain deferred to Phase 7.
The Section 4.4 candidate-exclusion/schema conflict (`OPEN_PRE_PHASE4B`) is resolved by G-01 below;
Section 4.6 is now fully executed and verified below; Section 4.7+
is unimplemented. No commit, push or publication is performed by this task.


## Phase 4A independent-review fixes (F1-F7)

F1-F2: Notebook 02 calls the approved reconstruction and outlier runners in its
active experiment mode. Missing or invalid artifacts are regenerated; valid cache
entries are checked against current dependencies, schema and payload SHA-256.
Printed hit counts reflect actual decisions. Scientific comparisons exclude only
`compute_seconds` and `seconds`; scores are not rounded. Valid accepted main
result CSVs retain their original bytes and timings.

F3: targeted fixtures verify eligible estimator-specific candidate exclusions,
all five terminal fold records and stopping when the default candidate fails.
The original no-exclusion full runs did not verify the Section 4.4 failure branch.
G-01 now verifies it end to end in an isolated full-mode fixture. Leakage,
alignment, schema, integrity and infrastructure failures stop execution. F4 repairs mathematical text. F5-F6 add measured violin, KS/BH
and Jaccard interpretation. F7 updates the design and implementation status.
MICE, Keep and Standard, all parameters, data values, manifests and selection
rules remain unchanged. Phase 4B is not implemented; Phase 7 deferrals remain.

Fixture evidence is appended to `results/tabular_phase4_verification.csv` with
`P4_REVIEW_` names. Detailed local logs are under
`data/processed/fast/phase4/review_fixes/`. Reproduce only the isolated smoke and
corruption checks with:

```powershell
Set-Location -LiteralPath (git rev-parse --show-toplevel)
& .\.venv\Scripts\python.exe -B -u -X utf8 -c "from src.tabular import run_review_fix_verification; run_review_fix_verification()"
if ($LASTEXITCODE -ne 0) { throw 'Review fixture verification failed' }
```

### B1 output synchronization and B2 numerical portability

Notebook 02 saved outputs were synchronized from the successful `b2_full_default`
after checking identical code-cell sources and matching configuration/module and
reconstruction, outlier and scaling runtime-source fingerprints. All 16 code-cell
outputs, execution counts and execution metadata match this full run. The initial
reconstruction output shows 0/40 hits; all three Active OpenBLAS lines and the
NUMERICAL_REPORT line are retained. Obsolete approval/process prose was removed, and local absolute paths
are excluded from published outputs. Scientific values and figures are retained.

Three separate contracts apply:

1. **Artifact integrity:** cache identities, completion status, SHA-256, schema,
   manifests and row/label alignment remain strict. Cache identities include the
   actual NumPy and SciPy OpenBLAS core names, library hashes and thread counts.
   An environment variable alone is not proof that a requested kernel is active.
2. **Exact science:** `verify_exact_scientific_results()` compares regenerated full
   tables to the accepted scientific contracts without rounding or tolerance,
   excluding only `compute_seconds` and `seconds`. For exact repeated-run checks,
   pass two regenerated result directories as `directory` and `reference`.
3. **Hardware portability:** normal execution saves actual regenerated tables to
   `data/processed/full/phase4/generated_results/`, preserving accepted `results/`
   CSVs. Every changed metric, method/fold/feature, baseline/regenerated value and
   absolute/relative difference is reported in `numerical_review/differences.csv`.
   Its summary is `EXACT_MATCH` or **REVIEW_REQUIRED**. No nonzero difference is
   automatically accepted, however small or whether selections remain unchanged.
   No numerical tolerance was inferred from the observed Haswell differences.

`scientific_result_identity` and `write_csv` use the same schema/exact-versus-report
policy. Baseline references cannot be silently overwritten. The strengthened
`verify_review_clone()` reconstructs all 15 tables directly from regenerated
cache payloads, prediction traces, masks and manifests, verifies scientific domains
and independently recomputes selections. Baseline copies cannot supply a passing
regenerated-evidence verdict. Existing independent arithmetic bounds are internal
consistency checks, not cross-hardware baseline acceptance tolerances.

### Approved Phase 4A profile-specific scientific acceptance policy

The student explicitly approved this policy after reviewing the two completed full
cold-clone runs and all 536 changed fields. It supersedes historical statements
that these runs or this policy approval were pending. Historical verification rows
and raw numerical reports remain unchanged.

| Acceptance axis | Default / Cooperlake | Forced Haswell |
| --- | --- | --- |
| Execution and artifact integrity | PASS | PASS |
| Scientific invariants and independent selections | PASS | PASS |
| Scientific-conclusion stability | Accepted canonical reference | Accepted for this tested profile |
| Exact scientific comparison to canonical reference | EXACT_MATCH: all 15 tables, 0 differences | REVIEW_REQUIRED: 536 changed fields |
| Comprehensive cross-hardware numerical equivalence | Not certified by this two-profile comparison | Not certified |

Binding scope and safeguards:

1. **Canonical reference:** accepted `results/tabular_*.csv` scientific tables
   remain immutable Cooperlake references. Exact scientific verification excludes
   only `compute_seconds` and `seconds`; no rounding or numerical tolerance is added.
2. **Tested execution portability:** the completed Windows/pinned-environment
   Cooperlake and Haswell runs are accepted for execution portability and verified
   stability of scientific conclusions. Both report execution integrity and
   scientific invariants PASS and independently select MICE / Keep / Standard.
3. **Numerical disclosure:** retain and disclose all **536 differences**, including
   **76 KNN-related fields**. Do not assert comprehensive numerical equivalence or
   classify every difference as roundoff. Stored Haswell and pair-comparison
   numerical verdicts remain `REVIEW_REQUIRED`, separate from approved execution
   and scientific-conclusion acceptance.
4. **Strict safeguards:** artifact/cache checksums, dependency identities, schemas,
   manifests, row/label alignment, scientific invariants and independent selection
   checks remain mandatory. Accepted result CSVs, scientific methods, parameters
   and selection rules are unchanged.
5. **No arbitrary tolerance:** no generic `atol`/`rtol` or threshold inferred from
   observed Haswell differences is introduced. Exact verification remains available.
6. **Preserved limitations:** the KNN donor-boundary mechanism is an unverified
   explanation; comprehensive numerical error analysis is unfinished. These are
   documented limitations deferred to Phase 7 if needed, as expressly approved.
   They do not block the profile-specific Phase 4A acceptance defined here.
7. **No extrapolation:** observed stability applies only to the two tested profiles
   in the recorded pinned Windows environment. It establishes no claim for untested
   hardware, BLAS builds, operating systems or native Linux numerics.

Supporting saved evidence is under
`data/processed/fast/phase4/review_fixes/`:

- `b2_full_default/review_clone_evidence.json`: execution/invariants PASS,
  MICE / Keep / Standard, all 15 scientific tables EXACT_MATCH, 0 differences.
- `b2_full_haswell/review_clone_evidence.json`: execution/invariants PASS,
  unchanged selections, 536 reported scientific-field differences.
- Both `review_clone_setup.json` files and three Phase 4 `run.json` files per clone:
  actual NumPy/SciPy core names, source/configuration/dependency identities and
  regenerated artifact evidence. Both libraries report Cooperlake in the default
  run and Haswell in the forced run; library binaries and single-thread counts match.
- `b2_full_comparison/{differences.csv,summary.json,evidence.json}`: the complete
  row-level ledger and linked pair-execution evidence. Do not overwrite these reports.

The 536 fields comprise imputation diagnostics **355**, folds **17**, selection
**1**, summary **55**, outlier diagnostic prediction hashes **15**, DBSCAN eps
**1**, Rule diagnostics **29**, and Levene diagnostics **63**. The KNN subset is
KNN-5 **40** and KNN-10 **36**; it includes real metric changes, such as an income
RMSE shift of **58.886670** and a loan-amount fold-SD relative change of **2.577%**.
No claim that these are merely last-bit rounding is made.

Seven scientific tables match exactly between profiles after excluding approved
timing fields: outlier CV, Jaccard, Jaccard bounds, KS and selection; scaling CV
and selection. All 45 validation class-prediction arrays and all nine detector flag
sets match. KS/BH decisions remain **22/63**, Levene/BH **34/42**, and all **42** Rule
choices are unchanged. Candidate eligibility and predictive rankings are unchanged.
The MICE-versus-KNN-10 mean-NRMSE gap changes from **0.1260085401** to
**0.1261003524**; treatment/scaler F1 selection margins are exact. Tiny unrounded
Levene-statistic ordering changes among affine-equivalent scalers are disclosed
and do not change significance or predictive selection.

Regenerated profile-specific CSVs remain in each clone's
`data/processed/full/phase4/generated_results/`. Their measured values and raw
numerical verdicts remain distinct from immutable canonical `results/` references.
Notebook 02's saved outputs and analytical values identify the canonical Cooperlake
benchmark; a rerun prints the current profile's regenerated values and reports
differences without replacing canonical references.

No valid full experiments need to be rerun for this policy recording. The commands
below are retained as reproduction instructions. Unrelated native Linux and
whole-project runtime deferrals remain unchanged.

### Student-run default and Haswell cold full verification

Prerequisites: Git on PATH; the existing pinned `.venv` and its registered
`python3` kernel; approved raw/prepared inputs in the main repository; all five
provisional fix files present. The helper clones baseline `2f456a3`, overlays those
five files and copies raw/prepared inputs, without copying Phase 4 artifacts.
Use new clone names for a second cold run; preserve completed or failed evidence.

Both full runs have already completed and their saved evidence is retained.
For a future reproduction, use new clone names rather than replacing valid runs.
This complete PowerShell block starts full notebooks **only when executed**. Each run uses a fresh Python/kernel process and
its own artifacts and Jupyter/Matplotlib directories; process environment settings
are restored afterwards. The pinned environment is shared, not modified.

```powershell
$repo = (git rev-parse --show-toplevel).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Run from inside the repository' }
Set-Location $repo
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
function Invoke-B2ColdRun {
    param([string]$CloneName, [string]$Core)
    $names = @('OPENBLAS_CORETYPE', 'PHASE4_EXPECTED_CORETYPE', 'PHASE4_FAST',
        'PYTHONUTF8', 'PYTHONDONTWRITEBYTECODE', 'PYTHONPATH',
        'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
        'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS',
        'IPYTHONDIR', 'JUPYTER_CONFIG_DIR', 'JUPYTER_RUNTIME_DIR', 'MPLCONFIGDIR')
    $saved = @{}
    foreach ($name in $names) {
        $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
    }
    try {
        Set-Location $repo
        [Environment]::SetEnvironmentVariable('PYTHONPATH', $null, 'Process')
        if ($Core -eq 'default') {
            [Environment]::SetEnvironmentVariable('OPENBLAS_CORETYPE', $null, 'Process')
        } else {
            $env:OPENBLAS_CORETYPE = $Core
        }
        $env:PHASE4_EXPECTED_CORETYPE = $Core
        $env:PHASE4_FAST = '0'
        $env:PYTHONUTF8 = '1'
        $env:PYTHONDONTWRITEBYTECODE = '1'
        foreach ($name in @('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
            'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')) {
            [Environment]::SetEnvironmentVariable($name, '1', 'Process')
        }
        & $python -B -u -X utf8 -c "import sys; from src.tabular import prepare_review_clone; prepare_review_clone(sys.argv[1])" $CloneName
        if ($LASTEXITCODE -ne 0) { throw "Clone preparation failed: $CloneName" }
        $clone = Join-Path $repo "data\processed\fast\phase4\review_fixes\$CloneName"
        Set-Location $clone
        if (Test-Path '.\data\processed\full\phase4') { throw 'Cold run requires absent full Phase 4' }
        foreach ($name in @('IPYTHONDIR', 'JUPYTER_CONFIG_DIR', 'JUPYTER_RUNTIME_DIR', 'MPLCONFIGDIR')) {
            $directory = Join-Path $clone $name.ToLowerInvariant()
            New-Item -ItemType Directory -Force -Path $directory | Out-Null
            [Environment]::SetEnvironmentVariable($name, $directory, 'Process')
        }
        & $python -B -u -X utf8 -c "import json; from src.tabular import blas_runtime; print(json.dumps(blas_runtime(), indent=2))"
        if ($LASTEXITCODE -ne 0) { throw "Requested BLAS kernel not active: $Core" }
        & $python -B -u -X utf8 -c "import asyncio; asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy()); from nbconvert.nbconvertapp import main; main()" --to notebook --execute --inplace book/02_preprocessing_tabular.ipynb --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=1800
        if ($LASTEXITCODE -ne 0) { throw "Cold full notebook failed: $CloneName; preserve its evidence" }
        & $python -B -u -X utf8 -c "from src.tabular import verify_review_clone; verify_review_clone()"
        if ($LASTEXITCODE -ne 0) { throw "Regenerated evidence validation failed: $CloneName" }
        Get-Content -Raw '.\review_clone_evidence.json'
    } finally {
        Set-Location $repo
        foreach ($name in $names) {
            [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process')
        }
    }
}
Invoke-B2ColdRun -CloneName 'b2_full_default' -Core 'default'
Invoke-B2ColdRun -CloneName 'b2_full_haswell' -Core 'Haswell'
& $python -B -u -X utf8 -c "from src.tabular import compare_review_clones; compare_review_clones()"
if ($LASTEXITCODE -ne 0) { throw 'Pair evidence validation failed' }
```

Success indicators: preparation prints `REVIEW_CLONE_READY`; actual kernels are
printed for both NumPy and SciPy (Haswell must say Haswell for both); the notebook
executes 16 cells in full mode; the checker prints `REGENERATED_EVIDENCE_VALID`
and `COLD_CLONE_EXECUTION_PASS`. This means execution/integrity/invariants passed.
`NUMERICAL_ACCEPTANCE=EXACT_MATCH` means exact science; `REVIEW_REQUIRED` means
inspect the differences and obtain numerical-policy approval before acceptance.
The pair checker prints `PAIR_EXECUTION_VALID` and its separate numerical verdict.

Output paths under `data/processed/fast/phase4/review_fixes/`:

- `b2_full_default/` and `b2_full_haswell/`: separate executed notebooks,
  `review_clone_setup.json`, `review_clone_evidence.json`, three Phase 4 `run.json`
  files, regenerated results and per-baseline numerical reports.
- In each clone: `data/processed/full/phase4/generated_results/` contains the 15
  actual regenerated CSVs; `data/processed/full/phase4/numerical_review/` contains
  `differences.csv` and `summary.json` versus the immutable accepted baseline.
- `b2_full_comparison/`: per-metric default-versus-Haswell `differences.csv`,
  `summary.json` and linked `evidence.json`. Pair reports do not replace either
  run's baseline comparison.

Read completion evidence without fitting models:

```powershell
$repo = (git rev-parse --show-toplevel).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Run from inside the repository' }
$base = Join-Path $repo 'data\processed\fast\phase4\review_fixes'
foreach ($name in @('b2_full_default', 'b2_full_haswell')) {
    $evidence = Get-Content -Raw (Join-Path $base "$name\review_clone_evidence.json") | ConvertFrom-Json
    if ($evidence.execution_integrity -ne 'PASS' -or $evidence.scientific_invariants -ne 'PASS' -or
        ($evidence.selection -join ',') -ne 'mice,Keep,Standard') {
        throw "Invalid regenerated evidence: $name"
    }
    $evidence | ConvertTo-Json -Depth 12
}
Get-Content -Raw (Join-Path $base 'b2_full_comparison\summary.json')
```

Return both clone evidence JSON files, executed notebooks and the three numerical
report directories. Retain the full clones for payload inspection. To demand
exact scientific verification explicitly, run from the relevant clone with the
same kernel environment: `python -B -X utf8 -c "from src.tabular import verify_review_clone; verify_review_clone(exact=True)"`. Any scientific difference
then fails; reporting mode never quietly changes that exact contract.


### Final notebook documentation fixes and pre-Phase-4B gate

Section 4.4's complete "Measured treatment decision and limitations" analysis and
table were restored from baseline `2f456a3`, Notebook 02 cell 29. Only its obsolete
verification/reproduction subsection was excluded. All three mean F1-macro scores,
the Keep-versus-Capping explanation, training removals/class counts, capped-cell
counts and the mandatory Isolation Forest-versus-IQR confounding limitation remain.
The baseline's 20.864-second invocation is explicitly historical; current saved
outputs and execution metadata come from `b2_full_default`. Approved scientific
Markdown and the profile-specific numerical acceptance policy are preserved.

**Historical pre-G-01 limitation (now resolved; see G-01 below):** the Section 4.4 full-mode
candidate-exclusion/schema conflict. Eligible candidate-specific failures added
status/reason columns to treatment CV and eligibility/exclusion columns to selection,
while full-mode regenerated-result validation expected successful-run schemas.
G-01 reconciles these paths and verifies non-default exclusions, preserving
fatal safety/infrastructure contracts, strict integrity,
immutable canonical CSVs and approved methods, parameters and selection rules.
F3 was accepted within its original tested scope. The G-01 implementation below
adds the previously missing full-mode failure-aware export/evidence validation,
terminal-fold accounting and fatal-contract regression checks. The accepted full runs
contained no exclusions, so their verified scientific results are unaffected.
This required pre-Phase-4B task is separate from the approved Phase 7 deferrals for
the unresolved KNN mechanism and comprehensive numerical error analysis.


## Phase 4A final acceptance and closeout

The student has confirmed Claude Code's final independent **ACCEPT** recommendation
and officially accepted Phase 4A. This is the student-communicated review verdict;
no separate final-review transcript is present among the supplied local artifacts,
and no new independent review or experiment was performed during closeout.

See [Phase4A_Consolidated_Implementation_and_Verification_Report.md](Phase4A_Consolidated_Implementation_and_Verification_Report.md)
for the checkpoint history, measured results/runtimes, F1-F7 and B1/B2 resolutions,
complete numerical disclosure, approved policy, consolidated Phase 7 backlog,
V3.6 contract lessons, essential evidence inventory and exact non-destructive
PowerShell backup commands. Final acceptance records are appended to
`results/tabular_phase4_verification.csv`; earlier evidence remains intact.

Acceptance axes remain separate: execution **PASS**, scientific-conclusion
stability **APPROVED_PROFILE_SPECIFIC**, comprehensive cross-hardware numerical
equivalence **NOT_CERTIFIED**. Canonical Cooperlake science is exact excluding
only `compute_seconds` and `seconds`; Haswell and pair reports remain
`REVIEW_REQUIRED` with 536 differences, including 76 KNN fields. All approved
scientific conclusions, immutable accepted CSVs and Phase 7 deferrals remain.

**G-01 / OPEN_PRE_PHASE4B: RESOLVED.** The isolated full-mode exclusion branch
is now verified. This supersedes the historical open-gate status and does not
itself implement or authorize later sections. The subsequent student task authorizes
Section 4.6 only; its completed full verification and submitted closeout are below.
The original documentation-only closeout changed no runtime source, notebook,
scientific result or existing verification artifact; G-01 is a subsequent scoped fix. The original closeout authored only README, the verification CSV and one new
consolidated Markdown report; the approved evidence-publication follow-up is recorded below. Existing accepted runtime
and notebook changes from earlier review passes were committed in Phase 4A closeout.
The subsequent G-01 changes alone await student review and Git action.


## Tracked Phase 4A small verification evidence

The student-approved publication directory is [`results/phase4a_evidence/`](results/phase4a_evidence/).
It contains the Cooperlake/Haswell setup and saved-verification JSONs, the complete
536-field comparison ledger, pair evidence/summary, and `manifest.json` provenance.
The full original evidence remains unchanged under the ignored processed-data paths.
No raw data, large caches or backup ZIPs are promoted into Git.

| Publication file | Treatment |
| --- | --- |
| `results/phase4a_evidence/cooperlake/review_clone_setup.json` | Only `/runtime_python` sanitized |
| `results/phase4a_evidence/cooperlake/review_clone_evidence.json` | Byte-identical copy |
| `results/phase4a_evidence/haswell/review_clone_setup.json` | Only `/runtime_python` sanitized |
| `results/phase4a_evidence/haswell/review_clone_evidence.json` | Byte-identical copy |
| `results/phase4a_evidence/comparison/differences.csv` | Byte-identical copy |
| `results/phase4a_evidence/comparison/summary.json` | Byte-identical copy |
| `results/phase4a_evidence/comparison/evidence.json` | Byte-identical copy |
| `results/phase4a_evidence/manifest.json` | Original/copied SHA-256, byte counts and explicit sanitization provenance |
| `results/phase4a_evidence/.gitattributes` | LF checkout rules confined to evidence JSON/CSV files |

Two setup-copy `/runtime_python` fields were explicitly sanitized to
`<repo>/.venv/Scripts/python.exe`, removing absolute local interpreter paths.
Every other decoded field and all other original bytes are unchanged. The other
five evidence payloads are exact byte copies, including all 536 ledger records
and 76 KNN-related fields. These setup copies are publication records, not runtime
setup replacements. The manifest records original/copied checksums and the exact
sanitization operation; no credentials or other user/host paths were found in the
selected evidence. The numerical policy, `NOT_CERTIFIED` status and
original publication evidence remain unchanged; G-01 closes the separate gate below.

The consolidated report contains the updated provenance and exact backup script.
Its backup already includes `results/`, so tracked copies and unchanged originals
are archived together. Git staging remains a student action; no commit or push
was performed for this publication pass.

The evidence-directory `.gitattributes` preserves existing LF bytes for these
JSON/CSV records on future checkout despite `core.autocrlf=true`. It changes no
runtime settings, repository-wide policy or scientific payload bytes.


## Remaining documentation-only Phase 4A closeout corrections

All **87 Text Pipeline research decisions are approved** by the student. Conditional
implementation and resource-verification gates remain pending: applicable instructor/
library permissions, runtime/memory/CPU-GPU feasibility and implementation prerequisites.
Research approval does not certify those checks or authorize later-phase execution.

The [consolidated Phase 7 register](Phase4A_Consolidated_Implementation_and_Verification_Report.md#10-consolidated-phase-7-register)
retains earlier deferrals and now explicitly includes non-OpenBLAS compatibility,
overly broad `ValueError` handling, duplicate verification check names, manual
verification records without executable generators, hard-coded review helpers and
baseline references, publication under immutable accepted results, and supplementary
probability differences. These are deferred audits, not implemented fixes.
The former F3 treatment exclusion/schema gate **OPEN_PRE_PHASE4B** is resolved
by G-01 below; every Phase 7 deferral remains deferred. All scientific values, selections and approved numerical policies remain.

The student completed the corrected backup with **ARCHIVE_VERIFIED**, **3,023
payloads and 3,024 ZIP entries** at `data/processed/a_566534c0/Phase4A_evidence.zip`.
Keep this archive and the original failed backup unchanged. Preserve updated docs
in a small separately hashed addendum beside it; no full backup or experiment rerun
is needed. Public commands resolve the repository root with Git; optional private
source locations are environment-variable inputs in report Section 13.

No standalone final independent ACCEPT transcript was found among supplied local
Phase 4A artifacts. The student-confirmed verdict remains authoritative. Preserve
an actual transcript unchanged with provenance/SHA-256 if supplied later; do not
fabricate one. The nine existing publication evidence/control files are unchanged.


## G-01 - OPEN_PRE_PHASE4B resolved under frozen V3.6

**Verdict: PASS / RESOLVED.** This resolves only the mandatory Section 4.4 gate.
At G-01 closure, Section 4.6 and later sections were unimplemented. The subsequent
Section 4.6 implementation and verified full closeout are documented below. V3.6 is the authoritative
implementation design; legacy Phase 4A configuration version labels and canonical
CSV contracts remain historical scientific provenance, not new experiment settings.

The root cause had two parts: full-mode CSV validation only recognized successful
schemas, and regenerated-evidence validation assumed that every fold produced a
successful cache/prediction trace. A legitimate P8 exclusion therefore failed
publication or evidence reconstruction even though candidate selection excluded it.

The fix preserves the exact successful schemas and adds only these explicit
failure-aware variants for regenerated evidence:

- Treatment CV: successful scientific columns plus `status`, `reason`.
- Treatment selection: successful scientific columns plus `eligible`, `exclusion_reason`.
- Failed folds: per-identity JSON terminal records under the isolated outlier
  `failures/` directory; `run.json` records their SHA-256. These records are never
  reused as successful caches. Diagnostics retain every treatment/fold outcome.

`candidate_fold_summary` is the shared P8 contract available for Sections 4.6-4.8:
every required candidate has exactly five distinct terminal folds; valid scores
are finite and within [0,1]; invalid folds have no score and a nonempty reason.
One invalid fold excludes the entire candidate and its mean/std remain undefined.
Default failure stops selection. Unknown, pending, duplicate or missing outcomes
stop execution. `select_treatment` keeps the unrounded inclusive absolute 0.005
rule and approved simplicity order. Selection exports and scientific identities
are checked against the complete CV table; failure fields are not ignored.

SafetyContractViolation and infrastructure exceptions still propagate. Successful
cache payload/trace SHA-256, dependencies, fold identities and row alignment remain
strict. Regenerated evidence independently checks successful predictions and hashed
failure records. Exact verification and immutable canonical `results/` retain their
original schemas/hashes; failure-aware regenerated tables cannot replace them.
Difference reporting discloses exclusion fields as REVIEW_REQUIRED with no tolerance.
The Cooperlake/Haswell acceptance policy, all 536 differences and all Phase 7
limitations are unchanged; this gate fix certifies no new numerical profile.

Targeted evidence: `data/processed/fast/phase4/review_fixes/g01_1796402594274562800/checks.json`
and `g01_targeted_20261204T164312.log` in the same review_fixes directory.
The reproducible verifier appends uniquely named `G01_` records to
`results/tabular_phase4_verification.csv` and writes a new isolated fixture tree:

```powershell
# Targeted fixtures only; this does not rerun accepted Phase 4A full experiments.
& .\.venv\Scripts\python.exe -B -u -X utf8 -c "from src.tabular import run_g01_verification; run_g01_verification()"
if ($LASTEXITCODE -ne 0) { throw 'G-01 targeted verification failed' }
```

The 200-row stratified fixture injects only population/prerequisite providers;
scientific methods and hyperparameters are unchanged. It runs the real full-mode
Section 4.4 runner, CSV writer, identity checker and regenerated treatment-evidence
validator with one eligible Capping failure at fold 2. All 15 terminal outcomes
are retained; Capping cannot be selected or averaged over surviving folds. These
fixture selections are test outputs, not new full scientific conclusions.
Failed-default, non-default safety and OOM injections, incomplete terminal folds,
malformed schemas and failed-record/dependency corruption stop execution without
publishing a new official selection. The successful branch retains legacy schemas:
24/24 actual cache hits, 23/24 after one corrupted cache is selectively recovered,
and exact scientific repeat. A cold smoke run has 0/24 hits in separate paths and
never marks an official selection. Boundary/nextafter tests verify the unrounded
0.005 rule; parameterized encoder/selector/sampler outcome fixtures exercise reuse.
All 15 canonical scientific tables and protected artifacts pass preservation checks.
No accepted Phase 4A full experiment needs rerunning to close this control-flow gate.

A read-only regression using the saved Cooperlake/Haswell generated CSVs reproduces
the original 536-field difference ledger byte-for-byte (SHA-256
`4071af329e09b1494b899607f02bae38051d33d2f3e34a6d8f9ade5dea5ec505`).
`legacy_policy_schema_adversarial.json` beside `checks.json` records that regression
and rejection of unapproved fields, invalid scored outcomes, forged selection/
eligibility and altered tolerance. No fitted experiment was run for this comparison.
The consolidated Phase 4A report and existing backups remain historical closeout
artifacts unchanged; this README and new verification rows record the later gate fix.


## Phase 4B.1 - Section 4.6 encoding: full verification PASS, submitted for acceptance

G-01 commit `909587c` was verified on a clean working tree before implementation.
Frozen V3.6 is authoritative. Only Section 4.6 is added; MICE, Keep and
StandardScaler and all accepted Phase 4A CSVs remain immutable. The verified frozen-rule encoder is F1-E1; scientific closeout is submitted for
acceptance. This status does not authorize Section 4.7.
Notebook 02 appends encoder theory, formulas, limitations and executable reporting;
its existing Phase 4A cells, scientific Markdown and saved outputs are preserved.
The new full-data scientific interpretation and report-cell outputs now use verified measured evidence.

Exact simplicity order: `F0-E1`, `F0-E2`, `F1-E1`, `F1-E2`, `F1-E5`, `F1-E4`,
`F1-E3`. Existing LogisticRegression parameters and five-fold manifest are reused.
The G-01 contract requires all candidate/fold terminal outcomes, excludes a whole
candidate on any eligible failure and stops on failed default, safety or
infrastructure errors. The unrounded absolute 0.005 rule ignores VIF.

Each run fingerprints source/configuration, explicit encoder/imputer/classifier
parameters, accepted upstream hashes, prepared development/split/fold files,
software, actual BLAS libraries/cores/threads, mode and ordered population IDs.
It never reads holdout features. Missing preparation uses the existing Phase 2
recovery runner; missing accepted references are restored from Git after exact
scientific validation. Corrupt canonical references stop without replacement.
A valid descriptive 4.5 population can be reused only with matching provenance
and an explicit matching numerical profile. Otherwise the required descriptive
MICE population is recovered inside Section 4.6; upstream full CV is not rerun
and historical upstream caches are not changed.

Units use existing atomic CSV/JSON persistence with payload SHA-256, explicit
schema/count checks and metadata written last. Corrupt/missing units are
selectively recomputed. Full official outputs are published only after all
manifest-derived CV and descriptive units complete. Existing official encoding
science cannot be silently overwritten. Downstream consumers must require the
completion manifest and successful read-only verification, not mere CSV presence.
Smoke uses a separate 2,000-row fixture/path and never writes official outputs or
marks any candidate accepted/selected.

Required full outputs (four exact V3.6 schemas):

- `results/tabular_encoding_cv.csv`: all 35 candidate/fold outcomes.
- `results/tabular_encoding_vif.csv`: per-column VIF/R2, including explicit
  infinite and undefined-constant labels; this is not the eight-row summary.
- `results/tabular_encoding_diagnostics.csv`: long-form diagnostics, paired fold
  comparisons and the eight variant summaries derived from per-column VIF.
- `results/tabular_encoding_selection.csv`: unrounded scores and approved selection.

Evidence and recovery artifacts:

- `data/processed/full/phase4/encoding/completion.json`: identity, expected unit
  counts, selected candidate, output hashes, measured invocation seconds; written last.
- `data/processed/full/phase4/encoding/progress.json` and `progress.log`.
- `data/processed/full/phase4/encoding/units/<key>/`: 35 CV packets (scores,
  fold-local diagnostics, prediction traces) plus eight descriptive VIF packets.
- `data/processed/full/phase4/encoding/population/`: shared post-Keep MICE population.
- `data/processed/full/phase4/encoding/results/`: complete generated CSVs before
  immutable official publication. Retain all these artifacts for inspection.

### Historical student full handoff (completed; retained for reproduction)

Prerequisites: run inside this repository, Git on PATH, existing pinned `.venv`,
accepted Phase 2 development/manifests and Phase 4A references. Do not execute the
whole Notebook 02 for this handoff: its earlier experiment cells are outside this
section-only command. Close any stale encoding process before resuming a run;
do not run two writers against the same encoding directory.

The student completed this block successfully. Do not rerun the valid experiment
for closeout. The commands are retained for deliberate isolated reproduction or
recovery. The block temporarily uses automatic
OpenBLAS dispatch and restores prior process environment settings afterwards.
The actual cores/libraries are printed and captured in the completion identity.
The current canonical machine previously selected Cooperlake automatically;
results on any other profile require explicit disclosure/review, not assumed
cross-hardware equivalence.

```powershell
$ErrorActionPreference = 'Stop'
$repo = (git rev-parse --show-toplevel).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Run inside the repository' }
Set-Location -LiteralPath $repo
$python = Join-Path $repo '.venv/Scripts/python.exe'
$oldCore = $env:OPENBLAS_CORETYPE
$oldExpected = $env:PHASE4_EXPECTED_CORETYPE
try {
    Remove-Item Env:OPENBLAS_CORETYPE -ErrorAction SilentlyContinue
    $env:PHASE4_EXPECTED_CORETYPE = 'default'
    $logDir = Join-Path $repo 'data/processed/full/phase4/encoding'
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $workerFile = Join-Path $logDir 'student_worker.json'
    if (Test-Path -LiteralPath $workerFile) {
        $previous = Get-Content -Raw -Encoding utf8 -LiteralPath $workerFile | ConvertFrom-Json
        $worker = Get-Process -Id $previous.pid -ErrorAction SilentlyContinue
        if ($null -ne $worker -and $worker.StartTime.ToUniversalTime().ToString('o') -eq $previous.started_utc) {
            throw "Encoding worker PID $($worker.Id) is still running; monitor it instead of starting another writer"
        }
    }
    $log = Join-Path $logDir ('student_full_' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfff') + '.log')
    $errors = $log + '.stderr.log'
    $process = Start-Process -FilePath $python -ArgumentList @('-B', '-u', '-X', 'utf8', '-m', 'src.tabular', '--encoding', '--full') -WorkingDirectory $repo -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError $errors -PassThru
    [pscustomobject]@{ pid = $process.Id; started_utc = $process.StartTime.ToUniversalTime().ToString('o') } | ConvertTo-Json | Set-Content -Encoding utf8 -LiteralPath $workerFile
    "PID: $($process.Id)"
    "FULL_LOG: $log"
    "STDERR_LOG: $errors"
    $null = $process.Handle
    $process.WaitForExit()
    $process.Refresh()
    Get-Content -Encoding utf8 -LiteralPath $log -Tail 25
    if ($process.ExitCode -ne 0) { throw "Encoding full run failed (exit $($process.ExitCode)); preserve both logs and resume after diagnosis" }
} finally {
    $env:OPENBLAS_CORETYPE = $oldCore
    $env:PHASE4_EXPECTED_CORETYPE = $oldExpected
}
```

Success indicator: `ENCODING_FULL_COMPLETE cv=35 vif=8 ... selected=['...']`.
This is completion of the full execution, not independent scientific acceptance.

### Monitoring and safe resumption

In a second terminal, watch the UTF-8 progress file (Ctrl+C stops the watcher):

```powershell
Set-Location -LiteralPath (git rev-parse --show-toplevel)
Get-Content -Encoding utf8 -LiteralPath 'data/processed/full/phase4/encoding/progress.log' -Tail 20 -Wait
```

After an interruption, preserve all files. Ctrl+C may stop the PowerShell wait
while leaving the printed Python PID running: confirm that worker has exited
before starting another writer. Re-run the full-run block above in one terminal; it resumes valid units and regenerates only missing/invalid ones.
To inspect integrity-valid cache counts without fitting, use this complete block:

```powershell
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (git rev-parse --show-toplevel)
$oldCore = $env:OPENBLAS_CORETYPE
$oldExpected = $env:PHASE4_EXPECTED_CORETYPE
try {
    Remove-Item Env:OPENBLAS_CORETYPE -ErrorAction SilentlyContinue
    $env:PHASE4_EXPECTED_CORETYPE = 'default'
    & .\.venv\Scripts\python.exe -B -u -X utf8 -m src.tabular --encoding --full --status
    if ($LASTEXITCODE -ne 0) { throw 'Encoding cache status failed' }
} finally {
    $env:OPENBLAS_CORETYPE = $oldCore
    $env:PHASE4_EXPECTED_CORETYPE = $oldExpected
}
```

A complete cache has 43 required units. Cache presence alone is insufficient for
official selection; verify completion and scientific evidence next.

### Verify saved results without refitting

```powershell
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (git rev-parse --show-toplevel)
$oldCore = $env:OPENBLAS_CORETYPE
$oldExpected = $env:PHASE4_EXPECTED_CORETYPE
try {
    Remove-Item Env:OPENBLAS_CORETYPE -ErrorAction SilentlyContinue
    $env:PHASE4_EXPECTED_CORETYPE = 'default'
    & .\.venv\Scripts\python.exe -B -u -X utf8 -m src.tabular --encoding --full --verify
    if ($LASTEXITCODE -ne 0) { throw 'Saved encoding verification failed; preserve evidence' }
    $path = 'data/processed/full/phase4/encoding/completion.json'
    $saved = Get-Content -Raw -Encoding utf8 -LiteralPath $path | ConvertFrom-Json
    $saved | Select-Object status, FAST, population_rows, expected_cv_units, expected_vif_units, seconds, selected_encoder | Format-List
    $saved.identity.blas | ConvertTo-Json -Depth 8
    Get-FileHash -Algorithm SHA256 -LiteralPath $path
    Get-ChildItem -LiteralPath 'results' -Filter 'tabular_encoding_*.csv' | Get-FileHash -Algorithm SHA256
} finally {
    $env:OPENBLAS_CORETYPE = $oldCore
    $env:PHASE4_EXPECTED_CORETYPE = $oldExpected
}
```

Required success indicator: `ENCODING_VERIFY_PASS mode=full cv=35 vif=8 no_refits=True`.
Return the full-run log location and verification output; retain completion,
progress, all unit packets, common population and all four official/generated CSVs.
Student execution is complete: the saved evidence was inspected, F1-E1 was
independently selected, measured scientific Markdown and read-only report outputs
were completed, and final checks are recorded below.
No full Section 4.6 experiment has been run by the agent; Section 4.7 is untouched.
All approved Phase 4A numerical limitations and Phase 7 deferrals remain deferred.


Section 4.6 implementation evidence: all three executable targeted/smoke groups
PASS at `data/processed/fast/phase4/review_fixes/encoding_verification_1796431853893603900/checks.json`;
console log `encoding_smoke_20261205T005051.log` in the same review_fixes directory.
The actual 2,000-row smoke covers all 35 CV and eight VIF units: cold 0/43 hits,
warm 43/43, fresh deterministic repeat, and 42/43 after single-unit corruption
recovery. Synthetic and real terminal-failure fixtures, dynamic empty branches,
Target cross-fitting, VIF summary consistency and a verifier forbidden to refit
also pass. All official encoding outputs and the main full encoding directory
were absent at smoke handoff; the student subsequently completed the full run,
verified in the closeout below.

Warnings-as-errors book build including Notebook 02 passed using an isolated
checkpoint TOC; log `data/processed/b46_20261204T171304/build.log`.
The original 39 notebook cells, including outputs/metadata, are unchanged; eight
new Section 4.6 cells are appended. Frozen Phase 4A results, profile difference
ledger and historical caches retain their identities. Full evidence inspection and the measured notebook analysis are now complete
in the subsequent closeout below.


### Section 4.6 measured full scientific closeout

**Verification PASS; awaiting student acceptance.** Full execution contains all
35 valid CV units and eight descriptive VIF units on 25,931 development rows.
The measured invocation is 10.844545500003733 seconds; all 43 units were cold misses.
Both actual NumPy and SciPy OpenBLAS cores are Cooperlake, one thread each.
There are no convergence warnings or candidate exclusions. No estimator or VIF
regression was refitted for closeout. Runtime source/configuration and all four
student-generated scientific CSVs remain unchanged.

| Candidate | Mean macro-F1 | Sample SD | Gap to maximum | Eligible | Within 0.005 | Selected |
| --- | ---: | ---: | ---: | --- | --- | --- |
| F0-E1 | 0.781834620128 | 0.007997349164 | 0.019957475576 | Yes | No | No |
| F0-E2 | 0.735026822586 | 0.012591254032 | 0.066765273118 | Yes | No | No |
| F1-E1 | 0.801349596798 | 0.006400519836 | 0.000442498906 | Yes | Yes | Yes |
| F1-E2 | 0.735201292309 | 0.012594840774 | 0.066590803395 | Yes | No | No |
| F1-E5 | 0.781742820049 | 0.007228942682 | 0.020049275655 | Yes | No | No |
| F1-E4 | 0.789280561324 | 0.009924046273 | 0.012511534380 | Yes | No | No |
| F1-E3 | 0.801792095704 | 0.010076633981 | 0.000000000000 | Yes | Yes | No |

Selection uses unrounded scores: maximum 0.8017920957038523 (F1-E3), inclusive
cutoff 0.7967920957038523. F1-E1 scores 0.8013495967976905 and precedes F1-E3
among the two qualifying candidates. F0-E1 and F0-E2 fall below the cutoff by
0.014957475576338641 and 0.06176527311772151, respectively. All seven are eligible;
only two are within tolerance. VIF and fold SD do not determine the selection.

F0-E1 exactly reproduces Section 4.5 StandardScaler: all five F1 scores, prediction
IDs/truths, class predictions and probabilities match (maximum probability delta 0).
Selected F1-E1 adds 0.019514976670176765 mean macro-F1, about 1.9515 percentage
points, with positive paired differences in all five folds. intent_grade is a
deterministic function of existing predictors: the change adds representation and
interaction flexibility, not new raw information. No causal improvement or
statistical significance is asserted. Selection among seven candidates on the same
folds makes the displayed winner score optimistic; no holdout estimate is reported.

| Variant | CV columns | VIF columns | VIF > 10 | Infinite | VIF max | VIF median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| numeric_reference | -- | 7 | 0 | 0 | 3.772142 | 2.026590 |
| F0-E1 | 26 | 22 | 0 | 0 | 5.653048 | 1.768063 |
| F0-E2 | 11 | 11 | 0 | 0 | 5.259044 | 2.106579 |
| F1-E1 | 51 | 46 | 35 | 25 | inf | inf |
| F1-E2 | 12 | 12 | 3 | 3 | inf | 2.920222 |
| F1-E5 | 27 | 23 | 4 | 0 | 30.767418 | 2.538284 |
| F1-E4 | 32 | 28 | 17 | 17 | inf | inf |
| F1-E3 | 27 | 23 | 0 | 0 | 8.245133 | 2.089883 |

The per-column VIF file has 172 records, all on the shared post-Keep population;
the eight summaries are derived from it and exactly reconcile. One-Hot drops
reference levels only for VIF, explaining its lower descriptive dimensions.
The measured Ordinal identity residual is 0. Binary uses six bits in every fold;
the weighted code also equals 1 + 7*intent_code + grade_code exactly. These derived
relationships explain structural infinite VIFs. Selected One-Hot has 25 infinite
VIFs and 35 columns above 10; Target has none above 10. This does not reverse the
approved CV decision: VIF is descriptive, with no exclusion or selection role.
Detailed parent/interaction dummy and bit dependencies are explained in Notebook 02.

All 42 interaction categories occur in each training fold. Exactly 18 E/F/G
combinations are pooled per fold, yielding 25 One-Hot interaction columns. There
are zero actual unseen-category validation rows; unknown fallback is supported by
controlled synthetic tests, not observed deployment evidence. Target's smallest
category has 4-6 rows and empirical mean 1.0; eight categories have zero population
variance per fold. Cross-fitted versus full-mapping training values differ for
20,575-20,586 rows per fold. Frequency has 1-4 collision groups. These are measured
diagnostics and do not establish stable rare-category effects on new data.

Evidence directory:
`data/processed/fast/phase4/review_fixes/encoding_closeout_1796432664244765300/`.
`verify_science.py` independently reconstructs confusion-matrix F1, seven means/
sample SDs, unit integrity, category/dimension diagnostics and VIF summaries;
`scientific_audit.json` saves the results. `independent_selection.json` also records
exact Section 4.5 prediction/probability correspondence. New notebook reporting
cells were executed without fits in an isolated kernel; their sources, outputs,
execution counts and metadata match `readonly_section46_isolated.ipynb`. The
historical 39 cells and all prior scientific Markdown remain exact.

All Phase 4A accepted science, the Cooperlake/Haswell profile-specific policy,
all 536 disclosed differences and all Phase 7 deferrals remain preserved. This
Cooperlake Section 4.6 result supplies no new cross-hardware numerical-equivalence
claim. Section 4.7 is not implemented. No commit or push is performed by closeout.
