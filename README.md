# Tiền xử lý dữ liệu — Data Mining

**Sinh viên:** Cao Hoàng Long · **MSSV:** 24127442

Repository cá nhân: <https://github.com/DRAGON-1312/24127442>

GitHub Pages dự kiến: <https://dragon-1312.github.io/24127442/>

Phase 1 chỉ chuẩn bị môi trường và trang index theo Design V3. Chưa tải dữ liệu,
chưa thực hiện thí nghiệm, chưa có kết quả để nộp. Phase 1 chỉ hoàn tất sau khi
index được xuất bản và kiểm tra trực tiếp trên Pages.

## Dữ liệu và phạm vi

| Phần | Dữ liệu | Nguồn công khai | Cố định dữ liệu ở Phase 2 |
| --- | --- | --- | --- |
| (a) Bảng | Hotel Booking Demand; dự đoán `is_canceled`, dữ liệu số và phân loại | [Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) | Version handle và SHA-256 của `hotel_bookings.csv` chưa ghi nhận |
| (b) Văn bản | IMDb; hai nhãn cảm xúc, train làm development, test làm holdout | [Hugging Face](https://huggingface.co/datasets/stanfordnlp/imdb) | Dataset revision chưa ghi nhận |

Không làm ảnh hoặc chuỗi thời gian. Điều kiện số mẫu, thuộc tính, nhãn và tỉ lệ
thiếu sẽ được kiểm tra bằng assert ở Phase 2. Revision mô hình
`sentence-transformers/all-MiniLM-L6-v2` phải được cố định trước khi sử dụng ở
Phase 6. Cần xác nhận của giảng viên về `tokenizers` và `sentence-transformers`
trước Phase 6 theo V3; việc có pin trong môi trường không thay thế xác nhận đó.

## Cấu trúc V3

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
├── src/                 # Thư mục rỗng; chỉ thêm 5 file V3 từ Phase 2
├── results/             # CSV nhỏ được commit ở các phase thí nghiệm
└── data/
    ├── raw/             # Không commit
    └── processed/       # Không commit; cache fast/ và full/ tách biệt
```

Notebook hiện là khung hợp lệ chưa có ô; report chưa có nội dung. `data/manifest.json`
rỗng có sẵn từ trước được giữ nguyên và vẫn chưa được theo dõi bởi Git.
Các khung ảnh/chuỗi thời gian cũ đã được xác nhận rỗng trước khi bỏ để khớp V3.
Thư mục rỗng `src/` không được Git lưu; Phase 2 sẽ tạo lại khi thêm file.

## Cài đặt trên Windows (PowerShell)

Dùng **Python 3.11**, môi trường 64 bit. Lần thiết lập này dùng Python 3.11.9
trong `.python311/`, không thay đổi PATH hệ thống. Máy khác có Python 3.11 có thể
thay lệnh tạo venv bằng `py -3.11 -m venv .venv`.

```powershell
Set-Location 'C:\HCMUS\Data Mining\Preprocessing\24127442'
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
2. Vào **Settings → Secrets and variables → Actions → Variables**, tạo repository
   variable `PUBLICATION_STAGE` với giá trị `setup`.
3. Commit và push các file Phase 1 lên `main` bằng danh sách chọn lọc ở phần dưới.
4. Theo dõi workflow **Build and deploy Jupyter Book** trong tab Actions.
   Cả job `build` và `deploy` phải thành công. Có thể chạy lại bằng **Run workflow**.
5. Mở <https://dragon-1312.github.io/24127442/>, kiểm tra trang có tiêu đề
   **Tiền xử lý dữ liệu**, tên **Cao Hoàng Long — MSSV 24127442** và ghi chú Phase 1.
   Xác nhận URL công khai trả HTTP 200 và các tài nguyên hiển thị đúng.

Workflow dùng `actions/upload-pages-artifact` và `actions/deploy-pages`, theo
[hướng dẫn GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).
Không cần nhánh `gh-pages` hay token cá nhân trong repo. Nếu cấu hình Pages hoặc
quyền repository chặn deploy, báo lỗi thực tế trước khi đổi thiết kế.

## Quy trình xuất bản cuối theo V3 (Phase 7)

Chế độ mặc định của workflow là `final`. `setup` chỉ được phép khi có đúng bốn
notebook rỗng, report rỗng, không có mã Python triển khai hoặc CSV kết quả và mục
lục chỉ có index. Khi bắt đầu Phase 2, xóa variable `PUBLICATION_STAGE` hoặc đặt
`final`; CI sẽ chặn publish cho tới khi đủ nội dung cuối. Không dùng chế độ setup
để bỏ qua kiểm tra notebook đã có nội dung.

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
6. Commit notebook có output và CSV bắt buộc, push, xác nhận CI và kiểm tra toàn
   bộ chương trên URL Pages. Giữ link ổn định đến hết kỳ chấm điểm.

```powershell
& .\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace book/01_EDA_tabular.ipynb
& .\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace book/02_preprocessing_tabular.ipynb
& .\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace book/03_EDA_text.ipynb
& .\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace book/04_preprocessing_text.ipynb
& .\.venv\Scripts\jupyter-book.exe build book/ --all --warningiserror --keep-going
```

CI từ chối output lỗi, ô code không rỗng có execution_count thiếu hoặc không tuần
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

Không dùng `git add .`: giữ `data/manifest.json` ngoài commit và không đưa dữ liệu,
venv, runtime cục bộ hoặc output build vào Git. Agent chưa commit hoặc push.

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
