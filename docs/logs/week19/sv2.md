---
## *Tuần 19 (07/12 - 13/12/2026): kiểm tra link GitHub, rà bản báo cáo SV1 ngày 09/12, bỏ F2 khỏi báo cáo, thay HTTP2vec trong bài ICCIES*

*Ghi chú mốc thời gian: theo lịch của nhóm đây là **Tuần 19** (07/12 - 13/12/2026), tương ứng dòng **Tuần 20** trong file kế hoạch (lùi một tuần do nghỉ lễ 2/9). Link GitHub kiểm tra ngày 09/12 và kiểm lại ngày **14/12/2026** sau lần đẩy cuối.*

Sản phẩm: `docs/report/Baocao.docx` (bỏ F2, commit `d5d0169`), `src/python/week17/kiem_chung_bao_cao.py` (đọc cột theo tên), `src/python/week17/ket_qua/kiem_chung_bao_cao.json` (chạy lại), bản Overleaf ICCIES

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu và phân công thực tế

**Kế hoạch (dòng Tuần 20), phần SV2:** *"Kiểm tra lại Link GitHub mã nguồn đính kèm, đảm bảo quyền truy cập công khai/ủy quyền cho Giảng viên."* Phần SV1: đối chiếu quy định đặt tên file, dung lượng file theo chuẩn ELIT.

**Thực tế:** làm xong phần kế hoạch (mục 1). Ngoài kế hoạch: rà bản báo cáo SV1 cập nhật ngày 09/12 (mục 2), xử lý ba việc còn mở ở mục 5 và mục 7 của log tuần 18: script t-SNE (mục 2), bỏ F2 (mục 3), HTTP2vec trong bài ICCIES (mục 4).

---

### 1. Kiểm tra link GitHub mã nguồn (09/12, kiểm lại 14/12)

Kiểm tra ở chế độ chưa đăng nhập (không dùng tài khoản của nhóm):

| Hạng mục | Kết quả |
| :--- | :--- |
| Trang repo | HTTP 200, mở được khi chưa đăng nhập |
| API GitHub | `private: false`, `visibility: public`, nhánh mặc định `main` |
| Tải file trên `main` | `docs/report/Baocao.docx` tải được, 2.221.355 byte, đúng bản `d5d0169` |
| README | các file, thư mục README nhắc tới đều có trong repo |
| Chạy thử | `python src/python/demo.py --mau` chạy được với checkpoint mặc định (T\* = 0,056552) |

- **Tên repo:** API trả về `CongTaiGao/project-ids-using-deeplearning` (chữ thường). Link viết hoa cũ vẫn tự chuyển về đúng repo, nhưng khi nộp nên dùng link theo tên hiện tại: https://github.com/CongTaiGao/project-ids-using-deeplearning
- **Dung lượng:** khoảng 633 MB (`size` 632.945 KB theo API). `models/default` chứa đúng các checkpoint của `models/week14/SHARED_SPLITS_20261108_174729_560657/` (so bằng `diff -rq`, chỉ thêm `five_seed_results.csv`), mỗi thư mục khoảng 161 MB. Bỏ bản trùng thì giảng viên tải về nhanh hơn; để SV1 quyết vì `demo.py` dùng `models/default`.

---

### 2. Rà bản báo cáo SV1 cập nhật ngày 09/12 (commit `3023cd8`)

SV1 thêm Hình 4.1 (mất mát huấn luyện và xác thực) cùng đoạn mô tả, đánh số lại Hình 4.2–4.9, cập nhật mục lục, sửa câu FPR và câu về nhãn; thêm `src/python/plot_baseline.py`, `plot_loss.py`, `plot_tsne.py`. SV2 pull bản này trước khi sửa, sau đó kiểm tra:

- **Số liệu:** chạy lại `kiem_chung_bao_cao.py`: **939/939 khớp**, 0 lệch, 0 chưa có nguồn.
- **Hình 4.1:** đoạn mô tả ghi mất mát xác thực giảm từ 0,0417 xuống 0,0018 ở vòng 30, khớp cột `Val Total` của `docs/logs/week11/results/sv1_results/results_w11_GK_02/mslg_c3_benign_split_986923_seed_986923_history.csv` (vòng 1: 0,041708; vòng 30: 0,001819).
- **Câu nhắc hình:** 11/11 chỗ nhắc hình trong thân bài trỏ đúng số hình sau khi đánh số lại.
- **Mục lục:** đối chiếu số trang 127/127 mục với `Baocao.pdf` của SV1, khớp hết.
- **Script t-SNE (việc còn mở từ tuần 18):** `plot_tsne.py` gọi `plot_ablation_tsne` trong `visualization.py`, hàm này ghép đặc trưng ẩn của các cấu hình rồi chiếu chung (`sharex/sharey`), tiêu đề tiếng Anh, gọi cấu hình c2 là "MSLG-CAE". Hình 4.8, 4.9 trong báo cáo là chiếu riêng từng ô, nhãn tiếng Việt, nên script này **không** sinh ra hình trong báo cáo. Lời văn báo cáo khớp với hình hiện có; script đã vẽ đúng hình vẫn còn thiếu trong repo.

Ghi nhận thêm (chưa sửa vào báo cáo): đường xác thực ở Hình 4.1 nằm dưới đường huấn luyện. Lý do theo code: khi huấn luyện, mô hình tái tạo bản đầu vào đã bị che token theo `denoising_probability` (`training.py`, dòng 92), còn `validate_adaptive` tính trên đầu vào sạch; thêm nữa mất mát huấn luyện là trung bình cả vòng. Có thể thêm một câu giải thích dưới hình nếu SV1 đồng ý.

---

### 3. Bỏ chỉ số F2 khỏi báo cáo (13/12, commit `d5d0169`)

Nhóm chốt bỏ F2 cho thống nhất với bài ICCIES và nội dung đề tài trên ELIT (cả hai đều không có F2). Code vẫn tính F2; chỉ báo cáo bỏ. Bản còn F2 lưu ở commit `3023cd8`, khôi phục bằng `git show 3023cd8:docs/report/Baocao.docx`.

**3.1. Bảng:** xóa cột F2 ở Bảng 4.4, 4.5 (kết quả xác thực, kiểm thử), 4.7, 4.8 (cắt bỏ) và 4.9 (chênh lệch). Bề rộng cột F2 chia lại cho các cột còn lại theo tỉ lệ, tổng bề rộng bảng không đổi.

**3.2. Câu chữ (15 chỗ thay trong 13 đoạn):**

| Mục | Sửa |
| :--- | :--- |
| 2.6 | bỏ vế "F2 đặt trọng số tương đối cao hơn cho Recall"; giữ công thức Fβ và câu "với β = 1 … tối đa hóa F1" vì T\* định nghĩa qua công thức này |
| 3.6.3 | "Sáu chỉ số chính" → "Năm chỉ số chính" |
| 4.1.4 | bỏ F2 khỏi danh sách chỉ số; "so sánh sáu chỉ số" → "năm chỉ số" |
| 4.2.1 | hai câu "ở cả sáu chỉ số" → "năm chỉ số"; chú thích Hình 4.3 |
| 4.2.2 | bỏ F2 khỏi danh sách; "trung bình sáu chỉ số" → "năm chỉ số" |
| 4.3.3 | "cả sáu chỉ số" → "năm chỉ số" |
| 5.1 | bỏ F2 khỏi danh sách; ba câu "sáu chỉ số" → "năm chỉ số" |
| Danh mục hình | "Hình 4.3. F1 và F2 trên tập kiểm thử …" → "Hình 4.3. F1 trên tập kiểm thử …" |

Các câu "cao hơn ở cả sáu chỉ số" đã kiểm lại: bỏ F2 thì nhận định vẫn đúng với năm chỉ số còn lại.

**3.3. Hình 4.3:** cắt ô F1 và chú giải từ chính ảnh gốc (`word/media/image6.png`, 1390×498 → 720×475), không vẽ lại, nên số liệu, màu, cỡ chữ không đổi. Khung hiển thị co theo đúng tỉ lệ để chữ trong hình giữ cùng cỡ với các hình khác.

**3.4. Kiểm tra file sau khi sửa:**
- So với bản `3023cd8`, chỉ `word/document.xml` và `word/media/image6.png` khác; các phần khác giữ nguyên từng byte. Số đoạn (603), bảng (34) không đổi.
- Không còn chữ "F2" trong văn bản; không còn "sáu chỉ số".
- `kiem_chung_bao_cao.py` trước đây ghép cột theo vị trí cố định (Precision, Recall, F1, F2, AUROC, AUPRC), nay đọc tên chỉ số ở dòng tiêu đề của từng bảng (hàm `cot_chi_so`). Chạy lại:

| Lượt | Bản báo cáo | Khớp | Lệch | Chưa có nguồn |
| :--- | :--- | ---: | ---: | ---: |
| 09/12 | `3023cd8` (còn F2) | 939 | 0 | 0 |
| 13/12 | `d5d0169` (bỏ F2) | 874 | 0 | 0 |

Tổng giảm đúng 65 số liệu, là các ô F2 đã xóa.

---

### 4. Bài ICCIES: thay HTTP2vec bằng Sec2vec

HTTP2vec (arXiv 2108.01763) chỉ có bản arXiv, không đúng yêu cầu chỉ trích bản đăng chính thức. Sau khi thống nhất với SV1, nhóm bỏ HTTP2vec và trích Sec2vec của cùng nhóm tác giả (ACM SAC 2023, tr. 1154–1162, DOI 10.1145/3555776.3577663):
- Mục Related Work, tiểu mục 2.1 (Web Request Anomaly Detection): bỏ vế nói về HTTP2vec; thêm câu "Sec2vec compares bag-of-words, fastText, and RoBERTa representations of HTTP requests and URLs for classification." sau câu về Babaey.
- Bỏ HTTP2vec khỏi danh sách phương pháp không có code chính thức.
- `citation.bib`: thay mục `http2vec` bằng `@inproceedings{sec2vec}`.

Đã đẩy lên Overleaf.

---

### 5. Việc tuần tới (14/12 - 16/12/2026)

- Theo kế hoạch dòng Tuần 21: **nộp báo cáo cuối kỳ**; SV1 đối chiếu tên, dung lượng file theo quy định ELIT.
- Xuất lại `Baocao.pdf` từ bản đã bỏ F2 (bảng hẹp lại, Hình 4.3 thấp hơn), đối chiếu số trang mục lục và danh mục bảng, hình. `Baocao.pdf` trên repo vẫn là bản còn F2.
- SV1 bổ sung script vẽ đúng Hình 4.8, 4.9 (chiếu riêng); quyết bỏ bản trùng `models/default` hay không; xem câu giải thích cho Hình 4.1 ở mục 2.
