---
## *Tuần 20 (14/12 - 20/12/2026): ôn đề tài, góp ý poster, bổ sung p sau hiệu chỉnh Holm vào báo cáo*

*Ghi chú mốc thời gian: theo lịch của nhóm đây là **Tuần 20** (14/12 - 20/12/2026), tương ứng dòng **Tuần 21** trong file kế hoạch (lùi một tuần do nghỉ lễ 2/9). Các việc ở mục 1–3 làm ngày 21–22/12 và được gộp vào báo cáo tuần này.*

Sản phẩm: `docs/report/Baocao.docx`, `docs/report/Baocao.pdf` (commit `fb4cd7e`), bản poster góp ý `poster_v2.pptx` (chưa đưa lên repo)

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu và phân công thực tế

**Kế hoạch (dòng Tuần 21):** nộp báo cáo cuối kỳ (14/12 - 16/12/2026).

**Thực tế:** nội dung báo cáo đã chỉnh xong ở tuần 19. Tuần này SV2 ôn lại đề tài, đối chiếu số liệu và góp ý poster bản nháp SV1 đưa lên ngày 19/12 (mục 1), xuất lại PDF báo cáo (mục 2) và bổ sung p sau hiệu chỉnh Holm vào Bảng 4.10, 4.11 (mục 3).

---

### 1. Poster

**1.1. Đối chiếu số liệu bản nháp của SV1 (commit `3602f9a`, 21/12):** các số chính đều khớp báo cáo.

| Nội dung trên poster | Số liệu | Vị trí trong báo cáo |
| :--- | :--- | :--- |
| Precision / Recall / F1 / AUROC của MSLG-CAE | 0,9672 / 0,9483 / 0,9576 / 0,9788 | Bảng 4.5 |
| F1 của LSTM-AE / IF / OCSVM / LOF / CNN-AE | 0,9624 / 0,9570 / 0,9512 / 0,9365 / 0,9197 | Bảng 4.5 |
| Recall khi thêm hai thành phần | 0,8895 lên 0,9492 (+5,97 điểm phần trăm) | Bảng 4.8, 4.9 |
| Hệ số chồng lấn (OVL) | 0,208 xuống 0,154 | Mục 4.5 |

**1.2. Bản góp ý `poster_v2.pptx`** (giữ nguyên `poster.pptx` của SV1):
- Thay phần Tóm tắt bằng khối "Bài toán và giải pháp": bộ tự mã hóa có thể tái tạo tốt cả mẫu bất thường (Gong và cộng sự, 2019), từ đó dẫn tới cổng điều tiết và ràng buộc nhất quán.
- Tiêu đề hai khối quy trình thêm "Huấn luyện:" và "Phát hiện:"; ghi mất mát tổng L = L_rec + 0,1·L_con + 10⁻⁵·L_sparse và quy tắc chọn ngưỡng (F1 lớn nhất trên tập xác thực với FPR ≤ 10%).
- Thêm chỉ số FPR 0,1002 cạnh bốn chỉ số chính; tiêu đề biểu đồ thành "So sánh F1 giữa các mô hình chính".
- Hai cột thí nghiệm cắt bỏ đổi tên thành "Chỉ L_rec" và "Thêm L_con + L_sparse"; tách hai cột Kết luận và Giới hạn; thống nhất thuật ngữ "cổng điều tiết".

Kiểm tra: hai số mới (0,1 và 0,1002) đều có trong báo cáo; hiển thị bằng PowerPoint không thấy chữ tràn hay đè khung; không có id hình trùng. Máy SV2 chưa cài phông SVN-Gilroy của tiêu đề (pptx không nhúng phông này) nên tiêu đề hiển thị bằng phông thay thế, cần xem lại trên máy SV1. Mã QR chưa quét thử bằng điện thoại.

---

### 2. Xuất lại PDF báo cáo (21/12, commit `42d554e`)

`Baocao.pdf` trên repo trước đó xuất ngày 09/12 (commit `3023cd8`), còn F2. Xuất lại từ bản đã bỏ F2: 89 trang, không còn F2; 127/127 mục trong mục lục và danh mục bảng, hình đúng số trang; các bảng và Hình 4.3 hiển thị đúng.

---

### 3. Bổ sung p sau hiệu chỉnh Holm vào Bảng 4.10, 4.11 (22/12, commit `fb4cd7e`)

Hai bảng kiểm định ghép cặp trước đây chỉ ghi p gốc; p sau Holm nằm rải trong đoạn văn mục 4.4.1. Nay mỗi ô ghi **p gốc / p sau Holm**, ví dụ `p = 0,029 / 0,086`, để thấy ngay kết luận nào vẫn đứng sau hiệu chỉnh.

- **Nguồn số:** tính lại t-test ghép cặp và Holm từ file kết quả: `results_w11_GK_02/five_seed_results.csv` cùng `sota_results.csv` của Deep SVDD, MemAE, NeuTraL AD (Bảng 4.10, họ 8 phép so sánh); `results_w11_GK_01/ablation_results.csv` (Bảng 4.11, họ 5 cặp). Hàm Holm dùng lại `src/python/week12/hieu_chinh_holm.py`. Cả 39 ô (24 + 15) khớp chênh lệch, số lần chia và p gốc đang có trong báo cáo; p sau Holm khớp `src/python/week12/ket_qua/hieu_chinh_holm.json` và `doi_chung_sota.json`.
- **Câu chữ ở 4.4.1:** câu giải thích bảng nêu rõ hai giá trị p và cách tính chênh lệch ở Bảng 4.11; câu về tổ hợp mất mát bổ sung F1 sau Holm: "mức tăng Recall và F1 do tổ hợp mất mát có p = 0,086 và 0,090".
- **Cách sửa:** chỉ đổi `word/document.xml`, các phần khác của file giữ nguyên từng byte. Ô bảng không thêm dòng nên báo cáo vẫn 89 trang; so bản xuất trước và sau bằng Word, chỉ trang 47–49 khác, mục lục và danh mục bảng không đổi.
- **PDF:** xuất lại bằng Word sau khi sửa, có đủ nội dung mới. Lần lưu này Word còn đổi ngày trang bìa thành 25/12/2026 và đổi cách lưu ký hiệu trong công thức (`−` → `-`, `∗` → `*`); PDF vẫn hiển thị ký hiệu như cũ.

Năm ô có p gốc < 0,05 nhưng p sau Holm ≥ 0,05:

| So sánh | Chỉ số | p gốc / p sau Holm |
| :--- | :--- | :---: |
| MSLG-CAE với One-Class SVM | Recall | 0,027 / 0,108 |
| MSLG-CAE với One-Class SVM | F1 | 0,027 / 0,107 |
| Có cổng: thêm L_con và L_sparse | Recall | 0,029 / 0,086 |
| Có cổng: thêm L_con và L_sparse | F1 | 0,030 / 0,090 |
| Đầy đủ: tinh chỉnh và đổi điểm | AUROC | 0,035 / 0,106 |

Bốn ô đầu và ô cuối đã được đoạn văn nêu từ trước, trừ F1 của tổ hợp mất mát (nay đã bổ sung).

---

### 4. Việc tuần tới

- SV1 xem bản poster góp ý, nhóm chốt bản poster cuối; xem tiêu đề trên máy có phông SVN-Gilroy và quét thử mã QR.
- SV1 đồng bộ bản báo cáo mới (`fb4cd7e`) trước khi sửa tiếp, tránh ghi đè phần bổ sung Holm.
- Tiếp tục ôn đề tài, chuẩn bị nội dung trình bày.
