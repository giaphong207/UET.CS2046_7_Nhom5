# SP3 – Đính kèm: lịch sử hội thoại gốc (raw)

> Theo Mục II.2.2: "Nhóm có thể đính kèm lịch sử hội thoại gốc và sử dụng bảng tổng
> hợp để giải thích các quyết định của mình." File này chứa **trích prompt + phản hồi
> gốc** cho 10 mã AI-001…AI-010 (xem `SP3_ai_usage_log.md`).
>
> **Cách điền (bắt buộc trước khi nộp):** tại mỗi mục, paste **nguyên văn** nội dung
> hội thoại từ Claude desktop (chức năng export/copy lịch sử), KHÔNG paraphrase — đề
> yêu cầu "nội dung đầy đủ của prompt" và "nội dung đầy đủ của phản hồi từ AI". Giữ cả
> các lượt chỉnh prompt.

## A.1 — AI-001 (Kế hoạch B1/B2/B3)
**Prompt gốc:** _(paste nguyên văn từ hội thoại)_
**Phản hồi gốc (ý chính + đoạn trích quan trọng):** _(paste)_
**Bằng chứng kiểm chứng:** output EDA thật cho thấy có label noise 2,41% nhưng **không**
có sentinel 777/888/999 → xác nhận phần "bổ sung bước kiểm noise + rà sentinel" do
nhóm thêm là cần thiết.

## A.2 — AI-002 (Script EDA Kaggle)
**Prompt gốc:** "làm cho tôi B1 hoàn chỉnh" / "tôi dùng kaggle để chạy và ko bật được
internet nên chạy trên dataset"
**Phản hồi:** script EDA (8 section: overview, missing, sentinel, target/imbalance,
per-class, correlation, lift, plots + block Insights).
**Kiểm chứng:** log chạy thật mở đầu `[OK] Tim thay 3 CSV (noi dung: /kaggle/input/
datasets/alexteboul/...)` + 9 CSV + 30 plots.

## A.3 — AI-003 (Sửa bug target sai)
**Prompt gốc:** "sửa lỡi" + ảnh log WARN (0 CSV) → sau đó dán toàn bộ log v1.
**Phản hồi:** giải thích nguyên nhân (dataset đổi tên cột thành `Diabetes_012`/
`Diabetes_binary`, không phải `Diabetes` theo BRFSS gốc → fallback sai sang `Income`).
**NỘI DUNG LOẠI BỎ:** block tệp 3-lớp lần chạy v1 (tỷ lệ "9,2×", corr Education 0,45) —
phân tích theo biến **Income**, vô giá trị. Thay bằng kết quả chạy lại (46,1×, GenHlth).

## A.4 — AI-004 (Diễn giải EDA, chốt chiến lược B3)
**Prompt gốc:** (dán log v2 đã verify)
**Phản hồi:** chốt bài toán 2-lớp chính / 3-lớp phụ; thứ tự B3 (dedup → noise →
resample); tiêu chí chọn = recall+F1 lớp bệnh trên 5-fold stratified CV.
**Kiểm chứng:** mọi số lấy trực tiếp từ output script (46,1×; 9,42%; 2,41%; GenHlth
r=0,3026; lift 2,72×) — **không lấy từ phản hồi AI**.

## A.5 — AI-005 (Pipeline B2/B3 theo protocol)
**Prompt gốc:** (ảnh 4 tiêu chí đánh giá: AP / ngưỡng / ablation / paired bootstrap)
**Phản hồi:** pipeline 1-cell Kaggle + fallback numpy SMOTE/ADASYN.
**NỘI DUNG BỔ SUNG (do nhóm):** dedup **lần 2** sau majority-vote (các dòng trong cùng
nhóm thành trùng nhau sau khi gán nhãn) — không có trong phản hồi ban đầu; phát hiện
khi test thật.

## A.6 — AI-006 (Chạy thật, kiểm tra log, báo cáo, GitHub)
**Prompt gốc:** (dán log 3459s) "kiểm tra xem log đã đúng ý chưa, và tạo file báo cáo
và hướng dẫn tôi up lên github"
**Phản hồi:** rà 7 điểm đạt; báo cáo B2/B3; checklist GitHub.
**Kiểm chứng:** tính lại confusion matrix từ TP/FP/FN/TN (10/10 dòng khớp), split
trùng B4, AP/AUC = 0,4368/0,826.

## A.7 — AI-007 (B2/B3 bản hoàn hảo — có internet)
**Prompt gốc:** "tôi có thể dùng internet nên hãy viết lại cho hoàn hảo"
**Phản hồi:** LightGBM + imbalanced-learn chuẩn; vá 3 bug thật (np.save 3 mảng,
`nn.kneighbors(...)[0]`, dòng F1 3-lớp argmax→predict()).
**Kiểm chứng:** crash-test `main()` trên data mô phỏng trước khi chạy thật; 3459s khớp.

## A.8 — AI-008 (B4 code + báo cáo)
**Prompt gốc:** "viết code kaggle cho B4" / "đây là log B4 hãy làm như B1 B2 B3"
**Phản hồi:** script B4 (7 phương pháp × 5 k, selector in-fold, permutation importance)
+ báo cáo 8 mục.
**Kiểm chứng:** 7 kiểm tra qua máy (split trùng B2/B3; AP/AUC = 0,4368/0,826; k=21
đồng nhất 7 phương pháp; lgbm_gain ≡ rfe_lgbm; bootstrap dAP=0).
**Ghi chú kỹ thuật:** LightGBM đa luồng gây lệch float ~1e-6 trên vùng F1 phẳng →
recall/MCC nhạy ngưỡng lệch nhẹ (0,620/0,374 vs B2/B3 0,595/0,372); khắc phục:
`deterministic=True`.

## A.9 — AI-009 (Thấu repo, vá lỗi)
**Prompt gốc:** "kiểm tra cây thư mục này có lỗi gì không" / "cây thư mục này đã ổn chưa"
**Phản hồi:** phát hiện `.gitignore` chặn `idx_*.npy`; thiếu SP1/SP3; trùng idx ở B4;
câu B4 dòng 9 viết ngược; `run_log.txt` chưa phải log thật.
**Kiểm chứng:** 48 file, 0 link gãy; md5 `idx_*.npy` B2/B3 = B4; `git check-ignore`.

## A.10 — AI-010 (SP1 + references.bib + audit DOI)
**Prompt gốc:** "làm a và b cho tôi"
**Phản hồi:** SP1 (decision log D1–D9) + `references.bib` + audit tham chiếu.
**Phát hiện của audit (bắt buộc kiểm chứng trước khi in):**
- **[2] ADASYN** được ghi "Seo et al. 2011" — **nghi ngờ không phải nguồn gốc**; bản gốc
  là **He, Garcia & Li, IEEE TNN 2009, DOI 10.1109/TNN.2009.2025615** (bổ sung trong
  `references.bib` mục [18]).
- **[5] Davis & Goadrich (IJCNN 2006)** DOI thường gặp: **10.1109/IJCNN.2006.4751417** —
  *tra lại trên doi.org trước khi in* (IEEE có thể đổi mã hậu tố).
- **[13] Ragwitz & Rish (AAAI 2008)**: **không có DOI** (proceedings AAAI pre-2009).
- **[9] trùng số**: nội dung SP1 dùng [9] cho cả LightGBM lẫn Guyon — tách LightGBM ra
  **[16]** (Ke et al., NeurIPS 2017, arXiv:1703.05964).
- **Thiếu [17]**: permutation importance gốc = **Altmann et al. 2010, BMC Genomics,
  DOI 10.1186/1471-2105-11-576**.

## A.11 — AI-011 (Sửa 5 lỗi L1–L5 + chạy lại)
**Prompt gốc:** "tôi phải chỉnh sửa theo đề cương và hãy xem file này nó đã phù
hợp chưa" / "giúp tôi sửa" / (dán log chạy 3900s)
**Phản hồi:** 4 patch code (tune_hyperparams, resample round discrete, B2B3 report
mục 4b, bib ADASYN/LightGBM/Altmann) + cập nhật số theo log mới.
**Kiểm chứng:** crash-test stub (round discrete chỉ còn {0,1}; tune trả best params);
log thật: 4/4 ΔAP bootstrap khớp AP test; tune làm AP tăng 0,4368→0,4413 (chứng minh
bước tune có tác dụng, không vô hiệu).
