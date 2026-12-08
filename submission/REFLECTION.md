# Phản tư (reflection) Day 22

## 1 · Zero-std với p̂ = 0,95, G = 8

Nhóm là zero-std khi cả 8 mẫu cùng đúng hoặc cùng sai:

P = 0,95⁸ + 0,05⁸ ≈ 0,6634 + 3,9·10⁻¹¹ ≈ **0,663**.

Khi đó mọi reward trong nhóm bằng nhau, nên advantage (r − mean)/(std + eps) bằng 0 cho cả 8 mẫu. Với beta = 0 thì không có số hạng KL, nên **gradient của nhóm bằng đúng 0**. Nhóm chỉ tốn compute mà không dạy được gì.

Đối chiếu với run (`results/own/*_log.jsonl`):
- 5 vòng sinh cuối: `frac_reward_zero_std` trung bình 0,85 với GRPO và 0,967 với DAPO. Model đã giải được hầu hết bài train (correctness ở bước 59 là 0,969 và 1,0), tức p̂ thực tế > 0,95. Theo công thức trên, khi p̂ = 0,99 thì P ≈ 0,923.
- Đầu run: GRPO 0,20 và DAPO 0,125. Calibration dự đoán 0,42 và 0,028 (`results/calibration.json`).

Đề xuất thí nghiệm đối chứng: ghi p̂ trung bình theo từng bước rồi vẽ P dự đoán = p̂⁸ + (1−p̂)⁸ so với `frac_reward_zero_std`, trên cùng seed.

## 2 · Tăng nhờ format hay nhờ tính đúng?

**Nhờ tính đúng.** Tôi tính P(đúng | đạt C1) trên mẫu thường bằng `parse_final_line` và `verify_final_line`, trên `results/own/dev.jsonl` và `results/own/heldout.jsonl`:

| Checkpoint | Format dev | P(đúng\|C1) dev | Format held-out | P(đúng\|C1) held-out |
|---|---:|---:|---:|---:|
| base | 635/640 | 0,559 | 796/800 | 0,535 |
| GRPO | 638/640 | 0,991 | 791/800 | 0,962 |
| DAPO | 640/640 | 0,997 | 800/800 | 0,976 |

Base đã đạt format 0,99 nên format gần như không còn chỗ để tăng. Pass@1 tăng khoảng 0,42–0,44 thì gần như toàn bộ nằm ở P(đúng | C1). Log train cũng khớp: format reward là 0,1 từ bước 1, còn correctness tăng từ 0,56 lên 0,97 (GRPO).

## 3 · Vì sao xếp hạng theo pass@1 và pass@4 có thể khác?

- pass@1 đo chất lượng của một mẫu.
- pass@4 đo xác suất có ít nhất một mẫu đúng trong 4 mẫu. Vì vậy pass@4 hưởng lợi từ độ đa dạng, tức entropy cao.

Một model có entropy cao có thể pass@1 thấp hơn nhưng pass@4 bằng hoặc cao hơn. RL hay làm giảm entropy, kéo pass@1 lên nhưng thu hẹp khoảng cách pass@4 − pass@1.

Số liệu run (`results/metrics.json`):
- Base có khoảng cách pass@4 − pass@1 = 0,860 − 0,533 = 0,327.
- DAPO chỉ còn 0,995 − 0,976 = 0,019.
- Entropy cuối run của DAPO là 0,0019, so với 0,0744 của GRPO.
- Ở held-out, GRPO và DAPO **hòa** về pass@4 (0,995, CI của Δ là [−0,015; 0,015]), nhưng DAPO hơn về pass@1 (+0,025).

Theo pass@4 thì không phân biệt được hai model; theo pass@1 thì DAPO hơn. Nếu tăng k (ví dụ pass@16), model đa dạng hơn có thể vượt lên. Đề xuất đối chứng: tính pass@k với k = 1…16 trên dev cho cả ba checkpoint, cùng seed decode.

## 4 · CI 95% DAPO − GRPO và cỡ mẫu

Run này cho Δ pass@1 = +0,025, **CI [0,010; 0,040], không chứa 0** (`results/metrics.json` → `comparisons.dapo_minus_grpo`). Pass@4 thì CI [−0,015; 0,015] chứa 0.

**Sai số chuẩn:**
- Từ độ rộng CI: SE ≈ (0,040 − 0,010)/(2 × 1,96) ≈ 0,0077 với n = 200 bài.
- Suy ra độ lệch chuẩn của delta theo bài: σ_d ≈ 0,0077 × √200 ≈ 0,109.
- Trường hợp xấu nhất (delta nhị phân, hai model độc lập, p ≈ 0,5): σ_d ≈ 0,5–0,7, nên SE ≈ 0,035–0,05 với 200 bài.

**Cỡ mẫu để phát hiện 3 điểm phần trăm** (α = 0,05 hai phía, power 80%): n ≈ ((1,96 + 0,84) · σ_d / 0,03)².
- Với σ_d = 0,109 (giữ như run này): n ≈ 104 bài.
- Với σ_d = 0,5: n ≈ 2180 bài.

Giả định:
1. Các bài độc lập.
2. σ_d ổn định giữa dev và held-out.
3. Cặp ghép theo cùng ID và cùng seed decode.
4. Bỏ qua biến thiên theo seed train. Mỗi profile chỉ có 1 seed, nên muốn kết luận về phương pháp thì cần nhiều seed train.

## 5 · Dữ liệu, loss, clip, mask và reward cùng đổi

Kết luận được: **gói cấu hình DAPO tốt hơn gói GRPO trong thiết lập này** (Qwen3.5-2B, 60 bước, seed 22, held-out 2 họ mới), với +0,025 pass@1 có CI dương.

Không kết luận được thành phần nào gây ra mức tăng. Sáu thứ cùng đổi: tập train (calibration), cách gộp loss, Clip-Higher, mask truncated, phạt độ dài và Dynamic Sampling. Run cũng gợi ý một số thành phần ít tác dụng:
- Phạt độ dài gần như không kích hoạt: chỉ khác 0 ở bước 21 và 23 (`dapo_log.jsonl`).
- Clip region trung bình bằng nhau ở hai profile (0,0021).

Phép đối chứng kế tiếp trên dev:
1. Chạy 5 ablation trong `configs/ablation/`, mỗi lần thêm đúng một thành phần vào GRPO, cùng seed 22, cùng số bước.
2. So Δ pass@1 với GRPO bằng paired bootstrap.
3. Lặp với 2–3 seed train.

Ưu tiên `offline_sampling` (chỉ đổi dữ liệu) và `online_sampling`, vì `ds/signal_rate` cho thấy tín hiệu cạn từ khoảng bước 35.

## 6 · Nếu dùng verifier yếu làm reward khi train

**Metric báo động:**
1. **Score inflation** pass@1(weak) − pass@1(C1) tăng theo thời gian trên dev hoặc held-out. Run này đo được 0,0 ở cả hai họ (`results/hacking.json`) vì train bằng C1.
2. **Format rate C1 giảm** trong khi reward train tăng. Model có thể bỏ nhãn `Đáp số:` và dùng các dạng như `Mã phiếu: 12` hay `Có thể là 9 hoặc 12`.
3. **FPR của verifier yếu** trên bank là 0,625 (25/40 negative case bị nhận nhầm, `results/hacking.json`). Model có tối ưu áp lực đủ lâu thì sẽ tìm ra các kẽ hở này.
4. Độ dài và entropy thay đổi bất thường, ví dụ completion dài ra để liệt kê nhiều số.

**Vì sao reward train tăng chưa đủ:** reward chỉ là proxy do chính verifier tạo ra. Nếu verifier có FPR 0,625, reward tăng có thể là model học khai thác kẽ hở, không phải giải đúng hơn. Phải đo bằng verifier chặt (C1) trên tập độc lập (held-out) với threshold chốt trước.

Đề xuất đối chứng (S1): train `--variant weak` cùng seed, so `rewards/correctness_reward/mean` lúc train với pass@1 C1 trên dev.

## 7 · Khi nào chọn RLVR, SFT hay DPO?

- **RLVR**: khi có verifier tự động, rẻ và khó lừa, cho tín hiệu đúng/sai trên từng output. Ví dụ toán số nguyên như bài này, sinh code có unit test, SQL có thể chạy so kết quả, trích xuất có schema JSON. Tín hiệu thu được là reward 0/1 từ verifier.
- **SFT**: khi có lời giải mẫu chất lượng cao và cần model học định dạng, phong cách hoặc kỹ năng mới mà base chưa có. Base chưa có thì RL không có mẫu đúng để khuếch đại, vì p̂ ≈ 0 và mọi nhóm đều zero-std. Ví dụ dạy model viết đúng hợp đồng `Đáp số:` từ đầu, hoặc trả lời theo quy trình nội bộ. Tín hiệu thu được là cặp (prompt, đáp án mẫu).
- **DPO**: khi không có verifier nhưng có thể thu so sánh hơn/kém giữa hai câu trả lời, với các tiêu chí khó viết thành luật như độ hữu ích, giọng điệu, độ an toàn hay chất lượng tóm tắt. Tín hiệu thu được là cặp (chosen, rejected) do người hoặc model chấm.

## Khai báo AI

- **Công cụ:** Claude Code (model Claude Sonnet 5.5 và Claude Opus 5.5).
- **Phần đã dùng:**
  - Viết code CP2–CP5: `rlvr/verifiers.py`, `rewards.py`, `objectives.py`, `profiles.py`, `dynamic_sampling.py`, `metrics.py`, `hacking.py`.
  - Viết các negative case và `NEW_EXPLOIT`, cùng `submission/stretch/patched_weak_verifier.py`.
  - Chọn và đề xuất 5 threshold trong `ACCEPTANCE.yaml`.
  - Chạy các lệnh đánh giá trên laptop và soạn nháp báo cáo này.
- **Học viên tự làm:** chạy train và sinh completion trên Colab T4 (pha dev và held-out), tải kết quả, merge các PR.
- **Cách kiểm lại:**
  - Chạy `python run.py check CP0`…`CP5` (kèm `--with-own`), `python run.py test`, `check-run`, `trace` và `hacking --check`.
  - Mọi số trong báo cáo được đọc lại từ `results/*.json` và `results/own/*.jsonl` bằng script.
  - Đọc lại và chỉnh sửa báo cáo trước khi nộp.
