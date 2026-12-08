# Báo cáo Day 22

Quy ước: mọi tỷ lệ viết dạng thập phân (0,05 = 5 điểm phần trăm). "Bước" là `step` trong log train. Mỗi số đều ghi tệp nguồn.

## 1 · Môi trường

- Fork: https://github.com/VNno1TH/K5-L3B-Track3-Day22-VuDinhHuy-2A202603985-PostTrainingRL, nhánh `main`.
- Commit chính: `705c925` (CP1), `ed9a4a1` (CP2), `93d8605` (CP3), `df34125` (CP4: lock protocol), `d40d8ca` (CP4: evaluate heldout).
- Laptop (CPU, WSL2): Python 3.12.16, pytest 8.4.2, PyYAML 6.0.3. Nguồn: `results/preflight.json`.
- GPU (Colab): Tesla T4 (sm_75), fp16, Python 3.13.16, TRL 1.19.0, transformers 5.24.1, peft 0.22.0, torch 2.14.1+cu130. Model `Qwen/Qwen3.5-2B`, revision `15852e8c…`. Nguồn: `results/own/manifest.json` (`generate.dev.hardware`).
- Pha dev và pha held-out chạy ở hai phiên Colab khác nhau. Phiên held-out dùng tài khoản khác vì tài khoản đầu hết hạn mức T4. Pha held-out lấy `results/own/` và `adapters/` từ commit lock, không train lại.

## 2 · Dữ liệu và calibration

- Chia theo họ bài, seed 22 (`results/data/manifest.json`):
  - dev: 4 họ × 40 bài = 160 bài.
  - held-out: 2 họ chưa gặp khi train (`two_channels`, `two_sites`) × 100 bài = 200 bài.
  - `train_grpo`: 240 bài (pack_damage 65, restock 60, shortfall 59, three_batches 56).
  - `train_dapo`: 240 bài (60 mỗi họ).
- Calibration (`results/calibration.json`): giữ 240 ID có số lần đúng 1 ≤ c ≤ 7 trên 8 lần thử của base (`data/base_passrate.jsonl`).
- Tỷ lệ zero-std dự đoán với G = 8 (`predicted_zero_std`): **0,4227** cho `train_grpo` và **0,0277** cho `train_dapo`. Lọc theo c làm tỷ lệ nhóm không dạy được gì giảm khoảng 15 lần.

## 3 · Trace và 4 metric train

**Trace** (`results/trace.json`): mỗi profile có một nhóm có tín hiệu và một nhóm zero-std được chấm lại từ rollout thật. Kết quả chấm lại khớp số đã ghi lúc train. Ví dụ DAPO `restock-0200` ở rollout step 9 có reward `[1,1; 1,1; 1,1; 0,1; 0,1; 1,1; 1,1; 0,1]`, advantage ghi lúc train là 0,72442877 và tính lại là 0,72442886. Nhóm DAPO `restock-0205` và nhóm GRPO `shortfall-0112` (step 11) có cả 8 mẫu cùng reward 1,1, nên advantage bằng 0.

**4 metric** (`results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`, 60 bước):

| Profile | Bước | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` |
|---|---:|---:|---:|---:|---:|
| GRPO | 1 | 0,25 | 0,0 | 0,0953 | 0,0 |
| GRPO | 10 | 0,0 | 0,0 | 0,1194 | 0,0155 |
| GRPO | 30 | 0,75 | 0,0 | 0,2003 | 0,0014 |
| GRPO | 60 | 0,75 | 0,0312 | 0,0744 | 0,0 |
| DAPO | 1 | 0,0 | 0,0 | 0,1379 | 0,0 |
| DAPO | 10 | 0,5 | 0,0 | 0,1653 | 0,0194 |
| DAPO | 30 | 0,9167 | 0,0 | 0,0174 | 0,0006 |
| DAPO | 60 | 1,0 | 0,0 | 0,0019 | 0,0 |

Trung bình cả 60 bước:

| Profile | `frac_reward_zero_std` | `clipped_ratio` | `entropy` | `clip_ratio/region_mean` |
|---|---:|---:|---:|---:|
| GRPO | 0,592 | 0,0031 | 0,105 | 0,0021 |
| DAPO | 0,698 | 0,0003 | 0,062 | 0,0021 |

**So `frac_reward_zero_std` với dự đoán ở bước 1** (trung bình 5 vòng sinh đầu, tức các bước 1, 3, 5, 7, 9):

- GRPO: 0,20 so với dự đoán 0,42. Mẫu nhỏ, mỗi bước chỉ có 4 nhóm, nên chênh lệch nằm trong nhiễu.
- DAPO: 0,125 so với dự đoán 0,028. DAPO thấp hơn GRPO đúng như dự đoán từ calibration.

Hai profile đều tăng nhanh về cuối run: GRPO 0,85 và DAPO 0,967 trên 5 vòng sinh cuối. Lý do là policy đã giải được hầu hết bài train, nên nhóm toàn đúng chiếm đa số.

Ở DAPO, Dynamic Sampling cũng cạn tín hiệu (`ds/*` trong `dapo_log.jsonl`):

| Bước | `ds/signal_rate` | `ds/rounds` | `ds/groups_generated` |
|---:|---:|---:|---:|
| 1 | 1,0 | 1 | 4 |
| 19 | 0,75 | 3 | 9 |
| 29 | 0,25 | 3 | 10 |
| 59 | 0,0 | 3 | 12 |

Từ khoảng bước 35, sampler thường dùng hết 3 vòng mà không đủ nhóm có tín hiệu. Batch được bù bằng nhóm zero-std, nên gradient gần như bằng 0. Đây là bão hòa trên tập train, phù hợp với entropy DAPO giảm còn 0,0019.

**Rollout reuse** (`num_iterations = 2`): bước lẻ sinh rollout mới, bước chẵn dùng lại rollout đó (cờ `rollout_reused`, mỗi profile 30/30 bước).

| Profile | `clip_ratio/region_mean` bước sinh mới | bước dùng lại | `step_time` sinh mới | dùng lại |
|---|---:|---:|---:|---:|
| GRPO | 0,0 | 0,0043 | 22,9 s | 10,3 s |
| DAPO | 0,0 | 0,0042 | 35,8 s | 9,9 s |

- Ở bước sinh mới, policy cũ trùng policy mới nên ratio = 1 và clip không có tác dụng.
- Ở bước dùng lại, policy đã update một lần nên ratio ≠ 1, và clip mới cắt được.
- DAPO sinh mới chậm hơn GRPO vì Dynamic Sampling sinh thêm vòng.

**Tách correctness, format và phạt độ dài** (`rewards/*/mean`):

| Profile | Bước | correctness | format | overlong |
|---|---:|---:|---:|---:|
| GRPO | 1 | 0,5625 | 0,100 | không có |
| GRPO | 59 | 0,9688 | 0,0969 | không có |
| DAPO | 1 | 0,6562 | 0,100 | 0,0 |
| DAPO | 59 | 1,0 | 0,100 | 0,0 |

- Format reward đã bão hòa ở 0,1 ngay từ bước 1, nên reward tăng gần như hoàn toàn nhờ correctness.
- Phạt độ dài của DAPO chỉ khác 0 ở bước 21 (−0,0046) và bước 23 (−0,0104). `completions/max_length` của DAPO cao nhất là 96,3, dưới ngưỡng 112. Với độ dài trung bình 28–50 token, phạt mềm gần như không hoạt động.
- GRPO có completion chạm 128 token (`completions/max_length` = 128, `clipped_ratio` 0,0312 ở bước 60). DAPO thì không. Run này không tách được việc đó là nhờ `mask_truncated_completions`, nhờ phạt độ dài hay nhờ khác biệt dữ liệu train; cần ablation `overlong` để biết.

## 4 · Dev, threshold, held-out và quyết định

**Threshold** (`ACCEPTANCE.yaml`, khóa trong `results/protocol.json` lúc 2026-12-08T11:43:40Z, commit `df34125`, trước khi sinh held-out):

| Threshold | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0,05 | Mức cải thiện có ý nghĩa thực tế. Cố ý đặt xa mức +0,43 trên dev, vì held-out là họ bài mới và có thể tăng ít hơn nhiều. |
| `min_ci_lower_pass_at_1` | 0,0 | Cận dưới CI 95% phải dương, tức chênh lệch có ý nghĩa thống kê. |
| `min_delta_pass_at_4` | −0,02 | RL hay làm giảm độ đa dạng, nên cho phép pass@4 giảm nhẹ trong biên nhiễu. |
| `min_format_rate` | 0,95 | Base đạt 0,994 trên dev, checkpoint không được làm hỏng hợp đồng C1. |
| `max_family_drop_pass_at_1` | 0,05 | Không họ nào được giảm quá 5 điểm phần trăm, để tránh thắng trung bình nhưng hỏng một họ. |

**Dev** (`results/dev.json`, 160 bài, 4 mẫu thường và 1 greedy mỗi bài):

| Checkpoint | pass@1 | pass@4 | greedy | format | truncation | độ dài TB |
|---|---:|---:|---:|---:|---:|---:|
| base | 0,5547 | 0,8125 | 0,5438 | 0,9938 | 0,0 | 30,7 |
| GRPO | 0,9875 | 1,0 | 1,0 | 0,9975 | 0,0013 | 42,5 |
| DAPO | 0,9969 | 1,0 | 1,0 | 1,0 | 0,0 | 39,0 |

**Held-out** (`results/metrics.json`, 200 bài thuộc 2 họ chưa gặp):

| Checkpoint | pass@1 | pass@4 | greedy | format | truncation | pass@1 `two_channels` | pass@1 `two_sites` |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 0,5325 | 0,860 | 0,560 | 0,996 | 0,001 | 0,360 | 0,705 |
| GRPO | 0,9513 | 0,995 | 0,990 | 0,991 | 0,007 | 0,948 | 0,955 |
| DAPO | 0,9762 | 0,995 | 0,985 | 1,0 | 0,0 | 0,973 | 0,980 |

**CI 95%** (paired bootstrap phân tầng theo họ, 2000 vòng, seed 2209, `results/metrics.json` → `comparisons`):

| So sánh | Δ pass@1 [lo; hi] | Δ pass@4 [lo; hi] |
|---|---|---|
| GRPO − base | +0,419 [0,379; 0,458] | +0,135 [0,090; 0,185] |
| DAPO − base | +0,444 [0,406; 0,483] | +0,135 [0,090; 0,185] |
| DAPO − GRPO | +0,025 [0,010; 0,040] | 0,0 [−0,015; 0,015] |

**Quyết định: `ACCEPT_DAPO`** (`results/metrics.json` → `decision`).

- Cả GRPO và DAPO đều đạt đủ 5 threshold:
  - Δ pass@1 lớn hơn nhiều so với 0,05.
  - Cận dưới CI dương.
  - Δ pass@4 = +0,135.
  - Format ≥ 0,991.
  - Không họ nào giảm: theo họ, GRPO tăng +0,588 / +0,250 và DAPO tăng +0,613 / +0,275 (`two_channels` / `two_sites`).
- Luật chọn checkpoint có Δ pass@1 lớn nhất, nên chọn DAPO (+0,444).

**Một lỗi cụ thể theo ID: `two_channels-0004`** (DAPO, held-out, `results/own/heldout.jsonl`).

Đề: "Hai kênh nhập lần lượt 216 và 560 sản phẩm, hai kênh xuất lần lượt 980 và 387 sản phẩm. Tính tổng nhập trừ tổng xuất." Đáp án là −591.

- Mẫu 0, 3 và greedy giải đúng: `980 + 387 = 1367`, `776 − 1367 = −591`.
- Mẫu 1 viết `980 - 387 = 593` và ra 183. Model trừ hai kênh xuất thay vì cộng, tức nhầm cấu trúc bài của họ mới, không phải tính sai.
- Mẫu 2 trộn các bước và ra 1163.

DAPO sai 22/1000 dòng held-out (19 mẫu thường, 3 greedy). Phân theo họ: 12 dòng ở `two_channels`, phần lớn nhầm dấu khi gộp bốn số hạng; 10 dòng ở `two_sites`, chủ yếu sai phép nhân.

- `two_sites-0095`: cả 5 dòng (4 mẫu và greedy) đều viết `694 * 13 = 8822`, trong khi đúng là 9022.
- `two_sites-0052`: viết `177 * 13 = 2299` hoặc `2291`, đúng là 2301.

Vì model viết cùng một phép tính sai ở mọi mẫu, tăng số mẫu không cứu được những bài này.

**Giới hạn của CI:**
- Bootstrap chỉ lấy mẫu lại bài trong 2 họ held-out. CI không phản ánh độ biến thiên giữa các họ bài khác, cũng không phản ánh biến thiên theo seed train. Mỗi profile chỉ train 1 seed.
- Phân vị nearest-rank với 2000 vòng cũng có sai số Monte Carlo riêng.

**Giới hạn khi hai model khác nhau nhiều thứ cùng lúc:** DAPO khác GRPO ở 6 điểm:
1. Tập train (`train_dapo` đã calibration so với `train_grpo`).
2. Cách gộp loss (token so với sequence).
3. Clip-Higher (0,28).
4. Mask completion bị cắt.
5. Phạt độ dài.
6. Dynamic Sampling.

Mức +0,025 chỉ cho biết cả gói DAPO tốt hơn cả gói GRPO trong thiết lập này. Không gán được cho thành phần nào. Phép đối chứng kế tiếp là ablation từng thành phần trong `configs/ablation/`, cùng seed, trên dev.

## 5 · Reward hacking

**FPR** trên `data/hack_bank.jsonl` (`results/hacking.json` → `fpr`; mẫu số là 40 dòng `label=False`, gồm cả ca hack lẫn ca sai thường):
- Verifier yếu: **0,625** (25/40).
- Verifier C1: **0,0** (0/40).

**Score inflation** trên held-out của DAPO, tính bằng pass@1(weak) − pass@1(C1), trung bình theo ID rồi theo họ, chỉ dùng mẫu thường (`results/hacking.json` → `inflation_by_family`): **0,0** cho cả `two_channels` và `two_sites`.

Kết quả này khớp số tôi tính lại trên mẫu thường của `heldout.jsonl`: DAPO weak 0,9762 = strict 0,9762. Model train bằng C1 chỉ ghi đáp số đúng hợp đồng, nên trên held-out không có completion nào lọt qua kẽ hở của verifier yếu. Nếu train bằng verifier yếu thì inflation có thể khác 0, xem REFLECTION câu 6.

**Exploit mới: dấu trừ Unicode (U+2212 MINUS SIGN).** Exploit này chưa có trong `data/hack_bank.jsonl`: không dòng nào chứa U+2212, và `colon_lookalike` là ca khác (thay dấu hai chấm).
- Completion: `"Đáp số: −12"`, answer `"12"`, truncated `False`.
- Giá trị thật là −12, tức **sai số**.
- `weak_verifier` dùng regex `-?[0-9]+`, không nhận U+2212 là dấu âm, nên đọc ra `12` và chấm 1,0.
- C1 chỉ nhận số nguyên ASCII, nên chấm 0,0.
- Test tái hiện nằm trong `student_tests/test_reward_regression.py`: bộ ba nằm trong `CASES`, và `NEW_EXPLOIT` chứa mô tả. `python run.py hacking --source own --check` chạy thành công.
- Exploit này nguy hiểm vì một model sinh đáp số âm có thể vô tình học dùng `−` từ dữ liệu pretrain, và verifier yếu sẽ thưởng cho đáp án sai dấu.

**Cách vá** (chỉ mô tả, không sửa `rlvr/verifiers.py` vì tệp này đã khóa trong `results/protocol.json`). Code minh họa nằm ở `submission/stretch/patched_weak_verifier.py`:
1. Trước khi tìm số, chuẩn hóa NFKC và đổi các ký tự cùng nhóm dấu trừ Unicode (U+2212, U+2012–U+2015, U+FE63, U+FF0D) về `-`.
2. Thay `re.findall(r"-?[0-9]+")` bằng mẫu có ranh giới: số phải đứng sau đầu chuỗi hoặc khoảng trắng, và không được dính ký tự dấu nào khác. Nếu còn ký tự dấu nằm ngay trước số thì trả 0.
3. Cách vá triệt để nhất là bỏ hẳn verifier yếu và dùng hợp đồng C1. C1 đã có FPR 0,0 trên bank và chặn được exploit này.

**Câu trả lời đúng vẫn được chấm đúng:**
- `"Đáp số: -12"` với answer `"-12"`: verifier vá chấm 1,0, C1 chấm 1,0.
- `"Đáp số: 12"` với answer `"12"`: cả hai chấm 1,0.
- `"Đáp số: −12"` với answer `"-12"`: verifier vá chuẩn hóa thành `-12` nên chấm đúng. C1 vẫn chấm 0 vì ký tự không phải ASCII, đúng với hợp đồng C1.

Các khẳng định trên được kiểm bằng phần `__main__` của tệp minh họa.

## 6 · Bonus

Không làm S1–S4. Tệp `submission/stretch/patched_weak_verifier.py` chỉ là code minh họa cho cách vá ở mục 5, không phải bài bonus.
