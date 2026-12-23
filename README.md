# paic-lab — Reconstruction error in population-adjusted indirect comparisons, exact toy census

Mô hình đồ chơi tự định nghĩa tường minh, lấy cảm hứng từ abstract của
*Reconstruction error in population-adjusted indirect comparisons*
(Jonas Esser, Daniel Saure; arXiv:2612.36680, nộp 22/12/2026).
**Chỉ đọc abstract** — lab này không tái lập định nghĩa, chứng minh hay
ví dụ của tác giả; mọi định nghĩa dưới đây là của lab.

## Mô hình

- Hai covariate nền `X, Y ∈ {−1, 0, 1}`, phân phối chung chưa biết `p`
  trên 9 ô, xác suất `Fraction` exact.
- Thử nghiệm đích chỉ công bố moment tổng hợp: trung bình, moment bậc
  hai và `E[XY]` (tương đương mean/SD/correlation). Trên hỗ trợ 3 điểm,
  mean + moment bậc hai của từng covariate đã ghim **toàn bộ marginal**
  của nó — nên ở đây marginal được biết exact, mạnh hơn thực tế thường.
- Hiệu quả điều trị có điều kiện `tau(x, y)` được biết exact (mô hình
  kết cục đúng); đại lượng đích là `E_p[tau]`. **Reconstruction error**
  là sai số do lấy trung bình `tau` trên phân phối covariate tái cấu
  trúc thay vì `p`.
- Tập phân phối khớp moment công bố là một đa diện; lab liệt kê mọi
  đỉnh của nó exact (basic feasible solution, hỗ trợ ≤ 6 ô) nên
  **khoảng nhận dạng** `[min, max]` của `E[tau]` là sắc và đạt được.
  LP float (simplex tự cài) chỉ dùng cho bảng hỗ trợ 4 mức và moment
  làm tròn, có test đối chiếu với liệt kê exact.

Chạy test: `python3 -m unittest discover -s tests` (25 test, ~3 giây).
Benchmark 8 bảng: `python3 -m benchmarks.bench` (~27 giây).
Thư viện chuẩn thuần.

## Phát hiện chính (số liệu từ benchmark)

- **Affine thì nhận dạng, phi tuyến thì không — khoảng cách rất lớn.**
  `tau` affine theo các hàm moment công bố (`1, x, y, x², y², xy`) có
  bề rộng khoảng nhận dạng **đúng 0** ở mọi phân phối census 200.
  Mọi `tau` phi tuyến đều có khoảng rộng: `x²y` trung bình **0,527**
  (tối đa 0,783, trên thang giá trị [−1, 1]), `1{x=y}` 0,411,
  ngưỡng `1{x+y≥1}` 0,297, góc `1{x=1,y=1}` 0,198. Phần dư của `tau`
  sau chiếu lên span moment quyết định: dư bằng 0 ⇔ nhận dạng.
  Ngay cả khi `p` độc lập hoàn toàn (đều trên 9 ô), khoảng vẫn rộng —
  không nhận dạng là tính chất của moment công bố, không phải của `p`.
- **Ví dụ sai dấu sạch.** Trọng số ô (hàng `x = −1, 0, 1`):
  `[2,2,2] / [6,0,0] / [0,1,6]` trên 19. Moment công bố:
  `E[X]=1/19, E[Y]=0, E[X²]=13/19, E[Y²]=16/19, E[XY]=6/19`.
  Với `tau = x²y`, hiệu ứng thật là `6/19 ≈ 0,316`, khoảng nhận dạng
  đúng `[−6/19, 6/19]`, nhưng **mọi** tái cấu trúc đều cho ≈ 0:
  độc lập 0, tuyến tính 6/779, chiếu bậc hai 0, max-entropy 0,009,
  Gaussian copula 0,010, Gaussian rời rạc hoá 0,008. Dịch `tau` đi một
  hằng số để hiệu ứng thật là +0,02 thì cả sáu ước lượng đều âm —
  sai dấu dù mô hình kết cục đúng và moment khớp exact.
- **Khớp moment exact không cứu được.** Census 200 × 9 `tau` phi tuyến
  (1.800 trường hợp): MAE độc lập 0,0387; tuyến tính khớp correlation
  0,0248; max-entropy 0,0244; Gaussian copula 0,0244; chiếu bậc hai
  0,0277. Ba phương pháp khớp mọi moment exact vẫn còn ~63% MAE của
  phương pháp bỏ qua correlation. Điểm giữa khoảng nhận dạng có MAE
  0,0353 (tệ hơn max-entropy trung bình) nhưng là ước lượng duy nhất
  có bảo đảm minimax `|sai số| ≤ bề rộng/2`: max-entropy/copula vượt
  bảo đảm đó 1/1.800 trường hợp, tuyến tính 8/1.800, độc lập 109/1.800.
- **Gaussian rời rạc hoá ngây thơ là phương pháp tệ nhất.** Lấy mẫu
  normal hai chiều theo mean/SD/corr công bố rồi cắt ô tại ±0,5 cho
  phương sai chỉ ~0,82 lần phương sai công bố (co hệ thống về 0):
  MAE 0,0645 (gấp 2,6 lần max-entropy), lệch `E[XY]` trung bình
  0,0268, và tỉ lệ sai dấu ở hiệu ứng thật +0,02 là **57,6%** so với
  ~20% của các phương pháp khớp moment và 26,3% của điểm giữa khoảng.
  Gaussian copula (ngưỡng theo quantile marginal, khớp `E[XY]`) thì
  ngang max-entropy — vấn đề nằm ở rời rạc hoá, không ở họ Gaussian.
- **Tái cấu trúc "đẹp" có thể không phải phân phối.** Tuyến tính
  `px·py·(1 + c(x−mx)(y−my))` khớp mọi moment exact nhưng âm khối
  lượng ở 2/200 census; chiếu bậc hai âm ở 18/200. Ở coupling cực trị
  (comonotonic, bề rộng khoảng = 0, đã nhận dạng) tái cấu trúc tuyến
  tính vẫn sai 0,055 cho `x²y` vì ước lượng nằm ngoài khoảng — cắt
  (clip) rồi chuẩn hoá lại không sửa được điều này (MAE không đổi).
- **Thêm moment giúp theo đúng hướng của `tau`, không giúp đều.**
  Thang thông tin (bề rộng trung bình, census 120): chỉ mean →
  `x²y` 0,995 / góc 0,448; +SD → 0,545 / 0,279; +correlation →
  0,523 / 0,198; +moment bậc ba chéo (`E[x²y], E[xy²]`) → `x²y` đúng 0
  nhưng `1{x=y}` vẫn 0,280 (cần `E[x²y²]`); đủ 9 moment mới nhận dạng
  toàn bộ phân phối. Correlation gần như không giúp `x²y`
  (0,545 → 0,523) nhưng cắt bề rộng `1{x=y}` hơn một nửa (0,837 → 0,405).
- **Tương quan mạnh thu hẹp khoảng nhưng không đơn điệu.** Marginal cố
  định, trộn độc lập → comonotonic theo `t`: bề rộng `x²y` đứng yên
  0,450 tới `t=1/4` rồi mới co về 0 tại `t=1`; bề rộng góc còn **tăng**
  0,200 → 0,229 trước khi co. Sai số độc lập tăng tuyến tính theo `t`,
  sai số max-entropy đạt đỉnh giữa chừng (0,018 tại `t=1/2`) rồi về 0
  ở biên nhận dạng. Phía countermonotonic, tái cấu trúc tuyến tính
  exact cho `x²y` ở mọi `t` — tính chất của họ này, không phải định lý.
- **Hỗ trợ nhị phân thì nhận dạng, 3 mức đã không.** `X, Y ∈ {−1, 1}`:
  bề rộng 0 (moment ghim toàn bộ phân phối chung). 3 mức: bề rộng
  `x²y`/thang giá trị 0,250; 4 mức: 0,288. Bước nhảy nhận dạng nằm
  ngay ở mức giá trị thứ ba.
- **Làm tròn moment công bố là thuế thật.** Bề rộng `x²y` trung bình
  0,525 exact → 0,527 (3 chữ số thập phân) → 0,542 (2 chữ số) →
  **0,677 (1 chữ số, +29%)**. Moment làm tròn 1 chữ số phá thông tin
  nhiều hơn toàn bộ đóng góp của correlation cho `x²y`.
- **Nhiễu mẫu và lỗi mô hình cộng thêm trên sàn reconstruction.**
  Moment công bố ước lượng từ mẫu đích cỡ `n` (max-entropy, `x²y`):
  MAE 0,080 (`n=50`) → 0,061 (`n=200`) → 0,052 (`n=1.000`) → sàn
  0,0487 khi moment exact — mẫu lớn không xoá được reconstruction
  error. Lỗi mô hình kết cục phi tuyến RMS `b` cộng gần như độc lập:
  RMS tổng 0,067 → 0,077 khi `b=0,5`, triệt tiêu lẫn nhau chỉ
  30–40% trường hợp. Hai nguồn lỗi tách được về mặt kế toán nhưng
  không tự triệt tiêu.

## Giới hạn

Hỗ trợ 3 điểm làm marginal biết exact từ mean/SD — ngoài thực tế
covariate liên tục còn ít thông tin hơn, nên các bề rộng ở đây là
cận dưới lạc quan của vấn đề. Census là phân phối trọng số nguyên
ngẫu nhiên có seed, không phải phân phối covariate lâm sàng thật.
Lab không tái lập ví dụ hay đặc trưng hoá của tác giả bài báo.

## English summary

Exact toy census of PAIC reconstruction error: covariates on
{-1,0,1}^2, only means/second moments/cross-moment published, outcome
model known exactly. Affine conditional effects are identified
(interval width exactly 0); every nonlinear effect has a wide sharp
identification interval (mean width 0.53 for tau=x^2y). Moment-matching
reconstructions (max-entropy, Gaussian copula, linear) still keep
~63% of the independence MAE and get the sign wrong ~20% of the time
at a true effect of +0.02; naive discretised-Gaussian reconstruction
shrinks variance to ~0.82x and gets the sign wrong 58% of the time.
A clean wrong-sign example has true effect 6/19, identification
interval [-6/19, 6/19], and every reconstruction estimating ~0.
Rounding published moments to 1 decimal widens the interval by 29%;
large target samples do not remove the reconstruction-error floor.
