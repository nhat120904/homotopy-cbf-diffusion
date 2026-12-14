# Hướng Nghiên Cứu: Homotopy-Guided Parallel Diffusion + Contingent Barrier Shielding cho Frozen Diffusion Planner

> Tài liệu theo dõi toàn bộ hướng nghiên cứu theo chuẩn khách quan, không tô hồng kỹ thuật: *(1) Bài toán & 4 lỗ hổng cấu trúc của `Diffusion-Planner` đóng băng; (2) Đối chiếu tách bạch công trình đã bình duyệt vs preprint đương thời & tuyên bố đóng góp có kiểm chứng; (3) Thiết kế phương pháp 3 trụ cột kèm cơ sở lý thuyết và công thức; (4) Toàn bộ kết quả thực nghiệm trên tập Dev (`interPlan-80`, `Val14-90`) & giải phẫu lỗi; (5) Quy trình tách bạch Dev / Held-out Test và các hạng mục bắt buộc trước khi viết paper.*

---

## 1. Khoảng Trống Nghiên Cứu: Vấn Đề Cốt Lõi Các Phương Pháp Trước Chưa Giải Quyết Tốt

Quy hoạch quỹ đạo vòng kín (closed-loop motion planning) đối mặt mâu thuẫn cấu trúc giữa **chất lượng lái tự nhiên trong phân phối (`nuPlan Val14 / Test14-hard`)** và **khả năng thoát bế tắc / tránh va chạm trong các tình huống dài đuôi ngoài phân phối (`interPlan`: công trường chắn làn, xe tai nạn, vượt xe đỗ có xe ngược chiều, người đi bộ băng ẩu, chuyển làn mật độ dày)**. Bốn nhánh phương pháp hiện có đều vấp giới hạn riêng:

1. **Học bắt chước / Transformer / Flow & Self-Play (`Urban Driver`, `GC-PGP`, `GameFormer`, `DTPP`, `Flow Planner`, `AWM`, `STR2-800M`):**
   - Tốt trên phân phối chuẩn nhưng chịu **covariate shift** nặng trên `interPlan-80`: các mô hình kinh điển tụt xuống `4–25`; ngay cả các mô hình huấn luyện quy mô lớn hay self-play gần đây (`Flow Planner` NeurIPS'25, `AWM` NeurIPS'26, `STR2-800M`) cũng chỉ đạt quanh `35–46` trên `interplan10`.
2. **Thuần luật & đề xuất hình học (`IDM`, `PDM-Closed` CoRL'23, `RAD` 2026):**
   - `PDM-Closed` mạnh ở đường thường (`92` trên `Val14`) nhưng tụt xuống `42` trên `interPlan-80` vì thiếu dự đoán tương tác đa tác nhân học từ dữ liệu. Hệ thuần luật tái hoạch định topo gần đây (`RAD`, arXiv:2603.28522) đạt điểm `interPlan` rất cao (`72`), nhưng hoàn toàn dựa vào hệ thống luật thiết kế tay thay vì khai thác prior lái xe học từ dữ liệu.
3. **Mô hình ngôn ngữ lớn (`LLMWaypoints GPT-3.5`, `HybridLLMPlanner Llama-7B` IROS'24):**
   - Đạt `53` trên `interPlan-80` nhưng cần mô hình **7 tỷ tham số** (~600× kích thước `Diffusion-Planner`), khó vận hành liên tục chi phí thấp ở 10 Hz.
4. **Mô hình khuếch tán có dẫn hướng / ràng buộc (`Diffusion-Planner + Guidance` ICLR'25, `SafeDiffuser` ICLR'25, `Diffusion-ES` CVPR'24, `G2SD`, `PC-Diffuser` 2026):**
   - **`Diffusion-Planner` (ICLR'25 Oral, ~11M tham số)** đạt `89.87` trên `Val14`, nhưng đọc trực tiếp mã nguồn (`guidance_wrapper.py`, `collision.py`) và kiểm chứng closed-loop trên `interPlan-80` lộ **4 lỗ hổng cấu trúc**:
     1. **Sụp lớp homotopy (mode collapse) trong trường score:** lấy $K=4$ mẫu độc lập (`Best-of-4`) chỉ cho độ phân tán ngang `0.12 m` (`24.29` điểm); tăng nhiễu đầu vào lên 2.5× ($\sigma = 0.5 \to 1.25$) chỉ nâng phân tán lên `0.29 m`, **tăng đúng `0.00` điểm** (`37.89` vs `37.91`) và **tăng gấp đôi va chạm (`4 → 8`)**.
     2. **Guidance tắt trong 90% đầu quá trình khử nhiễu (`t < 0.1`):** pha nhiễu cao–trung bình quyết định lớp topo hành vi đã qua, nên guidance muộn chỉ uốn cục bộ trong cùng một mode bế tắc.
     3. **Triệt tiêu gradient dọc (`* 0`) và thiếu ràng buộc biên đường (`DAC`):** dẫn hướng chính thức không biết phanh trước người đi bộ và đẩy xe lấn lề → tụt xuống **`16.02`** (49 va chạm, `DAC = 76.2%`).
     4. **Đánh giá va chạm trên 1 mẫu đơn lẻ:** bỏ qua độ bất định tương tác của xe lân cận dù decoder của `Diffusion-Planner` sinh đồng thời `(ego, neighbors)` theo batch.
   - **`SafeDiffuser` (ICLR'25)** và đối thủ gần nhất **`PC-Diffuser` (arXiv:2603.10330)** (áp dụng Capsule CBF path-consistent trong vòng lặp khử nhiễu của chính `Diffusion-Planner` đóng băng, có chứng minh định lý) đều lọc an toàn trên **một quỹ đạo đơn mode** → vẫn dễ kẹt cục bộ khi làn bị chắn kín đòi hỏi đổi lớp homotopy.
   - **`T-MPC` (de Groot et al., IEEE T-RO 2024)** liệt kê nhiều lớp homotopy quanh vật cản (Visibility-PRM + H-signature) rồi tối ưu **MPC song song** — mạnh về topo nhưng dựa trên bộ tối ưu MPC truyền thống thay vì prior tương tác đa tác nhân học từ dữ liệu.
   - **`Graph-Guided Safe Diffuser / G2SD`** dùng đồ thị chuyển trạng thái để tránh "manifold rupture" khi dẫn hướng diffusion, nhưng đòi hỏi **huấn luyện VQ-VAE** trên miền đồ chơi (Maze2D/locomotion), không phải plug-in training-free cho lái xe đóng vòng trên HD map.
   - **`Diffusion-ES` (CVPR'24)** tìm kiếm tiến hóa không gradient phụ thuộc mạnh vào quần thể khởi tạo: theo đánh giá lại của bên thứ ba trên `interPlan`, khởi tạo bằng diffusion thuần chỉ đạt ~`35.2` (chỉ lên ~`57` khi mượn quần thể khởi tạo từ `PDM`).

> **Câu hỏi nghiên cứu trung tâm:** *Khi đối mặt OOD trên một **frozen diffusion planner (~11M tham số)**, điều gì thực sự phá vỡ sụp mode — đa dạng ngẫu nhiên, cấu trúc topo homotopy, hay điều kiện hóa diffusion trên từng lớp homotopy — và làm sao tích hợp nó với lớp lọc an toàn để **vừa tăng mạnh OOD (`interPlan`) vừa giữ nguyên an toàn/chất lượng trên đường thường (`nuPlan`)** mà không cần huấn luyện lại?*

---

## 2. Đối Chiếu Công Trình Liên Quan & Tuyên Bố Đóng Góp Trung Thực

### 2.1. Tách bạch Công trình Đã Bình Duyệt vs Preprint Đương Thời

| Nhóm | Công trình (Venue) | Cơ chế chính | Training-Free? | Đổi lớp Homotopy? | Ghi chú quan trọng |
|---|---|---|---:|---:|---|
| **Đã bình duyệt** | **PDM-Closed** (CoRL'23) | Đề xuất tâm làn + IDM + chấm điểm | N/A (luật) | Hạn chế | Mạnh đường thường (`92`), yếu tương tác OOD (`42`) |
| **Đã bình duyệt** | **T-MPC** (IEEE T-RO'24) | Visibility-PRM + H-signature + MPC song song | N/A (MPC) | **Có** | Cảm hứng trực tiếp về tối ưu song song theo lớp homotopy; không dùng generative prior |
| **Đã bình duyệt** | **Diffusion-ES** (CVPR'24) | Tìm kiếm tiến hóa trên diffusion | Có | Phụ thuộc khởi tạo | Diffusion thuần ~`35.2`; mượn PDM init ~`57` (bên thứ 3 chạy lại) |
| **Đã bình duyệt** | **HybridLLMPlanner** (IROS'24) | Llama-7B chọn hành vi + planner | Không (LLM 7B) | Có | Đạt `53` trên `interPlan-80`, nặng gấp ~600× DP |
| **Đã bình duyệt** | **Diffusion-Planner** (ICLR'25 Oral) | DiT sinh đồng thời `(ego, neighbors)` | Backbone | **Không** (`16.02`) | Backbone đóng băng của ta (`24.71` uncond) |
| **Đã bình duyệt** | **SafeDiffuser** (ICLR'25) | CBF trong denoising (1 mode) | Có | **Không** | Chưa đánh giá `nuPlan`/`interPlan`, đơn mode |
| **Đã bình duyệt** | **SAH-Drive** (ICML'25) | Học mạng chuyển mạch lai PDM + neural | **Không** | Có (nhánh luật) | Đạt `64` trên `interPlan`, cần huấn luyện lại |
| **Đã bình duyệt** | **Flow Planner** (NeurIPS'25) | Flow Matching + trajectory tokens | **Không** | Một phần | Train mới; `35.4` trên `interplan10` (`61.8` trên 335 ca) |
| **Đã bình duyệt** | **AWM** (NeurIPS'26) | Adversarial World Model self-play | **Không** | Một phần | Fine-tune đối kháng; `45.9` trên `interPlan` |
| **Preprint đương thời** | **STR2-800M** (arXiv'24) | MoE Transformer 800M tham số | **Không** | Một phần | `45–46` trên `interPlan` dù lớn gấp ~70× DP |
| **Preprint đương thời** | **G2SD** (arXiv) | Đồ thị VQ-VAE cắt node không an toàn + diffusion | **Không** | **Có** | Cần train đồ thị latent; đánh trên Maze2D/locomotion |
| **Preprint đương thời** | **PC-Diffuser** (arXiv:2603.10330) | Path-consistent Capsule CBF trong denoising của DP đóng băng (có định lý) | Có | **Không** (đơn mode) | **Đối thủ gần nhất** về CBF trên DP đóng băng; khác ta ở việc thiếu mở khóa đa lớp homotopy |
| **Preprint đương thời** | **RAD / RAD-LAD** (arXiv:2603.28522) | Planner thuần luật nâng cấp + LLM tốc độ cao | N/A / LLM | **Có** | Đạt `72` trên `interPlan`, thuần luật / lai LLM |
| **Hướng đề xuất** | **`HCD v3` (`v3-principled`)** | **Homotopy-Guided Parallel Diffusion + Contingent Barrier Shield + Event-Triggered Gate** | **Có (1 pass $K=4$)** | **Có** | **`50.46` (`interPlan-80`) & `92.46` (`Val14-90`, 2/90 va chạm, hòa `DP`)** trên Dev; sẵn sàng chạy 9 cột Held-out Test |

### 2.2. Tuyên bố đóng góp trung thực (Calibrated Claims)

1. **Phát hiện thực chứng cốt lõi về nguyên nhân sụp mode OOD (Killer Ablation B1 — đóng góp vững nhất hiện có):**
   - **Đa dạng ngẫu nhiên hoàn toàn vô hiệu:** tăng nhiễu latent 2.5× (`dp_high_noise_cbf`) tăng đúng **`0.00` điểm** (`37.89` vs `37.91`) và **gấp đôi va chạm (`4 → 8`)**.
   - **Cấu trúc 4 hành lang là nguồn tăng chính:** đưa các nhánh phân tách theo hành lang vào tạo bước nhảy **`+9.2` đến `+12.5` điểm** (`37.91 → 47.06 / 48.21 / 50.46`), kéo `Diffusion-Planner` trên `v3-principled` từ `24.71 → 50.46` (**`+25.75 [+17.10, +34.50]`**, Unseen-64 `48.90`; mốc `v2.1 = 52.40` / `+27.68` / Unseen-64 `50.52` là bản ablation trước Gate, đã hỏng `Val14-90` xuống `81.85` với `11/90` va chạm nên không phải cấu hình nộp).
   - **Vai trò của diffusion conditioning vs tham chiếu hình học thô (tách bạch trung thực giữa 2 nhóm cảnh):**
     - Trên toàn bộ `interPlan-80`, `hcd_full` (`v3_clean = 50.46`) vượt `dp_corridor_direct_cbf` (`48.21`) ở mức **`+2.25 [-5.69, +10.11]`** (**không có ý nghĩa thống kê ở điểm tổng `N=80`**; ngay cả ở `v2.1 = 52.40`, chênh `+4.19 [-3.37, +12.35]` vẫn chưa đạt ý nghĩa thống kê), nhưng **`hcd_full` thắng có ý nghĩa thống kê ở `Comfort`** (`+17.5% [+6.2, +28.8]` ở `v3_clean`, `63.7%` vs `46.2%`; `+15.0%` ở `v2.1`, $p=0.0132$).
     - **Bóc tách trung thực khi chia đôi `InterPlan10`:** trên **50 ca long-tail tĩnh/vượt xe đỗ (`InterPlanLT`, đuôi `-s<k>`)**, `dp_corridor_direct_cbf` (`52.37`) thực tế đạt điểm tổng **cao hơn** `hcd_full` (`48.56` ở `v3_clean`, `48.73` ở `v2.3`, `51.96` ở `v2.1`; `-3.81 [-11.98, +4.82]`), nên lợi thế hiện tại của diffusion conditioning trên Dev nằm cụ thể ở `Comfort` (`+14.0% [+2.0, +26.0]` SIG trên `LT-50`) và **30 ca chuyển làn mật độ giao thông (`Traffic-30`)**, nơi `hcd_full` (`53.64`, `0` va chạm, `Comf=60.0%`) vượt `dp_corridor_direct_cbf` (`41.28`, `Comf=36.7%`, chênh `+12.36 [-1.35, +27.22]`).
     - Vì vậy, **bắt buộc phải đối đầu trực tiếp `hcd_full` vs `dp_corridor_direct_cbf` trên `Test14-hard` và `Test14-random` (`CLS-NR` & `CLS-R`)** để kiểm chứng lợi thế tương tác đa tác nhân của diffusion conditioning; nếu trên nuPlan nó không thắng rõ `dp_corridor_direct_cbf`, luận điểm về diffusion conditioning sẽ rất mỏng.
2. **Plug-in Single-Pass ($K=4$, 100% Training-Free) trên `Diffusion-Planner` đóng băng:**
   - Với mốc **`v3-principled` (`50.46` trên Dev `interPlan10-80`)**, vượt các phương pháp đã bình duyệt học từ dữ liệu trong bảng IROS'24/gần đây (`Urban Driver=4`, `GameFormer=11`, `DTPP=25`, `Diffusion-Planner=24.7`, `Flow Planner=35.4`, `AWM=45.9`), vượt `PDM-Closed (42)` là `+8.46` điểm, và tiệm cận `HybridLLMPlanner (Llama-7B = 53)` dù chỉ dùng mô hình 11M đóng băng.
3. **Ranh giới trung thực & giới hạn hiện tại:**
   - *Homotopy Guidance* và *Contingent Barrier Shield* **bổ trợ lẫn nhau** (không khẳng định "siêu cộng" vì 95% CI tương tác $2 \times 2$ chứa 0).
   - Khiên hiện tại giải QP exact-penalty mềm nên gọi trung thực là **Contingent Barrier-Regularized Shield** (không tuyên bố đảm bảo bất biến cứng CBF khi chưa chứng minh).
   - **Chi phí tính toán tự đo (trung thực):** trên CPU (tính cả simulator `nuPlan`), `HCD` tốn trung bình **`103.5 s/kịch bản`** so với `68.4 s/kịch bản` của `dp_uncond` (`+51%`); cần đo riêng độ trễ thuần planner (`ms/step`) trên GPU.
   - **Ngưỡng cổng giám sát tinh chỉnh trên Dev:** các ngưỡng cổng của `v3-principled` (`v0 < 0.6`, `b0_prog_4s < 4.0`, `|d|-r < 1.15`, `min(52, max(20, 5.5*v))`, và loại `GENERIC_OBJECT` khỏi `evt_structure`) là các heuristic được chọn khi kiểm tra trên tập Dev (`Val14-90`/`InterPlan10-80`).
   - **Hạn chế về mức độ tổng quát hiện tại:** các chỉnh sửa gần đây đều mới kiểm chứng trên **tập Dev (`InterPlan10-80` và `Val14-90`)** — tuyệt đối chưa được tuyên bố tổng quát cho đến khi đóng băng và chạy đúng 1 lần trên **Held-out Test 9 cột**.

---

## 3. Thiết Kế Phương Pháp 3 Trụ Cột: Cơ Sở Lý Thuyết & Công Thức

Toàn bộ phương pháp được tổ chức gọn thành **3 trụ cột** gắn 1-1 với từng giả thuyết kiểm bằng ablation:

```mermaid
flowchart LR
    S["Ngữ cảnh s_t<br/>(HD Map, Tác nhân,<br/>Lịch sử, Đèn giao thông)"] --> B1["Trụ cột 1: Sinh 4 Hành Lang Tham Chiếu<br/>(K=4 nhánh: Danh định / Nhường / Trái / Phải)"]
    B1 --> B2["Trụ cột 2: Batched Reference-Guided Diffusion<br/>(Encoder 1 lần + Decoder batch K=4)<br/>Dẫn hướng logSNR + Kiểm tra phía đi qua HCDP"]
    B2 --> B3["Trụ cột 3: Contingent Barrier Shield<br/>& Cổng Giám Sát Sự Kiện<br/>→ Xuất quỹ đạo an toàn τ*"]
```

### Trụ cột 1: Sinh 4 Hành Lang Có Cấu Trúc từ Đồ Thị Làn (Structured 4-Corridor Generator)
- **Cảm hứng lý thuyết:** lấy cảm hứng từ *Homotopy-Class Motion Planning* (Bhattacharya et al., AURO 2012; Rösmann et al. *TEB*, IROS 2017; de Groot et al. *T-MPC*, IEEE T-RO 2024), nơi vật cản chia không gian khả thi thành các phía đi qua khác nhau.
- **Cơ chế thực tế trong code:** Từ đồ thị làn bản đồ HD và vùng lái được $\mathcal{D}_{\text{drivable}}$, sinh tối đa $K = 4$ hành lang đại diện theo luật (chưa phải bộ liệt kê H-signature hay visibility-graph tổng quát):
  - $c_0$ (**Danh định**, $\lambda_0 = 0$): giữ nguyên prior không điều kiện của `Diffusion-Planner`.
  - $c_1$ (**Nhường / giảm tốc trong làn**): dừng hoặc giảm tốc mượt trước vật cản/nút giao.
  - $c_2, c_3$ (**Hành lang Trái / Phải**): lần theo làn kề cùng chiều từ lane graph nếu trống; khi không có làn kề cùng chiều (hoặc làn kề bị chắn), sinh hành lang né theo offset đặt sẵn nằm trong polygon $\mathcal{D}_{\text{drivable}}$.
  - *Ghi chú kỹ thuật quan trọng:* Phép chiếu Frenet trên polyline đường tâm bắt buộc **ngoại suy dọc không kẹp ở hai đầu mút** (nếu kẹp vào đỉnh cuối, các vật cản ở xa vượt quá độ dài polyline sẽ bị gán nhầm vào cuối làn hiện tại).

### Trụ cột 2: Batched Reference-Guided Diffusion & Kiểm Tra Phía Đi Qua (HCDP)
- **Cơ sở lý thuyết:** Phân rã thô-đến-mịn theo phổ nhiễu của mô hình khuếch tán (*DPS*, Chung et al. ICLR 2023; *Doob's h-Transform*), kết hợp khắc phục hiện tượng mô hình đóng băng bị kéo ngược vào vật cản ở pha $t \to 0$.
- **Dẫn hướng hậu nghiệm giải tích theo $\sqrt{\sigma_t}$ ($t \ge t_{\text{off}}$):** chạy Encoder đúng 1 lần, giải mã song song batch $K=4$ trong 1 pass DPM-Solver++; giữ nguyên nhánh 0 ($\lambda_0 = 0$) và giữ nguyên toàn bộ kênh dự đoán xe lân cận $\hat{\mathbf{Y}}_{\text{nbr}}^{(k)}$ để duy trì tương tác có điều kiện:
  $$\tilde{\mathbf{x}}_0^{(k)} = \hat{\mathbf{x}}_0^{(k)} + \frac{\lambda_k \sqrt{\sigma_t}}{1 + \lambda_k \sqrt{\sigma_t}}\,\left(\mathbf{x}_{\text{ref}}^{(k)} - \hat{\mathbf{x}}_0^{(k)}\right), \qquad \lambda_0 = 0$$
- **Kiểm tra nhất quán phía đi qua (HCDP tại $t < t_{\text{off}}$):** kiểm tra dấu khoảng cách ngang có dấu $d_{\perp}$ tới từng vật cản tĩnh $\mathbf{o}_m$ của dự đoán chưa dẫn hướng $\hat{\mathbf{x}}_0^{(k)}$ so với hành lang tham chiếu $\mathbf{x}_{\text{ref}}^{(k)}$ (bất biến phía đi qua cục bộ, không phải bất biến homotopy đầy đủ khi không có vật cản):
  $$\operatorname{sign}\!\left(d_{\perp}\!\left(\hat{\mathbf{x}}_0^{(k)}, \mathbf{o}_m\right)\right) = \operatorname{sign}\!\left(d_{\perp}\!\left(\mathbf{x}_{\text{ref}}^{(k)}, \mathbf{o}_m\right)\right), \qquad \forall\, \mathbf{o}_m \in \mathcal{O}_{\text{static}}$$
  Nếu cùng phía đi qua với vật cản tĩnh, giữ nguyên đầu ra thuần trên manifold của DiT (nguồn gốc độ mượt `Comfort +17.5%` trên `v3_clean`); chỉ neo lại khi dự đoán đi cắt ngang hoặc vi phạm ngưỡng khoảng trống quanh vật cản (`orad + 0.75`).

### Trụ cột 3: Contingent Barrier-Regularized Shield & Chọn Nhánh Mặc Định Danh Định
- **Cơ sở lý thuyết:** *Minimally Invasive Safety Filters* (Ames et al., IEEE TAC 2017; Alshiekh et al., AAAI 2018) kết hợp *Contingent Multi-Agent Planning* và chấm điểm đa tiêu chuẩn kiểu *PDM* (Dauner et al., CoRL 2023).
- **Khiên rào chắn đa phương án (áp dụng ĐỒNG ĐỀU trên cả $K$ nhánh để so sánh công bằng):**
  - Rào chắn tĩnh 3-đĩa (xe đỗ, cọc, rào chắn) + rào chắn động kết hợp hai phương án (CV + dự đoán hàng xóm ghép cặp $\hat{\mathbf{p}}_j^{(k)}(t)$ kèm ống bất định đa nhánh $\sigma_{\text{ens}, j}(t)$):
    $$h_{j,\text{dyn}}^{(k)}(\mathbf{x}_t) = \|\mathbf{p}_{\text{ego}}(t) - \hat{\mathbf{p}}_j^{(k)}(t)\|_2 - \left(R_{\text{ego}} + R_j + m_{\text{dyn}} + \min(\bar{\sigma},\, \beta\,\sigma_{\text{ens}, j}(t))\right) \ge 0$$
  - Rào chắn biên vùng lái được 4 góc thân xe ($h_{\text{road}}$):
    $$h_{\text{road}}(\mathbf{x}_t) = \min_{c \in \{1..4\}} d_{\text{signed}}\!\left(\mathbf{p}_{\text{ego}, c}(t),\, \partial \mathcal{D}_{\text{drivable}}\right) - m_{\text{road}} \ge 0$$
  - Tối ưu 2 giai đoạn (ngang B-Spline exact-penalty QP + tìm hồ sơ phanh dọc tối thiểu xâm lấn); bỏ qua hoàn toàn khi mọi rào chắn đã dương.
- **Cổng Mặc Định Danh Định & Chọn Nhánh (Trạng thái hiện tại trên `v3-principled`):**
  - Nguyên lý: luôn thực thi nguyên bản **Nhánh 0 (`dp_uncond`)** khi Nhánh 0 an toàn, còn kết nối route, không gặp vật cản đường bộ tĩnh (`TRAFFIC_CONE/BARRIER/CZONE_SIGN` trong tầm nhìn `min(52, max(20, 5.5v))` và `|d|-r < 1.15m`) hoặc bế tắc thực sự (`v < 0.6 m/s` VÀ chính dự đoán 4s của DP đi `< 4m`); chỉ mở bộ chọn đa nhánh khi phát sinh 1 trong 4 sự kiện.
  - **Giới hạn đã thực nghiệm rõ (không giấu nợ kỹ thuật):**
    - Đã thử rút gọn 11 trọng số selector về 4 trọng số (`v3_reviewed`) nhưng làm giảm hình phạt dịch ngang khiến 2 kịch bản `high_traffic` (`feb82815-dhgrom/dhgroc`) rơi từ `96.46 → 0.00 (DAC=0)`, nên nhánh `v3-principled` giữ nguyên 11 trọng số gốc đã kiểm chứng và bỏ luật ngoại lệ đèn đỏ ở `evt_structure`. Nghĩa là thành phần selector vẫn là heuristic đa tiêu chuẩn kiểu `PDM` nhạy trọng số nếu muốn thay đổi sau này.
    - Ngoài ra, cả 4 hành lang vẫn được sinh bằng luật đồ thị làn + offset cố định thay vì liệt kê H-signature / visibility-graph tổng quát thực thụ — đây là lỗ hổng câu chuyện lớn nhất nếu nhắm các hội nghị ML/Robotics top-tier (`NeurIPS / ICLR / CoRL`).

---

## 4. Tổng Hợp Kết Quả Thực Nghiệm Trên Tập Dev (Chỉ Ghi Số Liệu Đã Đo Thật)

> [!IMPORTANT]
> **Nguyên tắc tách bạch Dev / Held-out Test:**
> - **Tập Dev** (được phép phân tích lỗi và hoàn thiện thiết kế): `interPlan10` (80 kịch bản) và `Val14-90` (90 kịch bản).
> - **Tập Held-out Test** (KHÓA — chỉ chạy **đúng 1 lần** sau khi đóng băng method gọn sạch trên Dev): `InterPlan-Full` (335 kịch bản), `Test14-hard` (272 kịch bản, `CLS-NR` & `CLS-R`), `Test14-random` (`CLS-NR` & `CLS-R`), và phần còn lại của `Val14` (`1,118` kịch bản, `CLS-NR` & `CLS-R`).

### 4.1. So Sánh Với Các Phương Pháp Đã Công Bố Trên `interPlan10` (80 kịch bản OOD)

#### A. Các phương pháp đã qua bình duyệt (Peer-Reviewed Venues)

| Phương pháp | Venue | Loại | Training-Free? | `Val14` | **`interPlan-80`** | Ghi chú nguồn |
|---|---|---|---:|---:|---:|---|
| Urban Driver* | CoRL'21 | Imitation Learning | Không | 50 | 4 | Bảng chính thức IROS'24 |
| GC-PGP | **ITSC'23** | Goal-Cond. Graph | Không | 55 | 10 | Bảng chính thức IROS'24 |
| GameFormer | ICCV'23 | Game-Theoretic Transformer | Không | 75 | 11 | Bảng chính thức IROS'24 |
| Diffusion-Planner + Guidance† | ICLR'25 Oral | Guided Diffusion | Có | — | 16.02 | Tự đo cùng harness (`seed=42`) |
| LLMWaypoints (GPT-3.5) | IROS'24 | LLM Zero-Shot | Có (API) | — | 22 | Bảng chính thức IROS'24 |
| Diffusion-Planner (Uncond)† | ICLR'25 Oral | Diffusion (11M) | Backbone | 89.87 | 24.71 | **Backbone đóng băng của ta** |
| PDM-Open | CoRL'23 | Learned from PDM | Không | 54 | 25 | Bảng chính thức IROS'24 |
| DTPP | ICRA'24 | Tree Policy | Không | 73 | 25 | Bảng chính thức IROS'24 |
| IDM / IDM+MOBIL | — | Luật kinh điển | N/A | 77 / 75 | 31 (27.7†) | Bảng chính thức IROS'24 |
| Diffusion-ES (diffusion init)‡ | CVPR'24 | Evolutionary Diffusion | Có | 92.0 | ~35.2‡ | Đánh giá lại bên thứ 3 (diffusion init thuần) |
| Flow Planner‡ | **NeurIPS'25** | Flow Matching | Không | ~91 | 35.4‡ | Tập `interplan10` (335 ca: `61.82`) |
| PDM-Closed | CoRL'23 | Luật + Đề xuất | N/A | 92 | 42 | Bảng chính thức IROS'24 |
| AWM‡ | **NeurIPS'26** | Adversarial World Model | Không | — | 45.9‡ | Multi-agent self-play fine-tuning |
| **`HCD` (`v3-principled`, trên DP 11M)†** | **Ours** | **4-Corridor Diffusion + Shield** | **Có (1 pass $K=4$)** | **`92.46` (`Val14-90` Dev)** | **`50.46` (`v3_clean` Dev)** | **Hòa `DP` trên `Val14-90`; giữ trội rõ trên `interPlan-80`, chờ kiểm chứng 9 cột** |
| HybridLLMPlanner (Llama-7B) | IROS'24 | LLM 7B + Planner | Không (7B) | — | 53 | Bảng chính thức IROS'24 |
| Diffusion-ES (PDM init)‡ | CVPR'24 | Evolutionary + PDM init | Có | 92.0 | ~57‡ | Đánh giá lại bên thứ 3 (mượn quần thể PDM) |
| SAH-Drive | ICML'25 | Lai PDM + Neural (trained) | Không | ~92 | 64 | Cần huấn luyện bộ chuyển mạch lai |

#### B. Các preprint đương thời (Contemporary Preprints — bàn luận trong Related Work)
- **STR2-800M** (arXiv'24, MoE Transformer 800M tham số): `45–46` trên `interPlan`.
- **G2SD** (arXiv, Graph-Guided Safe Diffuser): cắt đồ thị latent VQ-VAE chống manifold rupture (Maze2D/locomotion, cần train).
- **PC-Diffuser** (arXiv:2603.10330, Path-Consistent Capsule CBF trên chính `Diffusion-Planner` đóng băng, có định lý bảo chứng): mạnh về an toàn đường thường, nhưng đơn mode.
- **RAD / RAD-LAD** (arXiv:2603.28522): planner thuần luật cải tiến (`72` trên `interPlan`) + nhánh LLM thời gian thực.

*\*Tái cài đặt open-loop. †Tự chạy cùng hệ thống (`seed=42`, đủ 7/7 log `interplan10.yaml`). ‡Số báo cáo từ bài gốc hoặc bên thứ 3.*

---

### 4.2. Nghiên Cứu Cắt Bỏ & Killer Ablation B1 (11 Planners = 880 Mô Phỏng, `interPlan-80`, `seed=42`)

| Planner | Full-80 | Unseen-64 | NC% (Va chạm) | DAC% | Comfort% | Spread (m) | Wall (s/ca) | $\Delta$ (`HCD v2.1` − Base) Full-80 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `dp_guided` (ICLR'25) | 16.02 | 15.99 | 39.4% (49) | 76.2% | 30.0% | — | 92.4 | `+36.38 [+28.30, +44.63]` (**SIG**, $p<10^{-4}$) |
| `dp_best_of_4` | 24.29 | 23.29 | 56.2% (35) | 87.5% | 51.2% | 0.12 | 90.7 | `+28.10 [+19.30, +37.08]` (**SIG**, $p<10^{-4}$) |
| `dp_uncond` (ICLR'25) | 24.71 | 24.62 | 52.5% (38) | 86.2% | 55.0% | — | 68.4 | `+27.68 [+19.08, +36.46]` (**SIG**, $p<10^{-4}$) |
| `idm` | 27.72 | 29.05 | 86.2% (11) | 100.0% | 88.8% | — | 11.5 | `+24.67 [+14.15, +35.12]` (**SIG**, $p<10^{-4}$) |
| `hcd_no_cbf` | 32.25 | 30.83 | 84.4% (13) | 87.5% | 56.2% | 1.69 | 102.6 | `+20.15 [+12.62, +28.28]` (**SIG**, $p<10^{-4}$) |
| `dp_single_cbf` | 36.27 | 35.37 | 93.8% (5) | 86.2% | 46.2% | 0.00 | 75.3 | `+16.13 [+9.33, +23.55]` (**SIG**, $p<10^{-4}$) |
| `hcd_no_homotopy` | 37.91 | 36.66 | 95.0% (4) | 87.5% | 46.2% | 0.12 | 104.2 | `+14.49 [+8.07, +21.60]` (**SIG**, $p<10^{-4}$) |
| `dp_high_noise_cbf` (B1-1) | 37.89 | 36.41 | 90.0% (8) | 87.5% | 52.5% | 0.29 | 125.9 | `+14.51 [+8.07, +21.52]` (**SIG**, $p<10^{-4}$) |
| `dp_pdm_offset_cbf` (B1-2) | 47.06 | 44.42 | 88.8% (9) | 91.2% | 50.0% | 4.78 | 99.5 | `+5.33 [-4.63, +15.46]` (NS, $p=0.29$) |
| `dp_corridor_direct_cbf` (B1-3) | 48.21 | 44.65 | 85.0% (12) | 85.0% | 46.2% | 5.03 | 98.0 | `InterPlanLT-50 = 52.37`; `Traffic-30 = 41.28` |
| `hcd_full` (`v2.1`) | **52.40** | **50.52** | 89.4% (9) | **91.2%** | 61.2% | 1.56 | 103.5 | `InterPlanLT-50 = 51.96`; nhưng hỏng `Val14` (`81.85`) |
| `hcd_full` (`v2.3`, `main`) | 50.64 | 49.12 | **90.0% (8)** | **91.2%** | 60.0% | 1.56 | ~103 | `Val14-90 = 87.88` (6 va chạm, thua DP `-4.66`) |
| **`hcd_full` (`v3_clean`, Dev chốt)** | **50.46** | **48.90** | 86.9% (11) | 90.0% | **63.7%** | — | ~160* | `InterPlanLT-50 = 48.56`; `Traffic-30 = 53.64`; **vượt `dp_uncond` `+25.75 [+17.10, +34.50]`, hòa DP trên `Val14-90` (`92.46`)** |

*\*Ghi chú về độ nhiễu ngẫu nhiên của chính `interPlan` (`N=80`): kiểm tra mã nguồn `interplan` (`idm_modified_agent_manager.py:155`) cho thấy simulator gọi `random.randint(0, 1)` không seed cố định cho tác nhân IDM, tạo mức nhiễu chạy-tới-chạy khoảng `±1.5–2.0` điểm trên 3–4 ca nhạy (ví dụ `feb82815-dhgrom`, `6dd20642-s1`, `2d62c313-s12`, `c710330e-s2`). Điều này chứng minh việc tiếp tục vi chỉnh tham số trên `InterPlan10-80` là vô nghĩa về khoa học; năng lực tổng quát phải đo trên `InterPlan-Full (335)`.*

#### Giải phẫu lỗi thực tế của 27/80 kịch bản điểm `0.0` trên `InterPlan10` (`v2.3`):
1. **Bế tắc hình học (không va chạm, `NC = 1.0`) — 12/27 ca:**
   - `avoid_crashed_cars` (`7/10` ca `0.0` với `NC=1, DAC=1`): 2 xe tai nạn chắn ngang rộng (`d ∈ [-5, +5]m`), đường mở rộng ở giao lộ tại `d = +6..+7m` vượt giới hạn offset cố định `4.4m`.
   - `overtake_parked_vehicle` (`5/10` ca `0.0` với `NC=1`): bộ đếm chờ `2.0s` kích muộn hoặc bị xe ngược chiều khóa khe.
2. **Lỗi biên đường thuần túy (`NC = 1.0`, `Comf = 1.0`, `prog = 0.86–1.00`, chỉ bị `DAC = 0.0`) — 6/27 ca:**
   - `high_traffic_density` (`3/10` ca) và `low_traffic_density` (`3/10` ca): xe hoàn thành chuyển làn không va chạm nhưng góc xe lấn ngoài polygon vài centimet do `dac_corner_margin_m = 0.02 m` nhỏ hơn sai số bám LQR.
3. **Va chạm thực sự (`NC < 1.0`) — 8/80 ca** (`2` construction, `1` crashed, `2` jaywalking, `1` nudge, `2` overtake).

---

### 4.3. Kiểm Chứng Trên Đường Thường Dev (`Val14-90`, `CLS-NR`, ghép cặp 1-1)

| Planner (`Val14-90` khớp 1-1 — tập Dev) | Điểm | Va chạm (`NC`) | DAC% | TTC% | Comfort% | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| `dp_uncond` (Backbone đóng băng) | **92.54** | **2 / 90** (`97.8%`) | 97.8% | **93.3%** | **97.8%** | Chuẩn tham chiếu không hồi quy |
| `HCD v2.1` (chưa Gate) | 81.85 | 11 / 90 (`87.8%`) | **98.9%** | 84.4% | 76.7% | Thua DP `-10.69` (va chạm gấp 5.5×) |
| `HCD v2.3` (`main`, có Gate) | 87.88 | 6 / 90 (`93.3%`) | **98.9%** | 88.9% | 86.7% | Thua DP `-4.66` |
| **`HCD v3_clean` (`v3-principled`, Dev chốt)** | **92.46** | **2 / 90** (`97.8%`) | **98.9%** | **93.3%** | **90.0%** | **Hòa DP về điểm (`-0.07 [-2.71, +2.88]`) & va chạm (`2` vs `2`); thắng `v2.3` `+4.59 [+1.11, +9.12]` SIG; Comf còn kém DP `-7.8% [-13.3, -3.3]`** |

*Nhật ký đầy đủ các giả thuyết ĐÃ BỊ BÁC trên Dev (đều đã revert khỏi `v3-principled`):*
1. **Viết lại toàn phần `v3.0`** (bỏ hysteresis/hold + quy hoạch lưới Frenet): tụt `16/80 InterPlan10` xuống `15.47`.
2. **Nới `nominal_mode=1.8s` riêng cho Nhánh 0:** làm lệch thang điểm chọn nhánh, kéo `InterPlan10-80` từ `50.64 → 46.25` (95% CI `[-9.38, +0.04]`, `3` ca `DAC=0`).
3. **Tăng `dac_corner_margin_m = 0.10`:** sửa được 3 ca `high_traffic` (`DAC=0 → 96.5`), nhưng bóp nghẹt làn hẹp `948201ec` (`99.7 → 0.0`) & `6dd20642` (`66.4 → 28.5`), chỉ đạt `51.53`.
4. **Hàm bao động học `kin_env` trong Stage 1 B-Spline CBF:** làm yếu lực đánh lái sớm sửa `DAC` (không sửa được `feb82815-dhgrom/dhgroc`, chỉ đạt `MEAN_9 = 12.68`).
5. **Ngoại suy `_route_progress_score`:** cộng sai lợi thế tiến độ trên các hành lang chuyển làn ngắn, phá 5/9 ca bisect (`MEAN_9` tụt từ `31.97 → 12.68`).
6. **Rút gọn thô 11→4 trọng số selector:** làm gãy `feb82815-dhgrom/dhgroc` về `0.00 (DAC=0)` (`MEAN_9` tụt `53.40 → 32.55`).
7. **Thử nghiệm Path A (3 sửa đổi hình học/vật lý trên nhánh `v4-homotopy-upgrade`: `clear_thresh = orad + 1.15`, `ped_xy_ego` yield check, `_extend_polyline(80m)`):** Đánh giá đầy đủ trên Dev cho `InterPlan10-80 = 51.98` (`+1.52`, CI95 `[-2.28, +5.91]`, `W/T/L = 11/60/9` so với `v3-principled` `50.46`; `LT-50 = 50.77` vs `48.56`, `Traffic-30 = 53.98` vs `53.64`, `approaching_construction_zone +8.99` nhưng `avoid_crashed_cars::6dd2064204c654b7-s1` rơi `66.53 → 0.00` và nhóm `feb82815-dhglo*` tụt `-25..-30`) và `Val14-90 = 91.75` (`3/90` va chạm, thêm va chạm mới `691bc6f41d6456ea` `68.13 → 0.00`, `DAC = 97.8%`) so với `v3-principled` `92.46` (`2/90` va chạm, `DAC = 98.9%`, chênh `-0.72`, CI95 `[-2.33, +0.18]`). Không đạt tiêu chí thắng rõ ràng (`InterPlan10-80 >= 53.0` và không tụt Val14) → **loại bỏ (discard) và giữ nguyên `v3-principled` (`b2475cd`)** để chạy Held-out Test 9 cột.

---

## 5. Hạ Tầng Bảng 9 Cột Chuẩn Paper & Điều Kiện Go/No-Go Cho Held-out Test

Đã hoàn thiện toàn bộ công cụ và notebook cho **bảng 9 cột đầy đủ** trên nhánh `v3-principled`:
- `scripts/run_nuplan_official_split.py`: hỗ trợ đầy đủ `--split val14 | test14_hard | test14_random` cho cả `CLS-NR` & `CLS-R` (`test14_random` khớp `filter_num_scenarios_per_type(..., randomize=False)` qua unit test).
- `scripts/summarize_paper_table.py`: xuất trực tiếp bảng 9 cột (`Val14 NR/R`, `Test14-hard NR/R`, `Test14-random NR/R`, `InterPlan Full 335`, `InterPlan10 80`, `InterPlanLT 50 -s<k>`).
- `notebooks/hcd_paper_benchmark_colab.ipynb`: sẵn sàng chạy 1 lần toàn bộ 9 cột trên Colab Pro L4 vào thư mục `*_v3` tách biệt.

**Tiêu chí đánh giá sống còn ở lần chạy Held-out Test (không tự lừa dối kết quả):**
1. **`Val14` (1,118 NR/R) & `Test14-random` (NR/R):** `HCD v3` bắt buộc giữ hòa hoặc sát `dp_uncond` (chênh trong vòng `±1.0` điểm và **không tăng va chạm**).
2. **`Test14-hard` (272 NR/R):** `HCD v3` phải vượt rõ `dp_uncond` và **chứng minh được ưu thế trước `dp_corridor_direct_cbf`** (cần kiểm chứng cả score lẫn `Comf%`/`NC%`).
3. **`InterPlan-Full (335)` & `InterPlanLT (50)`:** `HCD v3` phải giữ được cách biệt lớn trước `dp_uncond` (`>= +20` điểm trên Full-335) và không bị tụt mạnh do overfitting vào `InterPlan10-80`.
4. **Hạng mục bổ sung bắt buộc cho bản nộp:** đo độ trễ suy luận thuần GPU (`ms/step`), chạy 3 seeds trên `InterPlan10`, và làm rõ ranh giới đóng góp trung thực giữa *Homotopy Enumeration* (hiện mới là 4 hành lang cố định) vs nâng cấp lên *Visibility/H-signature graph* nếu nhắm top-tier (`CoRL / ICLR / NeurIPS`).
