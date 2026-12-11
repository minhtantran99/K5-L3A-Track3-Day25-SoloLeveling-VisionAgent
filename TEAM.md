# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** SoloLeveling
- **Level/lớp:** K5-L3A
- **Link repo nhóm:** https://github.com/minhtantran99/K5-L3A-Track3-Day25-SoloLeveling-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Trần Minh Tân | 2A20260388 | Solo (Infra & Sweep, Data & Probe, Core Pipeline, Stress Test & QA) | Toàn bộ bài lab (nhóm 1 người): code `geometry.py`, `probe.py`, `pipeline.py`, `prompts.py`, `sweep.py`, `overlay.py`, `converter.py`; chuẩn bị dataset BYOD, host Colab T4, chạy pipeline và viết report |

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

## TranMinhTan-2A20260388

- Vai trò: Solo — đảm nhận toàn bộ 4 vai trò (Infra & Sweep, Data & Probe, Core Pipeline, Stress Test & QA)
- Phần đã làm (file / commit): `src/lab25/geometry.py`, `src/lab25/probe.py`, `src/lab25/pipeline.py`, `src/lab25/prompts.py`, `src/lab25/sweep.py`, `src/lab25/overlay.py`, `submission/converter.py`, `TEAM.md`, `submission/group_info.json` (và bổ sung phần dữ liệu BYOD + trace Colab T4 + `submission/report.md`)
- Điều đã hiểu được: Cách chuẩn hoá hệ toạ độ bounding box về `xyxy 0–1000` qua Convention Probe, đánh giá bằng IoU và Wilson 95% CI cho mẫu nhỏ, ép nhất quán đầu ra (`enforce_consistency`) kết hợp abstention khi thiếu/mờ/che khuất bằng chứng, và phòng thủ visual prompt injection 2 lớp (Zero-Trust system prompt + bộ dò injection riêng).
- Khó khăn và cách xử lý: Làm việc độc lập toàn bộ quy trình từ code đến hạ tầng Colab T4; xử lý bằng cách hoàn thiện và kiểm thử toàn bộ logic offline với `pytest tests/test_public.py` trước khi chạy trên endpoint Qwen3-VL-4B thật.
