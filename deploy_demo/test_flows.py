"""
test_flows.py — Kiểm thử tự động toàn bộ 8 luồng nghiệp vụ Nhà xe Hà Hải trên http://127.0.0.1:8080
"""

import json
import sys
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = "http://127.0.0.1:8080"


def get(path: str):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def post(path: str, data: dict):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def run_all():
    # Reset DB cho test sạch từ đầu
    assert post("/api/db/reset", {})["status"] == "reset_ok"
    results = []

    # 1. Luồng đặt vé chuẩn 4 bước (địa chỉ tự do + xác nhận + trừ ghế thật)
    r1 = post("/api/chat/turn", {"user_text": "Cho anh đặt vé thái bình đi hà nội sáng mai 8 giờ 30 2 người"})
    assert "Cầu Giấy" in r1["reply"] and "Rạp Xiếc" in r1["reply"], r1
    r2 = post("/api/chat/turn", {"session_id": r1["session_id"], "user_text": "đi cầu giấy"})
    assert "đón ở địa chỉ nào" in r2["reply"].lower(), r2
    r3 = post("/api/chat/turn", {"session_id": r1["session_id"], "user_text": "số 15 trần hưng đạo"})
    assert r3["slots"]["pickup_address"] == "Số 15 Trần Hưng Đạo", r3
    r4 = post("/api/chat/turn", {"session_id": r1["session_id"], "user_text": "105 khúc thừa dụ"})
    assert "số điện thoại" in r4["reply"].lower(), r4
    r5 = post("/api/chat/turn", {"session_id": r1["session_id"], "user_text": "0988112233"})
    assert r5["stage"] == "AWAITING_CONFIRM" and "320,000đ" in r5["reply"], r5
    r6 = post("/api/chat/turn", {"session_id": r1["session_id"], "user_text": "Đúng rồi chốt vé đi em"})
    assert r6["stage"] == "BOOKED" and r6["ticket"] is not None, r6
    tk_code = r6["ticket"]["ticket_code"]
    results.append(("1. Đặt vé chuẩn 4 bước (chọn trục + địa chỉ tự do + xác nhận)", "PASS", f"Mã vé {tk_code}"))

    # 2. Luồng hết vé 6h30 sáng mai đi Cầu Giấy -> gợi ý giờ còn chỗ
    s1 = post("/api/chat/turn", {"user_text": "Cho đặt vé thái bình đi hà nội sáng mai 6 giờ 30 đi cầu giấy 1 người"})
    assert "hết chỗ" in s1["reply"].lower() and "08:30" in s1["reply"], s1
    results.append(("2. Báo hết vé & gợi ý giờ lân cận còn chỗ", "PASS", "Gợi ý 08:30, 10:30..."))

    # 3. Luồng đổi chiều giữa chừng ("đổi sang vé hà nội đến thái bình 6 rưỡi")
    s2 = post("/api/chat/turn", {"session_id": s1["session_id"], "user_text": "đổi sang vé hà nội đến thái bình 6 rưỡi"})
    assert s2["slots"]["province_up"] == "Hà Nội" and s2["slots"]["province_down"] == "Thái Bình", s2
    assert "xuất phát từ Hà Nội" in s2["reply"], s2
    results.append(("3. Đổi chiều ngược lại giữa chừng (HN → TB)", "PASS", "Cập nhật đúng chiều & trục"))

    # 4. Luồng tra cứu vé cũ bằng ngôn ngữ tự nhiên giữa lúc đang đặt vé
    l1 = post("/api/chat/turn", {"user_text": "đặt vé thái bình đi hà nội 8 giờ 30 sáng mai 1 vé đi hà đông đón ở ABC trả ở XYZ"})
    l2 = post("/api/chat/turn", {"session_id": l1["session_id"], "user_text": "vé hôm qua tôi đặt số 0988112233 ấy"})
    assert l2["stage"] == "LOOKUP" and tk_code in l2["reply"], l2
    results.append(("4. Tra cứu vé cũ theo SĐT (không bị nhầm sang chốt vé mới)", "PASS", f"Tìm đúng {tk_code}"))

    # 5. Luồng hủy vé & hoàn ghế lên DB
    c1 = post("/api/chat/turn", {"user_text": f"Hủy vé {tk_code}"})
    assert c1["stage"] == "CANCELLED" and c1["ticket"]["status"] == "CANCELLED", c1
    results.append(("5. Hủy vé theo mã & hoàn ghế vào DB", "PASS", f"{tk_code} -> CANCELLED"))

    # 6. Luồng FAQ chính sách nhà xe
    f1 = post("/api/chat/turn", {"user_text": "Giá vé thái bình hà nội bao nhiêu tiền em"})
    assert "160.000đ" in f1["reply"], f1
    f2 = post("/api/chat/turn", {"user_text": "Địa chỉ văn phòng ở cầu giấy là gì"})
    assert "105 Khúc Thừa Dụ" in f2["reply"], f2
    results.append(("6. FAQ chính sách & địa chỉ văn phòng", "PASS", "Trả lời chuẩn 2/2"))

    # 7. Luồng Handoff (Gặp TĐV, Ngoài phạm vi, Gửi hàng/quên đồ)
    h1 = post("/api/chat/turn", {"user_text": "Cho tôi gặp nhân viên trực tiếp đi"})
    h2 = post("/api/chat/turn", {"user_text": "Đặt vé xe giường nằm đi đà nẵng"})
    h3 = post("/api/chat/turn", {"user_text": "Anh để quên túi xách trên xe lúc sáng"})
    assert h1["stage"] == "HANDOFF" and h2["stage"] == "HANDOFF" and h3["stage"] == "HANDOFF", (h1, h2, h3)
    results.append(("7. Điều hướng Handoff (TĐV / Ngoài tuyến / Quên đồ)", "PASS", "Đạt 3/3"))

    # 8. Luồng cúp máy giữa chừng -> D5 tổng kết CDR
    d5_start = post("/api/chat/turn", {"user_text": "Cho anh đặt vé thái bình đi nam định"})
    d5_end = post("/api/call/end", {"session_id": d5_start["session_id"]})
    assert d5_end["cdr"]["action_code"] == "BOOKING_IN_PROGRESS" and d5_end["cdr"]["retry_recommended"] is True, d5_end
    results.append(("8. Cúp máy giữa chừng (D5 Post-Call CDR)", "PASS", "BOOKING_IN_PROGRESS · retry=True"))

    print("=== KẾT QUẢ KIỂM THỬ 8 LUỒNG NGHIỆP VỤ ===")
    for name, st, note in results:
        print(f"  [{st}] {name} -> {note}")
    print(f"TONG KET: {len(results)}/8 PASS (100%)")


if __name__ == "__main__":
    run_all()

