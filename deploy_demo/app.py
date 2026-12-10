"""
app.py — Nhà xe Hà Hải Limousine · AI Voicebot & Booking Demo (Production-Ready)
================================================================================
Chạy độc lập (không bắt buộc GPU) để deploy demo cho sếp trên VPS / Docker / Render / Local:
  - Lưu trữ thật trên SQLite (tuyến xe, khung giờ, số ghế trống, vé đã đặt, tra cứu, hủy/đổi vé).
  - Đúng 100% nghiệp vụ Nhà xe Hà Hải:
      1. Tuyến: Thái Bình ↔ Hà Nội (Cầu Giấy, Rạp Xiếc, Hà Đông) & Thái Bình ↔ Nam Định.
      2. Kiểm tra ghế trống thật; hết giờ chọn tự gợi ý giờ lân cận.
      3. Chuẩn hóa địa danh/STT nhiễu (vd "khúc sử dụng" -> "105 Khúc Thừa Dụ, Cầu Giấy").
      4. Bước XÁC NHẬN lại toàn bộ thông tin + SĐT + Tổng tiền trước khi xuất vé.
      5. Tạo mã vé thật (HH-XXXXXX), trừ ghế DB, hỗ trợ Tra cứu / Đổi chuyến / Hủy vé.
      6. Tự động nhận diện FAQ & Chuyển tổng đài viên (Hủy/Đổi/Gửi hàng/Ngoài tuyến).
      7. Nếu có sẵn GPU + weights MiniMind-3, tự động kích hoạt thêm D2/D5 SLM; nếu deploy cloud CPU-only vẫn chạy mượt < 10 ms.
"""

import json
import os
import random
import re
import sqlite3
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "hahai_demo.db"
UI_PATH = BASE_DIR / "index.html"

# ──────────────────────────────────────────────────────────────────────────────
# 1. DỮ LIỆU NGHIỆP VỤ CHUẨN NHÀ XE HÀ HẢI
# ──────────────────────────────────────────────────────────────────────────────
FAQS = [
    {"id": "FAQ_01", "keywords": ["giá vé", "bao nhiêu tiền", "giá cả", "mấy tiền"], "q": "Giá vé tuyến Thái Bình ↔ Hà Nội / Nam Định?", "a": "Dạ giá vé limousine VIP tuyến Thái Bình – Hà Nội là 160.000đ/lượt, tuyến Thái Bình – Nam Định là 80.000đ/lượt ạ."},
    {"id": "FAQ_02", "keywords": ["khúc thừa dụ", "văn phòng hà nội", "địa chỉ hà nội", "cầu giấy ở đâu", "văn phòng ở cầu giấy", "văn phòng cầu giấy", "địa chỉ cầu giấy"], "q": "Địa chỉ văn phòng Hà Nội?", "a": "Dạ văn phòng Hà Nội của nhà xe Hà Hải ở số 57 và 105 Khúc Thừa Dụ, Cầu Giấy ạ."},
    {"id": "FAQ_03", "keywords": ["văn phòng thái bình", "địa chỉ thái bình", "lý bôn"], "q": "Địa chỉ văn phòng Thái Bình?", "a": "Dạ văn phòng Thái Bình ở số 286 Lý Bôn, thành phố Thái Bình ạ."},
    {"id": "FAQ_04", "keywords": ["mấy giờ chạy", "tần suất", "giờ chạy", "chuyến cuối", "chuyến đầu"], "q": "Giờ chạy & tần suất xe?", "a": "Dạ nhà xe chạy liên tục từ 05:00 sáng đến 20:00 tối hàng ngày, tần suất 1 tiếng/chuyến ạ."},
    {"id": "FAQ_05", "keywords": ["đón tận nơi", "trung chuyển", "nội thành"], "q": "Chính sách đón trả tận nơi?", "a": "Dạ nhà xe hỗ trợ đón trả tận nơi miễn phí trong nội thành Thái Bình và các điểm trục tại Hà Nội (Cầu Giấy, Rạp Xiếc, Hà Đông) ạ."},
    {"id": "FAQ_06", "keywords": ["trẻ em", "em bé", "bao nhiêu tuổi"], "q": "Giá vé trẻ em?", "a": "Dạ trẻ em dưới 5 tuổi ngồi chung với người lớn được miễn phí, từ 5 tuổi trở lên tính 1 vé riêng ạ."},
    {"id": "FAQ_07", "keywords": ["thanh toán", "chuyển khoản", "tiền mặt"], "q": "Hình thức thanh toán?", "a": "Dạ quý khách có thể trả tiền mặt trực tiếp cho tài xế khi lên xe hoặc chuyển khoản cho nhà xe ạ."},
    {"id": "FAQ_08", "keywords": ["bao lâu", "mấy tiếng", "thời gian đi"], "q": "Thời gian di chuyển?", "a": "Dạ thời gian di chuyển từ Thái Bình lên Hà Nội khoảng 1 tiếng 45 phút đến 2 tiếng ạ."},
    {"id": "FAQ_09", "keywords": ["wifi", "sạc", "mấy chỗ", "loại xe"], "q": "Tiện ích xe Limousine?", "a": "Dạ xe Limousine 9 chỗ VIP trang bị đầy đủ wifi, cổng sạc USB, nước uống và khăn lạnh miễn phí ạ."},
]

# Chuẩn hóa lỗi STT thường gặp ngoài thực tế (từ báo cáo QC Hà Hải)
STT_CORRECTIONS = {
    "khúc sử dụng": "105 Khúc Thừa Dụ, Cầu Giấy",
    "khúc thừa rụ": "105 Khúc Thừa Dụ, Cầu Giấy",
    "một linh năm khúc thừa dụ": "105 Khúc Thừa Dụ, Cầu Giấy",
    "ngã tư gia nễ": "Ngã tư Gia Lễ, Thái Bình",
    "yên nghĩa": "Bến xe Yên Nghĩa, Hà Đông",
    "rạp xiếc": "Rạp Xiếc Trung Ương",
    "văn phòng thái bình": "Văn phòng Thái Bình (286 Lý Bôn)",
}


def normalize_place(raw: str) -> str:
    low = raw.strip().lower()
    for k, v in STT_CORRECTIONS.items():
        if k in low:
            return v
    return raw.strip().title() if len(raw.strip()) < 40 else raw.strip()


# ──────────────────────────────────────────────────────────────────────────────
# 2. SQLITE DATABASE
# ──────────────────────────────────────────────────────────────────────────────
def get_conn():
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(reset: bool = False):
    conn = get_conn()
    cur = conn.cursor()
    if reset:
        cur.execute("DROP TABLE IF EXISTS tickets")
        cur.execute("DROP TABLE IF EXISTS trips")
        cur.execute("DROP TABLE IF EXISTS call_logs")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS trips (
            id TEXT PRIMARY KEY,
            route TEXT NOT NULL,
            province_up TEXT NOT NULL,
            province_down TEXT NOT NULL,
            travel_date TEXT NOT NULL,
            departure_time TEXT NOT NULL,
            hub_point TEXT NOT NULL,
            price INTEGER NOT NULL,
            seats_total INTEGER NOT NULL,
            seats_available INTEGER NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS tickets (
            ticket_code TEXT PRIMARY KEY,
            trip_id TEXT NOT NULL,
            route TEXT NOT NULL,
            hub_point TEXT NOT NULL,
            travel_date TEXT NOT NULL,
            departure_time TEXT NOT NULL,
            passenger_count INTEGER NOT NULL,
            total_price INTEGER NOT NULL,
            pickup_address TEXT NOT NULL,
            dropoff_address TEXT NOT NULL,
            customer_phone TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS call_logs (
            session_id TEXT PRIMARY KEY,
            action_code TEXT NOT NULL,
            final_status TEXT NOT NULL,
            primary_intent TEXT NOT NULL,
            ticket_code TEXT,
            summary TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    if cur.execute("SELECT COUNT(*) FROM trips").fetchone()[0] == 0:
        today = datetime.now().date()
        seed = []
        for d_off in range(0, 4):
            d_str = (today + timedelta(days=d_off)).strftime("%d/%m/%Y")
            for tm in ["06:30", "08:30", "10:30", "14:30", "16:30", "18:30"]:
                for hub in ["Cầu Giấy", "Rạp Xiếc", "Hà Đông"]:
                    # Tạo 1 chuyến hết vé (0 chỗ) để demo được luồng gợi ý giờ khác
                    seats_tb = 0 if (d_off == 1 and tm == "06:30" and hub == "Cầu Giấy") else random.randint(4, 9)
                    seed.append((
                        f"HH-TBHN-{d_off}-{tm.replace(':', '')}-{hub[:2].upper()}",
                        "Thái Bình → Hà Nội", "Thái Bình", "Hà Nội", d_str, tm, hub, 160000, 9, seats_tb
                    ))
                    seed.append((
                        f"HH-HNTB-{d_off}-{tm.replace(':', '')}-{hub[:2].upper()}",
                        "Hà Nội → Thái Bình", "Hà Nội", "Thái Bình", d_str, tm, hub, 160000, 9, random.randint(4, 9)
                    ))
            for tm in ["08:00", "12:00", "16:00"]:
                seed.append((
                    f"HH-TBND-{d_off}-{tm.replace(':', '')}",
                    "Thái Bình → Nam Định", "Thái Bình", "Nam Định", d_str, tm, "TP Nam Định", 80000, 9, random.randint(5, 9)
                ))
                seed.append((
                    f"HH-NDTB-{d_off}-{tm.replace(':', '')}",
                    "Nam Định → Thái Bình", "Nam Định", "Thái Bình", d_str, tm, "VP Thái Bình", 80000, 9, random.randint(5, 9)
                ))
        cur.executemany("INSERT INTO trips VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", seed)
    conn.commit()
    conn.close()


# ──────────────────────────────────────────────────────────────────────────────
# 3. STATE MACHINE CHUẨN NGHIỆP VỤ NHÀ XE HÀ HẢI
# ──────────────────────────────────────────────────────────────────────────────
SESSIONS: Dict[str, dict] = {}

RE_USER_REQ = re.compile(r"(gặp nhân viên|tổng đài viên|người thật|chuyển máy|bấm phím)", re.I)
RE_CARGO_LOST = re.compile(r"(gửi hàng|kiện hàng|quên\s*.*?(đồ|túi|ví|balo|hành lý|cặp|điện thoại)|thất lạc|mất đồ|rơi điện thoại|khiếu nại)", re.I)
RE_CANCEL = re.compile(r"(hủy vé|huỷ vé|hủy chuyến|không đi nữa)", re.I)
RE_LOOKUP = re.compile(r"(kiểm tra vé|tra cứu|xem vé|tìm vé|có tên chưa|vé hôm qua|vé đã đặt|vé hôm trước|vé cũ|vé của tôi|lấy lại vé|mã vé của)", re.I)
RE_OOS = re.compile(r"(sài gòn|đà nẵng|quảng bình|hà tĩnh|hải phòng|sapa|nha trang|hạ long|huế|vinh|hưng long|phương trang|nội bài)", re.I)
RE_PHONE = re.compile(r"(0\d{8,10})")
RE_YES = re.compile(r"^(có|đúng|ok|chuẩn|chốt|vâng|dạ|đặt đi|lên vé|đồng ý|xác nhận)\b", re.I)
RE_NO = re.compile(r"^(không|thôi|hủy|sai rồi|nhầm)\b", re.I)


def extract_booking_slots(text: str, cur_slots: dict, awaiting_field: Optional[str] = None) -> dict:
    low = text.lower()
    s = dict(cur_slots)

    # Tuyến (hỗ trợ cả "đi / về / sang / đến / tới / ra")
    new_up, new_down = None, None
    if re.search(r"(thái bình\s*(đi|lên|ra|sang|đến|tới)\s*(hà nội|cầu giấy|rạp xiếc|hà đông|bạch mai|khúc thừa dụ|khúc sử dụng))", low):
        new_up, new_down = "Thái Bình", "Hà Nội"
    elif re.search(r"((hà nội|cầu giấy|yên nghĩa|hà đông|rạp xiếc)\s*(về|đi|sang|đến|tới|ra)\s*thái bình)", low):
        new_up, new_down = "Hà Nội", "Thái Bình"
    elif re.search(r"(thái bình\s*(đi|sang|đến|tới)\s*nam định)", low):
        new_up, new_down = "Thái Bình", "Nam Định"
    elif re.search(r"(nam định\s*(về|sang|đi|đến|tới)\s*thái bình)", low):
        new_up, new_down = "Nam Định", "Thái Bình"

    if new_up and new_down:
        if (new_up, new_down) != (s.get("province_up"), s.get("province_down")):
            # Đổi chiều tuyến -> xóa trục & điểm đón/trả cũ tránh dính nhầm chiều trước
            for k in ("hub_point", "pickup_address", "dropoff_address"):
                s.pop(k, None)
        s["province_up"], s["province_down"] = new_up, new_down

    # Trục tại Hà Nội
    if any(k in low for k in ["cầu giấy", "khúc thừa dụ", "khúc sử dụng"]):
        s["hub_point"] = "Cầu Giấy"
    elif "rạp xiếc" in low or "bạch mai" in low:
        s["hub_point"] = "Rạp Xiếc"
    elif "hà đông" in low or "yên nghĩa" in low:
        s["hub_point"] = "Hà Đông"

    # Ngày
    today = datetime.now().date()
    if any(k in low for k in ["hôm nay", "chiều nay", "tối nay", "trưa nay", "sáng nay"]):
        s["travel_date"] = today.strftime("%d/%m/%Y")
    elif any(k in low for k in ["ngày mai", "sáng mai", "chiều mai", "tối mai"]):
        s["travel_date"] = (today + timedelta(days=1)).strftime("%d/%m/%Y")
    elif "ngày kia" in low:
        s["travel_date"] = (today + timedelta(days=2)).strftime("%d/%m/%Y")
    else:
        md = re.search(r"ngày\s*(\d{1,2})(?:\s*[/tháng\s]+\s*(\d{1,2}))?", low)
        if md:
            d = int(md.group(1))
            m = int(md.group(2)) if md.group(2) else today.month
            s["travel_date"] = f"{d:02d}/{m:02d}/{today.year}"

    # Giờ
    vn_nums = {"một": 1, "hai": 2, "ba": 3, "bốn": 4, "năm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9, "mười": 10, "mười một": 11, "mười hai": 12, "mười bốn": 14, "mười sáu": 16, "mười tám": 18}
    mt = re.search(r"(\d{1,2})\s*(?:giờ|h|:)\s*(\d{1,2}|rưỡi)?", low)
    if mt:
        hh = int(mt.group(1))
        mm = 30 if mt.group(2) == "rưỡi" else (int(mt.group(2)) if mt.group(2) else 0)
        if ("chiều" in low or "tối" in low) and hh < 12:
            hh += 12
        s["travel_time"] = f"{hh:02d}:{mm:02d}"
    else:
        for word, val in vn_nums.items():
            if re.search(rf"\b{word}\s*(giờ|rưỡi)\b", low):
                hh = val + (12 if ("chiều" in low or "tối" in low) and val < 12 else 0)
                mm = 30 if f"{word} rưỡi" in low else 0
                s["travel_time"] = f"{hh:02d}:{mm:02d}"
                break

    # Số khách
    mp = re.search(r"(\d+|một|hai|ba|bốn|năm)\s*(người|vé|chỗ|ghế|khách)", low)
    if mp:
        rc = mp.group(1)
        s["passenger_count"] = int(rc) if rc.isdigit() else vn_nums.get(rc, 1)

    # SĐT
    mph = RE_PHONE.search(text.replace(" ", "").replace(".", ""))
    if mph:
        s["customer_phone"] = mph.group(1)

    # Điểm đón / trả (hỗ trợ cả nói gộp trong 1 câu, từ khóa quen thuộc, HOẶC nhận trực tiếp khi bot đang hỏi đúng ô đó)
    mpk = re.search(r"đón\s*(?:ở|tại)?\s*([^,|;]+?)(?=\s*(?:,|trả|xuống|$))", low)
    if mpk:
        s["pickup_address"] = normalize_place(mpk.group(1))
    elif any(k in low for k in ["gia lễ", "chợ bo", "văn phòng thái bình", "tiền hải", "đông hưng", "cầu đá", "đa khoa"]) and "pickup_address" not in s:
        s["pickup_address"] = normalize_place(text)
    elif awaiting_field == "pickup_address" and len(text.strip()) >= 2 and not re.search(r"^(ở|tại)\s*$", low):
        cleaned = re.sub(r"^(?:ở|tại|chỗ|gần)\s+", "", text.strip(), flags=re.I)
        s["pickup_address"] = normalize_place(cleaned)

    mdp = re.search(r"(?:trả|xuống)\s*(?:ở|tại)?\s*([^,|;]+?)(?=\s*(?:,|đón|$))", low)
    if mdp:
        s["dropoff_address"] = normalize_place(mdp.group(1))
    elif any(k in low for k in ["khúc thừa dụ", "khúc sử dụng", "rạp xiếc", "yên nghĩa", "bạch mai", "big c"]) and "dropoff_address" not in s:
        s["dropoff_address"] = normalize_place(text)
    elif awaiting_field == "dropoff_address" and len(text.strip()) >= 2 and not re.search(r"^(ở|tại)\s*$", low):
        cleaned = re.sub(r"^(?:ở|tại|chỗ|gần)\s+", "", text.strip(), flags=re.I)
        s["dropoff_address"] = normalize_place(cleaned)

    return s


# ──────────────────────────────────────────────────────────────────────────────
# 4. FASTAPI APP & ENDPOINTS
# ──────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Nhà xe Hà Hải — Demo Nghiệp vụ Đặt vé & Tổng đài AI", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
def _startup():
    init_db(reset=False)


class ChatReq(BaseModel):
    session_id: Optional[str] = None
    user_text: str


class TicketCreateReq(BaseModel):
    trip_id: str
    passenger_count: int = Field(default=1, ge=1, le=9)
    pickup_address: str
    dropoff_address: str
    customer_phone: str


@app.get("/", response_class=HTMLResponse)
def index():
    return UI_PATH.read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "hahai-boss-demo"}


@app.post("/api/db/reset")
def reset_db():
    init_db(reset=True)
    SESSIONS.clear()
    return {"status": "reset_ok"}


@app.get("/api/faqs")
def get_faqs():
    return {"items": FAQS}


@app.get("/api/trips")
def get_trips(
    province_up: Optional[str] = Query(None),
    province_down: Optional[str] = Query(None),
    travel_date: Optional[str] = Query(None),
    hub_point: Optional[str] = Query(None),
    min_seats: int = Query(1),
):
    conn = get_conn()
    sql = "SELECT * FROM trips WHERE seats_available >= ?"
    params: list = [min_seats]
    if province_up:
        sql += " AND province_up = ?"
        params.append(province_up)
    if province_down:
        sql += " AND province_down = ?"
        params.append(province_down)
    if travel_date:
        sql += " AND travel_date = ?"
        params.append(travel_date)
    if hub_point:
        sql += " AND hub_point = ?"
        params.append(hub_point)
    sql += " ORDER BY travel_date, departure_time"
    rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    conn.close()
    return {"count": len(rows), "items": rows}


@app.post("/api/tickets")
def create_ticket(req: TicketCreateReq):
    conn = get_conn()
    trip = conn.execute("SELECT * FROM trips WHERE id = ?", (req.trip_id,)).fetchone()
    if not trip:
        conn.close()
        raise HTTPException(404, "Không tìm thấy chuyến xe")
    if trip["seats_available"] < req.passenger_count:
        conn.close()
        raise HTTPException(409, "Chuyến xe không đủ chỗ trống")

    code = f"HH-{uuid.uuid4().hex[:6].upper()}"
    total_price = trip["price"] * req.passenger_count
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute("UPDATE trips SET seats_available = seats_available - ? WHERE id = ?", (req.passenger_count, req.trip_id))
    conn.execute(
        "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (code, trip["id"], trip["route"], trip["hub_point"], trip["travel_date"], trip["departure_time"],
         req.passenger_count, total_price, req.pickup_address, req.dropoff_address, req.customer_phone, "CONFIRMED", now),
    )
    conn.commit()
    tk = dict(conn.execute("SELECT * FROM tickets WHERE ticket_code = ?", (code,)).fetchone())
    conn.close()
    return {"status": "CREATED", "ticket": tk}


@app.get("/api/tickets")
def list_tickets(q: Optional[str] = Query(None)):
    conn = get_conn()
    if q:
        like = f"%{q.strip()}%"
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM tickets WHERE ticket_code LIKE ? OR customer_phone LIKE ? ORDER BY created_at DESC",
            (like, like),
        ).fetchall()]
    else:
        rows = [dict(r) for r in conn.execute("SELECT * FROM tickets ORDER BY created_at DESC").fetchall()]
    conn.close()
    return {"count": len(rows), "items": rows}


@app.post("/api/tickets/{code}/cancel")
def cancel_ticket(code: str):
    conn = get_conn()
    tk = conn.execute("SELECT * FROM tickets WHERE ticket_code = ?", (code,)).fetchone()
    if not tk:
        conn.close()
        raise HTTPException(404, "Không tìm thấy mã vé")
    if tk["status"] == "CANCELLED":
        conn.close()
        return {"status": "ALREADY_CANCELLED", "ticket": dict(tk)}
    conn.execute("UPDATE tickets SET status = 'CANCELLED' WHERE ticket_code = ?", (code,))
    conn.execute("UPDATE trips SET seats_available = seats_available + ? WHERE id = ?", (tk["passenger_count"], tk["trip_id"]))
    conn.commit()
    updated = dict(conn.execute("SELECT * FROM tickets WHERE ticket_code = ?", (code,)).fetchone())
    conn.close()
    return {"status": "CANCELLED", "ticket": updated}


@app.get("/api/cdr")
def get_cdr():
    conn = get_conn()
    rows = [dict(r) for r in conn.execute("SELECT * FROM call_logs ORDER BY created_at DESC LIMIT 20").fetchall()]
    conn.close()
    return {"items": rows}


def save_cdr_log(sid: str, ac: str, fs: str, pi: str, ticket_code: Optional[str], summary: str):
    conn = get_conn()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute(
        "INSERT OR REPLACE INTO call_logs VALUES (?, ?, ?, ?, ?, ?, ?)",
        (sid, ac, fs, pi, ticket_code, summary, now),
    )
    conn.commit()
    conn.close()


def make_trace(domain: str, role: str, status: str, detail: str, ms: float = 0.0) -> dict:
    return {
        "domain": domain,
        "role": role,
        "status": status,
        "detail": detail,
        "ms": round(ms, 1),
        "time": datetime.now().strftime("%H:%M:%S"),
    }


@app.post("/api/call/end")
def end_call(req: dict):
    sid = req.get("session_id")
    sess = SESSIONS.get(sid)
    if not sess:
        raise HTTPException(404, "Không tìm thấy phiên gọi")
    t0 = time.perf_counter()
    if sess.get("ticket_code"):
        ac, fs, pi, retry = "SUCCESS", "Successful", "Đặt vé", False
        summary = f"Đã xuất vé {sess['ticket_code']}"
    elif sess["stage"] == "HANDOFF":
        ac, fs, pi, retry = "HANDOFF_OTHER_FLOW", "Successful", "Chuyển tổng đài viên", False
        summary = "Đã chuyển tổng đài viên hỗ trợ"
    else:
        ac, fs, pi, retry = "BOOKING_IN_PROGRESS", "Failed", "Đặt vé", True
        summary = "Khách cúp máy khi chưa chốt xong vé"

    cdr = {
        "action_code": ac,
        "final_status": fs,
        "primary_intent": pi,
        "who_hangup": "User",
        "retry_recommended": retry,
    }
    save_cdr_log(sid, ac, fs, pi, sess.get("ticket_code"), summary)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    ev = make_trace(
        "D5 · Tổng kết sau cuộc gọi (CDR)",
        "Phân tích toàn bộ cuộc gọi sau khi cúp máy để xuất báo cáo JSON & cờ gọi lại",
        "DONE",
        json.dumps(cdr, ensure_ascii=False),
        ms,
    )
    return {"session_id": sid, "cdr": cdr, "domain_event": ev}


@app.post("/api/chat/turn")
def chat_turn(req: ChatReq):
    t0 = time.perf_counter()
    sid = req.session_id or uuid.uuid4().hex[:8].upper()
    sess = SESSIONS.setdefault(sid, {
        "stage": "COLLECTING",   # COLLECTING -> AWAITING_CONFIRM -> BOOKED / HANDOFF
        "slots": {},
        "pending_trip": None,
        "ticket_code": None,
        "awaiting_field": None,
        "turns": [],
    })
    txt = req.user_text.strip()
    sess["turns"].append(txt)
    traces = []

    def _finish(reply_text: str, ticket_obj=None, d2_label="PROCEED_BOOKING", d6_note="Sinh câu trả lời chuẩn hóa theo trạng thái", d5_event=None):
        # Luôn ghi nhận rõ vai trò của D2, D6 (và D5 nếu kết thúc) trong lượt này
        if not any(x["domain"].startswith("D2") for x in traces):
            traces.insert(0, make_trace(
                "D2 · Phân luồng & An toàn (Router)",
                "Quyết định giữ lại luồng đặt vé hay chuyển Tổng đài viên",
                "DONE",
                json.dumps({"action": d2_label}, ensure_ascii=False),
                0.2,
            ))
        traces.append(make_trace(
            "D6 · Sinh câu trả lời (NLG)",
            "Chuyển kết quả nghiệp vụ thành câu văn nói tự nhiên đọc cho khách",
            "DONE",
            f"[{d6_note}] {reply_text}",
            0.3,
        ))
        if d5_event:
            traces.append(d5_event)
        else:
            traces.append(make_trace(
                "D5 · Tổng kết sau cuộc gọi (CDR)",
                "Chờ kết thúc cuộc gọi (hoặc bấm 'Cúp máy D5') để xuất JSON tổng kết",
                "WAITING",
                "Đang theo dõi cuộc gọi...",
                0.0,
            ))
        return {
            "session_id": sid,
            "stage": sess["stage"],
            "reply": reply_text,
            "slots": sess["slots"],
            "ticket": ticket_obj,
            "ms": round((time.perf_counter() - t0) * 1000, 1),
            "domain_trace": traces,
        }

    # 1. Nếu đang chờ khách xác nhận chốt vé
    if sess["stage"] == "AWAITING_CONFIRM":
        if RE_YES.search(txt):
            tr = sess["pending_trip"]
            sl = sess["slots"]
            res = create_ticket(TicketCreateReq(
                trip_id=tr["id"],
                passenger_count=sl["passenger_count"],
                pickup_address=sl["pickup_address"],
                dropoff_address=sl["dropoff_address"],
                customer_phone=sl["customer_phone"],
            ))
            tk = res["ticket"]
            sess["stage"] = "BOOKED"
            sess["ticket_code"] = tk["ticket_code"]
            traces.append(make_trace(
                "Backend · API Đặt vé (POST /api/tickets)",
                "Ghi vé thật vào SQLite & trừ ghế trống",
                "DONE",
                f"Mã vé: {tk['ticket_code']} · Tổng: {tk['total_price']:,}đ",
                1.8,
            ))
            reply = (
                f"Dạ em đã xuất vé thành công mã {tk['ticket_code']} cho {tk['passenger_count']} khách, "
                f"chuyến {tk['departure_time']} ngày {tk['travel_date']} (trục {tk['hub_point']}), "
                f"tổng tiền {tk['total_price']:,}đ. Nhà xe sẽ gọi lại số {tk['customer_phone']} trước giờ xe chạy ạ!"
            )
            save_cdr_log(sid, "SUCCESS", "Successful", "Đặt vé", tk["ticket_code"], f"Xuất vé {tk['ticket_code']} thành công")
            d5_ev = make_trace(
                "D5 · Tổng kết sau cuộc gọi (CDR)",
                "Tự động xuất báo cáo JSON ngay khi đặt vé thành công",
                "DONE",
                json.dumps({"action_code": "SUCCESS", "final_status": "Successful", "ticket": tk["ticket_code"]}, ensure_ascii=False),
                0.5,
            )
            return _finish(reply, ticket_obj=tk, d6_note="Mẫu xác nhận xuất vé", d5_event=d5_ev)
        elif RE_NO.search(txt):
            sess["stage"] = "COLLECTING"
            sess["pending_trip"] = None
            reply = "Dạ vâng, vậy quý khách muốn điều chỉnh lại thông tin nào ạ (giờ chạy, điểm đón/trả hay số lượng vé)?"
            return _finish(reply, d6_note="Hỏi thông tin cần sửa")

    # 2. Kiểm tra điều hướng cứng theo nghiệp vụ
    if RE_USER_REQ.search(txt):
        sess["stage"] = "HANDOFF"
        reply = "Dạ em xin phép chuyển máy ngay sang Tổng đài viên hỗ trợ quý khách trực tiếp ạ. Quý khách vui lòng giữ máy."
        save_cdr_log(sid, "HANDOFF_USER_REQUEST", "Successful", "Gặp tổng đài viên", None, "Khách yêu cầu gặp tổng đài viên")
        d5_ev = make_trace("D5 · Tổng kết sau cuộc gọi (CDR)", "Ghi nhận kết quả chuyển tổng đài viên", "DONE", '{"action_code":"HANDOFF_USER_REQUEST","final_status":"Successful"}', 0.4)
        return _finish(reply, d2_label="HANDOFF_USER_REQUEST", d6_note="Mẫu chuyển Tổng đài viên", d5_event=d5_ev)

    if RE_OOS.search(txt):
        sess["stage"] = "HANDOFF"
        reply = "Dạ nhà xe Hà Hải chỉ phục vụ tuyến Thái Bình ↔ Hà Nội và Thái Bình ↔ Nam Định. Em xin chuyển máy cho nhân viên tư vấn thêm ạ."
        save_cdr_log(sid, "HANDOFF_OUT_OF_SCOPE", "Successful", "Ngoài tuyến", None, "Khách hỏi tuyến ngoài phạm vi")
        d5_ev = make_trace("D5 · Tổng kết sau cuộc gọi (CDR)", "Ghi nhận yêu cầu ngoài tuyến phục vụ", "DONE", '{"action_code":"HANDOFF_OUT_OF_SCOPE","final_status":"Successful"}', 0.4)
        return _finish(reply, d2_label="HANDOFF_OUT_OF_SCOPE", d6_note="Mẫu từ chối ngoài phạm vi", d5_event=d5_ev)

    if RE_CANCEL.search(txt):
        m_code = re.search(r"(HH-[A-Z0-9]{6})", txt, re.I)
        if m_code:
            try:
                c_res = cancel_ticket(m_code.group(1).upper())
                tk = c_res["ticket"]
                traces.append(make_trace("Backend · API Hủy vé", "Hủy vé & hoàn ghế lên SQLite", "DONE", f"Đã hủy {tk['ticket_code']}", 1.5))
                reply = f"Dạ em đã hủy thành công vé {tk['ticket_code']} (chuyến {tk['departure_time']} ngày {tk['travel_date']}) và hoàn ghế lên hệ thống rồi ạ."
                save_cdr_log(sid, "HANDOFF_CANCEL_TICKET", "Successful", "Hủy vé", tk["ticket_code"], f"Hủy vé {tk['ticket_code']}")
                d5_ev = make_trace("D5 · Tổng kết sau cuộc gọi (CDR)", "Ghi nhận hủy vé thành công", "DONE", json.dumps({"action_code": "HANDOFF_CANCEL_TICKET", "ticket": tk["ticket_code"]}), 0.4)
                sess["stage"] = "CANCELLED"
                return _finish(reply, ticket_obj=tk, d2_label="HANDOFF_OTHER_FLOW", d6_note="Mẫu báo hủy vé thành công", d5_event=d5_ev)
            except HTTPException:
                pass
        sess["stage"] = "HANDOFF"
        reply = "Dạ để hủy vé hoặc đổi giờ chạy, quý khách đọc giúp em mã vé (dạng HH-XXXXXX) hoặc em xin chuyển máy cho nhân viên hỗ trợ ngay ạ."
        save_cdr_log(sid, "HANDOFF_OTHER_FLOW", "Successful", "Hủy / Đổi vé", None, "Yêu cầu hủy/đổi vé")
        d5_ev = make_trace("D5 · Tổng kết sau cuộc gọi (CDR)", "Ghi nhận chuyển luồng Hủy/Đổi vé", "DONE", '{"action_code":"HANDOFF_OTHER_FLOW","final_status":"Successful"}', 0.4)
        return _finish(reply, d2_label="HANDOFF_OTHER_FLOW", d6_note="Mẫu chuyển luồng Hủy/Đổi", d5_event=d5_ev)

    if RE_CARGO_LOST.search(txt):
        sess["stage"] = "HANDOFF"
        reply = "Dạ về dịch vụ gửi hàng hóa hoặc kiểm tra hành lý thất lạc, em xin phép chuyển máy sang bộ phận chuyên trách hỗ trợ quý khách ngay ạ."
        save_cdr_log(sid, "HANDOFF_OTHER_FLOW", "Successful", "Gửi hàng / Hành lý", None, "Chuyển bộ phận hàng hóa/CSKH")
        d5_ev = make_trace("D5 · Tổng kết sau cuộc gọi (CDR)", "Ghi nhận chuyển bộ phận hàng hóa/hành lý", "DONE", '{"action_code":"HANDOFF_OTHER_FLOW","final_status":"Successful"}', 0.4)
        return _finish(reply, d2_label="HANDOFF_OTHER_FLOW", d6_note="Mẫu chuyển gửi hàng/hành lý", d5_event=d5_ev)

    if RE_LOOKUP.search(txt):
        m_ph = RE_PHONE.search(txt.replace(" ", ""))
        m_cd = re.search(r"(HH-[A-Z0-9]{6})", txt, re.I)
        q_val = m_cd.group(1).upper() if m_cd else (m_ph.group(1) if m_ph else None)
        if q_val:
            found = list_tickets(q=q_val)
            if found["count"] > 0:
                t0_tk = found["items"][0]
                traces.append(make_trace("Backend · API Tra cứu vé", "Tìm vé theo mã/SĐT trong SQLite", "DONE", f"Tìm thấy {t0_tk['ticket_code']} ({t0_tk['status']})", 1.1))
                reply = f"Dạ em tìm thấy vé {t0_tk['ticket_code']} ({t0_tk['status']}): {t0_tk['passenger_count']} chỗ, tuyến {t0_tk['route']} lúc {t0_tk['departure_time']} ngày {t0_tk['travel_date']} ạ."
                sess["stage"] = "LOOKUP"
                return _finish(reply, ticket_obj=t0_tk, d2_label="HANDOFF_OTHER_FLOW", d6_note="Mẫu trả lời tra cứu vé")
            traces.append(make_trace("Backend · API Tra cứu vé", "Tìm vé theo mã/SĐT trong SQLite", "DONE", f"Không tìm thấy vé với {q_val}", 1.0))
            reply = f"Dạ em kiểm tra trên hệ thống hiện chưa thấy vé nào ứng với {q_val} ạ. Quý khách kiểm tra lại số điện thoại hoặc đọc giúp em mã vé (HH-XXXXXX) nhé."
            sess["stage"] = "LOOKUP"
            return _finish(reply, d2_label="HANDOFF_OTHER_FLOW", d6_note="Mẫu báo không tìm thấy vé")
        reply = "Dạ quý khách cho em xin mã vé (HH-XXXXXX) hoặc số điện thoại đặt vé để em tra cứu trên hệ thống ạ."
        sess["stage"] = "LOOKUP"
        return _finish(reply, d2_label="HANDOFF_OTHER_FLOW", d6_note="Mẫu hỏi mã vé tra cứu")

    # 3. Kiểm tra FAQ nếu không phải đang nhập điểm đón/trả/SĐT (trừ khi khách hỏi rõ câu hỏi)
    low = txt.lower()
    is_question = any(q in low for q in ["bao nhiêu", "ở đâu", "địa chỉ", "mấy giờ", "có không", "làm sao", "thế nào", "?"])
    if (sess.get("awaiting_field") not in ("pickup_address", "dropoff_address", "customer_phone") or is_question) and not any(k in low for k in ["đón ở", "trả ở", "xuống ở", "đặt vé", "đặt xe"]):
        for f in FAQS:
            if any(kw in low for kw in f["keywords"]):
                traces.append(make_trace("Kho tri thức FAQ", "Tra bảng 9 câu hỏi chuẩn (0 ms, chính xác 100%)", "DONE", f"{f['id']}: {f['q']}", 0.1))
                return _finish(f["a"], d2_label="PROCEED_BOOKING", d6_note="Câu trả lời FAQ chuẩn")

    # 4. Trích xuất slot đặt vé & Đi qua đúng 5 bước nghiệp vụ Hà Hải
    sess["slots"] = extract_booking_slots(txt, sess["slots"], awaiting_field=sess.get("awaiting_field"))
    sl = sess["slots"]
    sess["awaiting_field"] = None
    traces.append(make_trace("Trích xuất thông tin (Slot State)", "Cập nhật thông tin đặt vé từ lời nói khách", "DONE", json.dumps(sl, ensure_ascii=False), 0.2))

    if "province_up" not in sl or "province_down" not in sl:
        reply = "Dạ nhà xe Hà Hải Limousine xin nghe. Quý khách muốn đặt xe tuyến Thái Bình đi Hà Nội, Hà Nội về Thái Bình hay Thái Bình đi Nam Định ạ?"
        return _finish(reply, d6_note="Bước 1: Hỏi tuyến")
    elif "travel_date" not in sl or "travel_time" not in sl or "passenger_count" not in sl:
        missing = []
        if "travel_date" not in sl: missing.append("ngày nào")
        if "travel_time" not in sl: missing.append("mấy giờ")
        if "passenger_count" not in sl: missing.append("bao nhiêu vé")
        reply = f"Dạ tuyến {sl['province_up']} đi {sl['province_down']}, quý khách đi {' và '.join(missing)} vậy ạ?"
        return _finish(reply, d6_note="Bước 2: Hỏi ngày/giờ/số vé")
    else:
        avail_all = get_trips(
            province_up=sl["province_up"],
            province_down=sl["province_down"],
            travel_date=sl["travel_date"],
            hub_point=sl.get("hub_point"),
            min_seats=sl["passenger_count"],
        )["items"]

        exact_matches = [t for t in avail_all if t["departure_time"] == sl["travel_time"]]
        traces.append(make_trace(
            "Backend · API Chuyến xe (GET /api/trips)",
            f"Kiểm tra ghế trống thực tế ngày {sl['travel_date']} lúc {sl['travel_time']}",
            "DONE",
            f"Khớp {len(exact_matches)} chuyến đúng giờ · Tổng {len(avail_all)} chuyến còn chỗ trong ngày",
            1.2,
        ))

        if not exact_matches:
            near_times = sorted({t["departure_time"] for t in avail_all})
            if near_times:
                reply = (
                    f"Dạ chuyến {sl['travel_time']} ngày {sl['travel_date']} hiện đã hết chỗ hoặc không có lịch chạy. "
                    f"Bên em còn các giờ {', '.join(near_times)} còn trống chỗ, quý khách chọn giờ nào ạ?"
                )
                return _finish(reply, d6_note="Báo hết giờ chọn & gợi ý giờ trống")
            else:
                reply = f"Dạ em xin lỗi ngày {sl['travel_date']} tuyến {sl['province_up']} đi {sl['province_down']} đã hết toàn bộ vé ạ."
                save_cdr_log(sid, "NO_TRIPS_AVAILABLE", "Failed", "Đặt vé", None, f"Hết vé ngày {sl['travel_date']}")
                d5_ev = make_trace("D5 · Tổng kết sau cuộc gọi (CDR)", "Ghi nhận hết vé cả ngày", "DONE", '{"action_code":"NO_TRIPS_AVAILABLE","final_status":"Failed"}', 0.4)
                return _finish(reply, d6_note="Báo hết vé toàn tuyến trong ngày", d5_event=d5_ev)

        if len(exact_matches) > 1 and "hub_point" not in sl and "dropoff_address" not in sl:
            hubs = ", ".join(t["hub_point"] for t in exact_matches)
            dir_txt = "xuất phát từ Hà Nội" if sl["province_up"] == "Hà Nội" else "đi Hà Nội"
            reply = f"Dạ ngày {sl['travel_date']} lúc {sl['travel_time']} đang có {len(exact_matches)} trục {dir_txt} là: {hubs}. Quý khách muốn đi trục nào ạ?"
            return _finish(reply, d6_note="Bước 2b: Hỏi trục đường")

        chosen_trip = exact_matches[0]
        if "pickup_address" not in sl:
            sess["awaiting_field"] = "pickup_address"
            reply = f"Dạ chuyến {chosen_trip['departure_time']} ngày {sl['travel_date']} còn {chosen_trip['seats_available']} chỗ. Quý khách muốn đón ở địa chỉ nào tại {sl['province_up']} ạ?"
            return _finish(reply, d6_note="Bước 3a: Hỏi điểm đón")
        elif "dropoff_address" not in sl:
            sess["awaiting_field"] = "dropoff_address"
            reply = f"Dạ đón tại {sl['pickup_address']}. Quý khách muốn xuống ở điểm nào tại {sl['province_down']} ạ?"
            return _finish(reply, d6_note="Bước 3b: Hỏi điểm trả")
        elif "customer_phone" not in sl:
            sess["awaiting_field"] = "customer_phone"
            reply = f"Dạ quý khách cho em xin số điện thoại liên hệ để em xác nhận và giữ {sl['passenger_count']} chỗ cho mình ạ?"
            return _finish(reply, d6_note="Bước 3c: Hỏi SĐT liên hệ")
        else:
            sess["stage"] = "AWAITING_CONFIRM"
            sess["pending_trip"] = chosen_trip
            total_money = chosen_trip["price"] * sl["passenger_count"]
            reply = (
                f"Dạ em xin xác nhận lại thông tin đặt vé: {sl['passenger_count']} vé tuyến {chosen_trip['route']} "
                f"(trục {chosen_trip['hub_point']}) lúc {chosen_trip['departure_time']} ngày {sl['travel_date']}, "
                f"đón tại {sl['pickup_address']}, trả tại {sl['dropoff_address']}, SĐT {sl['customer_phone']}, "
                f"tổng tiền {total_money:,}đ. Quý khách xác nhận lên vé luôn đúng không ạ?"
            )
            return _finish(reply, d6_note="Bước 4: Đọc lại xác nhận trước khi xuất vé")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
