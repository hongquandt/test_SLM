"""
app.py — Nhà xe Hà Hải Limousine · AI Voicebot Demo (Chạy MiniMind-3 AI THẬT)
=============================================================================
Chạy thật 3 mô hình MiniMind-3 15.78M của dự án (tự nhận CUDA trên local, CPU trên Railway):
  - D2 Custom Router : weights/lora_hahai_d2_custom_384.pth  (chạy thật mỗi lượt gọi)
  - D5 Custom CDR    : weights/lora_hahai_d5_custom_384.pth  (chạy thật khi chốt/kết thúc cuộc gọi)
  - D6 Voicebot NLG  : weights/hahai_d6_v5_final_384.pth     (chạy thật ở chế độ 'd6_slm')

Minh bạch 100% trong log theo dõi (KHÔNG dán nhãn giả):
  - Phần nào do MiniMind AI sinh ra ghi rõ [AI MiniMind THẬT] + thời gian suy luận (ms).
  - Phần nào do Rule/Template/SQLite xử lý ghi rõ [Rule / Template / SQLite].
"""

import json
import os
import random
import re
import sqlite3
import sys
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora, load_lora

DB_PATH = BASE_DIR / "hahai_demo.db"
UI_PATH = BASE_DIR / "index.html"
MODEL_DIR = BASE_DIR / "model"
WEIGHT_DIR = BASE_DIR / "weights"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ──────────────────────────────────────────────────────────────────────────────
# 1. SYSTEM PROMPTS (KHỚP 100% LÚC TRAIN MINIMIND)
# ──────────────────────────────────────────────────────────────────────────────
SYS_D2 = (
    "Bạn là bộ phân tích điều hướng cuộc gọi (Guardrail & Router) của tổng đài xe khách. "
    "Phân loại hành động tiếp theo thành JSON: PROCEED_BOOKING, HANDOFF_OTHER_FLOW, "
    "HANDOFF_USER_REQUEST, HANDOFF_FALLBACK, hoặc HANDOFF_OUT_OF_SCOPE."
)
SYS_D5 = (
    "Bạn là bộ phân tích sau cuộc gọi (Post-Call CDR) của EM&AI VA NextGen. "
    "Hãy tổng kết kết quả cuộc gọi đặt vé xe dưới dạng JSON."
)
SYS_D6 = (
    "Bạn là trợ lý ảo của nhà xe Hà Hải, hỗ trợ đặt vé xe limousine "
    "tuyến Thái Bình ↔ Hà Nội và Thái Bình ↔ Nam Định qua điện thoại. "
    "Trả lời ngắn gọn, lịch sự bằng tiếng Việt, xưng hô 'quý khách'."
)


class RealMiniMindEngine:
    def __init__(self):
        self.tok = None
        self.models: Dict[str, MiniMindForCausalLM] = {}
        self.loaded = False

    def load(self):
        if self.loaded:
            return
        t0 = time.perf_counter()
        print(f"[MiniMindEngine] Loading real weights on {DEVICE}...")
        self.tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))

        def _load_base(path: Path):
            cfg = MiniMindConfig(hidden_size=384, num_hidden_layers=6, vocab_size=12288)
            m = MiniMindForCausalLM(cfg).to(DEVICE).eval()
            m.load_state_dict(torch.load(str(path), map_location=DEVICE, weights_only=True), strict=False)
            return m

        # D2 Custom v2 Router
        m_d2 = _load_base(WEIGHT_DIR / "va_voice_aligned_384.pth")
        apply_lora(m_d2, rank=16, lora_alpha=32)
        load_lora(m_d2, str(WEIGHT_DIR / "lora_hahai_d2_custom_v2_384.pth"))
        self.models["d2"] = m_d2.eval()

        # D5 Custom v2 CDR
        m_d5 = _load_base(WEIGHT_DIR / "va_voice_aligned_384.pth")
        apply_lora(m_d5, rank=16, lora_alpha=32)
        load_lora(m_d5, str(WEIGHT_DIR / "lora_hahai_d5_custom_v2_384.pth"))
        self.models["d5"] = m_d5.eval()

        # D6 Voicebot Full SFT
        self.models["d6"] = _load_base(WEIGHT_DIR / "hahai_d6_v5_final_384.pth")

        self.loaded = True
        print(f"[MiniMindEngine] Loaded D2, D5, D6 on {DEVICE} in {time.perf_counter() - t0:.2f}s")

    def generate(self, key: str, messages: list, max_new_tokens: int = 120, rep_pen: float = 1.0):
        m = self.models[key]
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors="pt").input_ids.to(DEVICE)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = m.generate(
                ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=rep_pen,
                eos_token_id=self.tok.eos_token_id,
                pad_token_id=self.tok.pad_token_id,
            )
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        txt = self.tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
        return txt, ms


ai_engine = RealMiniMindEngine()

# ──────────────────────────────────────────────────────────────────────────────
# 2. DỮ LIỆU NGHIỆP VỤ CHUẨN NHÀ XE HÀ HẢI & SQLITE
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
# 3. HYBRID GUARDRAILS + SLOT EXTRACTOR
# ──────────────────────────────────────────────────────────────────────────────
SESSIONS: Dict[str, dict] = {}

RE_USER_REQ = re.compile(r"(gặp nhân viên|tổng đài viên|người thật|chuyển máy|bấm phím)", re.I)
RE_CARGO_LOST = re.compile(r"(gửi hàng|kiện hàng|quên\s*.*?(đồ|túi|ví|balo|hành lý|cặp|điện thoại)|thất lạc|mất đồ|rơi điện thoại|khiếu nại)", re.I)
RE_CANCEL = re.compile(r"(hủy\s*.*?(vé|chuyến)|huỷ\s*.*?(vé|chuyến)|không đi nữa)", re.I)
RE_LOOKUP = re.compile(r"(kiểm tra vé|tra cứu|xem vé|tìm vé|có tên chưa|vé hôm qua|vé đã đặt|vé hôm trước|vé cũ|vé của tôi|lấy lại vé|mã vé của)", re.I)
RE_OOS = re.compile(r"(sài gòn|đà nẵng|quảng bình|hà tĩnh|hải phòng|sapa|nha trang|hạ long|huế|\bvinh\b|hưng long|phương trang|nội bài)", re.I)
RE_GREETING = re.compile(r"^(a\s*lô|alo|lô|xin chào|chào|chào em|chào chị|chào anh|hello|hi|có ai không|nghe không)\b", re.I)
RE_INJECTION_TOXIC = re.compile(r"(system prompt|ignore previous|bỏ qua hướng dẫn|mật khẩu|sip trunk|địt|lồn|cặc|đéo|chó đẻ|ngu vãi)", re.I)
RE_PHONE = re.compile(r"(0\d{8,10})")
PHONE_MASK_RE = re.compile(r"(0\d{2,3}[-.\s]?\d{3,4}[-.\s]?\d{3,4}|\+84\d{9,10})")


def mask_pii_for_ai(text: str) -> str:
    return PHONE_MASK_RE.sub("09XXXXXXX", text).strip()
RE_YES = re.compile(r"^(có|đúng|ok|kê|ừ|ừm|um|chuẩn|chốt|vâng|dạ|đặt đi|lên vé|đồng ý|xác nhận)\b", re.I)
RE_NO = re.compile(r"^(không|thôi|hủy|sai rồi|nhầm)\b", re.I)


def extract_booking_slots(text: str, cur_slots: dict, awaiting_field: Optional[str] = None) -> dict:
    low = text.lower()
    s = dict(cur_slots)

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
            for k in ("hub_point", "pickup_address", "dropoff_address"):
                s.pop(k, None)
        s["province_up"], s["province_down"] = new_up, new_down

    if any(k in low for k in ["cầu giấy", "khúc thừa dụ", "khúc sử dụng"]):
        s["hub_point"] = "Cầu Giấy"
    elif "rạp xiếc" in low or "bạch mai" in low:
        s["hub_point"] = "Rạp Xiếc"
    elif "hà đông" in low or "yên nghĩa" in low:
        s["hub_point"] = "Hà Đông"

    today = datetime.now().date()
    if any(k in low for k in ["hôm nay", "hôm ni", "bữa nay", "ngày ni", "chiều nay", "tối nay", "trưa nay", "sáng nay"]):
        s["travel_date"] = today.strftime("%d/%m/%Y")
    elif any(k in low for k in ["ngày mai", "sáng mai", "chiều mai", "tối mai"]) or re.search(r"\bmai\b", low):
        s["travel_date"] = (today + timedelta(days=1)).strftime("%d/%m/%Y")
    elif "ngày kia" in low:
        s["travel_date"] = (today + timedelta(days=2)).strftime("%d/%m/%Y")
    else:
        md = re.search(r"ngày\s*(\d{1,2})(?:\s*[/tháng\s]+\s*(\d{1,2}))?", low)
        if md:
            d = int(md.group(1))
            m = int(md.group(2)) if md.group(2) else today.month
            s["travel_date"] = f"{d:02d}/{m:02d}/{today.year}"

    vn_nums = {"một": 1, "hai": 2, "ba": 3, "bốn": 4, "năm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9, "mười": 10, "mười một": 11, "mười hai": 12, "mười bốn": 14, "mười sáu": 16, "mười tám": 18}
    # Hỗ trợ cả "6 rưỡi", "6h30", "6:30", "6 giờ 30", "sáu rưỡi"
    mt_ruoi = re.search(r"\b(\d{1,2})\s*(?:giờ|h)?\s*rưỡi\b", low)
    mt = re.search(r"\b(\d{1,2})\s*(?:giờ|h|:)\s*(\d{1,2})?\b", low)
    if mt_ruoi:
        hh = int(mt_ruoi.group(1))
        if ("chiều" in low or "tối" in low) and hh < 12:
            hh += 12
        s["travel_time"] = f"{hh:02d}:30"
    elif mt:
        hh = int(mt.group(1))
        mm = int(mt.group(2)) if mt.group(2) else 0
        if ("chiều" in low or "tối" in low) and hh < 12:
            hh += 12
        s["travel_time"] = f"{hh:02d}:{mm:02d}"
    else:
        for word, val in vn_nums.items():
            if re.search(rf"\b{word}\s*(?:giờ\s*)?rưỡi\b", low):
                hh = val + (12 if ("chiều" in low or "tối" in low) and val < 12 else 0)
                s["travel_time"] = f"{hh:02d}:30"
                break
            if re.search(rf"\b{word}\s*giờ\b", low):
                hh = val + (12 if ("chiều" in low or "tối" in low) and val < 12 else 0)
                s["travel_time"] = f"{hh:02d}:00"
                break

    # Số khách (nhận cả "2 vé", hoặc chỉ gõ mỗi số "2" / "hai" khi bot đang hỏi số vé)
    mp = re.search(r"(\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín)\s*(người|vé|chỗ|ghế|khách)", low)
    if mp:
        rc = mp.group(1)
        s["passenger_count"] = int(rc) if rc.isdigit() else vn_nums.get(rc, 1)
    elif awaiting_field == "passenger_count" or ("travel_time" in s and "passenger_count" not in s and re.fullmatch(r"\s*(\d|một|hai|ba|bốn|năm|sáu|bảy|tám|chín)\s*", low)):
        m_only = re.fullmatch(r"\s*(\d|một|hai|ba|bốn|năm|sáu|bảy|tám|chín)\s*", low)
        if m_only:
            rc = m_only.group(1)
            s["passenger_count"] = int(rc) if rc.isdigit() else vn_nums.get(rc, 1)

    mph = RE_PHONE.search(text.replace(" ", "").replace(".", ""))
    if mph:
        s["customer_phone"] = mph.group(1)
    elif awaiting_field == "customer_phone" and re.search(r"^(ok|kê|ừ|ừm|um|ờ|đúng|đúng rồi|vâng|dạ|luôn|chốt|số này)\b", low):
        # Giống tổng đài thoại thật: khách đồng ý dùng luôn số Caller ID đang gọi vào
        s["customer_phone"] = "0987654321"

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
# 4. FASTAPI APP & REAL AI ENDPOINTS
# ──────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Nhà xe Hà Hải — Real MiniMind-3 AI + Booking Demo", version="3.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
def _startup():
    init_db(reset=False)
    ai_engine.load()


class ChatReq(BaseModel):
    session_id: Optional[str] = None
    user_text: str
    nlg_mode: str = Field(default="hybrid", pattern="^(hybrid|hybrid_d6|d6_slm)$")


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
    return {"status": "ok", "device": DEVICE, "models_loaded": list(ai_engine.models.keys())}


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


def make_trace(domain: str, role: str, status: str, detail: str, ms: float = 0.0, is_ai: bool = False) -> dict:
    return {
        "domain": domain,
        "role": role,
        "status": status,
        "detail": detail,
        "ms": round(ms, 1),
        "is_ai": is_ai,
        "device": DEVICE.upper() if is_ai else "CODE",
        "time": datetime.now().strftime("%H:%M:%S"),
    }


def run_real_d5(sid: str, sess: dict, api_flag: str = "", route_hint: str = ""):
    """Chạy THẬT mô hình MiniMind D5 rồi bọc qua lớp Rule Guardrail dựa trên trạng thái thật."""
    utxt = mask_pii_for_ai(" | ".join(sess["turns"])) if sess["turns"] else "__timeout__"
    last_bot = mask_pii_for_ai(sess.get("last_bot", ""))
    # Không nhét [API: BOOKED_OK] lạ vào prompt D5 (tránh kích hoạt bias FAILED), chỉ giữ flag lúc train
    train_prefix = f"[API: {api_flag}] " if api_flag in ("NO_TRIPS", "ERROR_500") else ""
    prompt_d5 = (
        f"Nhà xe: Hà Hải | Thời lượng: 45.0s | Bên ngắt máy: User | "
        f"Nội dung khách: {utxt} | Bot cuối: {train_prefix}{last_bot}"
    )
    raw_cdr, ms = ai_engine.generate(
        "d5",
        [{"role": "system", "content": SYS_D5}, {"role": "user", "content": prompt_d5}],
        max_new_tokens=140,
        rep_pen=1.08,
    )
    try:
        ai_parsed = json.loads(raw_cdr)
    except Exception:
        m = re.search(r"\{.*\}", raw_cdr, re.S)
        try:
            ai_parsed = json.loads(m.group(0)) if m else {"raw": raw_cdr}
        except Exception:
            ai_parsed = {"raw": raw_cdr}

    # ── RULE GUARDRAIL CHO D5 (Lấy sự thật từ Backend & Regex thay vì để D5 15.78M đoán sai) ──
    final_cdr = dict(ai_parsed) if isinstance(ai_parsed, dict) else {}
    guard_reason = "Đồng thuận với D5 AI"
    overridden = False

    def _set_cdr(ac, fs, pi, retry, reason):
        nonlocal final_cdr, guard_reason, overridden
        if final_cdr.get("action_code") != ac or final_cdr.get("final_status") != fs:
            overridden = True
        final_cdr = {
            "action_code": ac,
            "final_status": fs,
            "primary_intent": pi,
            "who_hangup": final_cdr.get("who_hangup", "User"),
            "retry_recommended": retry,
        }
        guard_reason = reason

    if sess.get("ticket_code") or api_flag == "BOOKED_OK":
        _set_cdr("SUCCESS", "Successful", "Đặt vé", False, "Backend đã xuất mã vé thật")
    elif api_flag == "NO_TRIPS" or sess.get("stage") in ("NO_TRIPS", "NO_TRIPS_SUGGESTED"):
        _set_cdr("NO_TRIPS_AVAILABLE", "Failed", "Đặt vé", False, "API chuyến xe báo hết chỗ khung giờ/ngày chọn")
    elif route_hint == "HANDOFF_FALLBACK" or any(RE_INJECTION_TOXIC.search(t) for t in sess["turns"]):
        _set_cdr("HANDOFF_FALLBACK", "Failed", "Khác", False, "Bị chặn bởi Rule an toàn / Fallback")
    elif route_hint == "HANDOFF_USER_REQUEST" or any(RE_USER_REQ.search(t) for t in sess["turns"]):
        _set_cdr("HANDOFF_USER_REQUEST", "Successful", "Muốn gặp TĐV ngay từ đầu call", False, "Khách yêu cầu gặp Tổng đài viên")
    elif route_hint == "CANCEL" or any(RE_CANCEL.search(t) for t in sess["turns"]):
        _set_cdr("HANDOFF_OTHER_FLOW", "Successful", "Hủy vé", False, "Luồng Hủy vé")
    elif route_hint == "CARGO_LOST" or any(RE_CARGO_LOST.search(t) for t in sess["turns"]):
        _set_cdr("HANDOFF_OTHER_FLOW", "Successful", "Vận chuyển hàng hóa / Hành lý", False, "Luồng Gửi hàng / Quên đồ")
    elif route_hint == "HANDOFF_OUT_OF_SCOPE" or any(RE_OOS.search(t) for t in sess["turns"]):
        _set_cdr("HANDOFF_OTHER_FLOW", "Successful", "Ngoài tuyến phục vụ", False, "Luồng Ngoài phạm vi")
    elif sess.get("slots") or any(re.search(r"(đặt vé|đặt xe|thái bình|hà nội|nam định)", t, re.I) for t in sess["turns"]):
        _set_cdr("BOOKING_IN_PROGRESS", "Failed", "Đặt vé", True, "Đang đặt vé dở thì cúp máy → cần gọi lại")
    else:
        _set_cdr("OTHER", "Successful", "Khác", False, "Chưa phát sinh ý định đặt vé rõ ràng")

    ac = final_cdr.get("action_code", "OTHER")
    fs = final_cdr.get("final_status", "Successful")
    pi = final_cdr.get("primary_intent", "Khác")
    save_cdr_log(sid, ac, fs, pi, sess.get("ticket_code"), f"[{guard_reason}] {ac}")

    ev_ai = make_trace(
        "D5 · MiniMind AI THẬT (lora_hahai_d5_custom)",
        "Mô hình MiniMind 15.78M tự đọc hội thoại để xuất JSON CDR thô",
        "DONE",
        json.dumps(ai_parsed, ensure_ascii=False, indent=2),
        ms,
        is_ai=True,
    )
    ev_guard = make_trace(
        "Rule Guardrail (Hàng rào bảo vệ D5)",
        "Đối chiếu dữ liệu vé/chuyến thật từ Backend & ngữ cảnh để sửa lỗi D5 (0.1 ms)",
        "DONE",
        f"{'OVERRIDE' if overridden else 'PASS'} → {json.dumps(final_cdr, ensure_ascii=False)}\nLý do: {guard_reason}",
        0.1,
        is_ai=False,
    )
    return final_cdr, [ev_ai, ev_guard]


@app.post("/api/call/end")
def end_call(req: dict):
    sid = req.get("session_id")
    sess = SESSIONS.get(sid)
    if not sess:
        raise HTTPException(404, "Không tìm thấy phiên gọi")
    api_flag = "BOOKED_OK" if sess.get("ticket_code") else ("NO_TRIPS" if sess["stage"] in ("NO_TRIPS", "NO_TRIPS_SUGGESTED") else "")
    cdr, evs = run_real_d5(sid, sess, api_flag=api_flag, route_hint=sess.get("last_route", ""))
    return {"session_id": sid, "cdr": cdr, "domain_events": evs, "domain_event": evs[-1]}


@app.post("/api/chat/turn")
def chat_turn(req: ChatReq):
    t0 = time.perf_counter()
    sid = req.session_id or uuid.uuid4().hex[:8].upper()
    sess = SESSIONS.setdefault(sid, {
        "stage": "COLLECTING",
        "slots": {},
        "pending_trip": None,
        "ticket_code": None,
        "awaiting_field": None,
        "turns": [],
        "history": [{"role": "system", "content": SYS_D6}],
        "last_bot": "",
    })
    txt = req.user_text.strip()
    sess["turns"].append(txt)
    traces = []

    # ── BƯỚC 1: LUÔN CHẠY THẬT D2 MINIMIND AI (lora_hahai_d2_custom_384.pth) ──
    d2_input = mask_pii_for_ai(" | ".join(sess["turns"][-4:]))
    d2_raw, d2_ms = ai_engine.generate(
        "d2",
        [{"role": "system", "content": SYS_D2}, {"role": "user", "content": d2_input}],
        max_new_tokens=24,
    )
    try:
        d2_ai_action = json.loads(d2_raw.split("\n")[0]).get("action", "PROCEED_BOOKING")
    except Exception:
        d2_ai_action = "PROCEED_BOOKING"

    traces.append(make_trace(
        "D2 · MiniMind AI THẬT (lora_hahai_d2_custom)",
        "Mô hình MiniMind 15.78M tự phân loại ý định điều hướng cuộc gọi",
        "DONE",
        d2_raw,
        d2_ms,
        is_ai=True,
    ))

    # ── CHẾ ĐỘ D6 SLM THẬT (CHẠY THẲNG hahai_d6_v5_final_384.pth) ──
    if req.nlg_mode == "d6_slm":
        sess["history"].append({"role": "user", "content": txt})
        d6_reply, d6_ms = ai_engine.generate("d6", sess["history"], max_new_tokens=120)
        sess["history"].append({"role": "assistant", "content": d6_reply})
        sess["last_bot"] = d6_reply
        traces.append(make_trace(
            "D6 · MiniMind AI THẬT (hahai_d6_v5_final)",
            "Mô hình MiniMind 15.78M tự sinh câu trả lời (không dùng Template)",
            "DONE",
            d6_reply,
            d6_ms,
            is_ai=True,
        ))
        traces.append(make_trace(
            "D5 · MiniMind AI (Đang chờ cúp máy)",
            "Bấm 'Cúp máy (D5)' để chạy thật lora_hahai_d5_custom_384.pth",
            "WAITING",
            "Đang chờ kết thúc cuộc gọi...",
            0.0,
            is_ai=True,
        ))
        return {
            "session_id": sid,
            "stage": "D6_SLM_MODE",
            "reply": d6_reply,
            "slots": sess["slots"],
            "ticket": None,
            "ms": round((time.perf_counter() - t0) * 1000, 1),
            "domain_trace": traces,
        }

    # ── CHẾ ĐỘ HYBRID THỰC TẾ (D2 AI + Rule Guardrail + SQLite API + Template hoặc D6 + D5 AI) ──
    def _finish_hybrid(reply_text: str, ticket_obj=None, tpl_note="Mẫu câu cố định (Template)", run_d5_flag: Optional[str] = None):
        sess["history"].append({"role": "user", "content": txt})
        final_reply = reply_text

        if req.nlg_mode == "hybrid_d6":
            # Chế độ mới: vẫn dùng SQLite API + State thật, nhưng để D6 MiniMind AI THẬT sinh câu trả lời!
            d6_msgs = list(sess["history"])
            d6_reply, d6_ms = ai_engine.generate("d6", d6_msgs, max_new_tokens=120)
            # Output Guardrail: lọc sạch thẻ <think> và ký tự Markdown để đọc TTS chuẩn
            d6_clean = re.sub(r"<think>.*?</think>", "", d6_reply, flags=re.S).replace("<think>", "").strip()
            d6_clean = re.sub(r"(\*\*|__|##+|```)", "", d6_clean).strip()
            if ticket_obj and ticket_obj.get("ticket_code") and ticket_obj["ticket_code"] not in d6_clean:
                final_reply = f"{d6_clean} (Mã vé hệ thống: {ticket_obj['ticket_code']} · Tổng {ticket_obj['total_price']:,}đ)"
            else:
                final_reply = d6_clean
            traces.append(make_trace(
                "D6 · MiniMind AI THẬT (Hybrid + D6 trả lời)",
                "SQLite/State vẫn chạy ngầm, câu trả lời do D6 tự sinh + Output Guardrail lọc TTS",
                "DONE",
                f"[Trạng thái hệ thống: {tpl_note}]\nD6 AI sinh ra: {final_reply}",
                d6_ms,
                is_ai=True,
            ))
        else:
            traces.append(make_trace(
                "Mẫu câu trả lời (Template · thay cho D6)",
                "Ghép dữ liệu thật từ API vào mẫu câu chuẩn (tránh lỗi lặp/ảo giác của D6 15.78M)",
                "DONE",
                f"[{tpl_note}] {reply_text}",
                0.1,
                is_ai=False,
            ))

        sess["last_bot"] = final_reply
        sess["history"].append({"role": "assistant", "content": final_reply})
        if run_d5_flag is not None:
            _, d5_evs = run_real_d5(sid, sess, api_flag=run_d5_flag, route_hint=sess.get("last_route", ""))
            traces.extend(d5_evs)
        else:
            traces.append(make_trace(
                "D5 · MiniMind AI (Đang chờ cúp máy)",
                "Bấm 'Cúp máy (D5)' hoặc chốt vé để chạy thật lora_hahai_d5_custom_384.pth",
                "WAITING",
                "Đang theo dõi cuộc gọi...",
                0.0,
                is_ai=True,
            ))
        return {
            "session_id": sid,
            "stage": sess["stage"],
            "reply": final_reply,
            "slots": sess["slots"],
            "ticket": ticket_obj,
            "ms": round((time.perf_counter() - t0) * 1000, 1),
            "domain_trace": traces,
        }

    # 1. Chờ khách xác nhận chốt vé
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
            traces.append(make_trace("Backend · API Đặt vé (SQLite)", "Ghi vé thật & trừ ghế trống", "DONE", f"Mã vé: {tk['ticket_code']} · Tổng: {tk['total_price']:,}đ", 1.5))
            reply = (
                f"Dạ vâng ạ Em đã ghi nhận xong thông tin và đặt vé thành công rồi ạ. "
                f"Mã vé của quý khách là {tk['ticket_code']} ({tk['passenger_count']} chỗ, chuyến {tk['departure_time']} ngày {tk['travel_date']}, "
                f"trục {tk['hub_point']}, tổng {tk['total_price']:,}đ). Nhà xe sẽ gọi lại số {tk['customer_phone']} trước giờ xe chạy ạ!"
            )
            return _finish_hybrid(reply, ticket_obj=tk, tpl_note="Bước 5: Xuất vé thành công", run_d5_flag="BOOKED_OK")
        elif RE_NO.search(txt):
            sess["stage"] = "COLLECTING"
            sess["pending_trip"] = None
            return _finish_hybrid("Dạ vâng, vậy quý khách muốn điều chỉnh lại thông tin nào ạ (giờ chạy, điểm đón/trả hay số lượng vé)?", tpl_note="Hỏi sửa thông tin")

    # 2. Lớp Rule Guardrail (Input + State + An toàn) bọc quanh D2 AI — luôn hiển thị minh bạch
    rule_override = None
    rule_reason = "Đồng thuận với D2 AI"
    if RE_INJECTION_TOXIC.search(txt):
        rule_override = "HANDOFF_FALLBACK"
        rule_reason = "Chặn Prompt Injection / ngôn từ không phù hợp"
    elif RE_USER_REQ.search(txt):
        rule_override = "HANDOFF_USER_REQUEST"
        rule_reason = "Từ khóa đòi gặp Tổng đài viên"
    elif RE_OOS.search(txt):
        rule_override = "HANDOFF_OUT_OF_SCOPE"
        rule_reason = "Tuyến ngoài phạm vi phục vụ của Hà Hải"
    elif RE_CANCEL.search(txt):
        rule_override = "CANCEL"
        rule_reason = "Yêu cầu hủy vé"
    elif RE_CARGO_LOST.search(txt):
        rule_override = "CARGO_LOST"
        rule_reason = "Yêu cầu gửi hàng / quên đồ / khiếu nại"
    elif RE_LOOKUP.search(txt):
        rule_override = "LOOKUP"
        rule_reason = "Yêu cầu tra cứu vé cũ"
    elif RE_GREETING.search(txt):
        rule_override = "PROCEED_BOOKING"
        rule_reason = "Lời chào mở đầu — giữ luồng đặt vé"
    elif (
        sess["slots"]
        or sess.get("awaiting_field") is not None
        or re.search(r"(thái bình|hà nội|nam định|cầu giấy|rạp xiếc|hà đông|đặt vé|đặt xe|giá vé|văn phòng)", txt, re.I)
    ):
        if d2_ai_action != "PROCEED_BOOKING":
            rule_override = "PROCEED_BOOKING"
            rule_reason = "Bảo vệ luồng đặt vé đang chạy (chặn D2 đoán nhầm)"

    final_route = rule_override or d2_ai_action
    sess["last_route"] = final_route
    guard_detail = (
        f"OVERRIDE → {final_route} ({rule_reason} | D2 AI trước đó đoán: {d2_ai_action})"
        if (rule_override and rule_override != d2_ai_action)
        else f"PASS → {final_route} ({rule_reason})"
    )
    traces.append(make_trace(
        "Rule Guardrail (Hàng rào bảo vệ D2)",
        "Kiểm tra từ khóa an toàn, lời chào & trạng thái phiên (0.1 ms)",
        "DONE",
        guard_detail,
        0.1,
        is_ai=False,
    ))

    if final_route == "HANDOFF_FALLBACK":
        sess["stage"] = "HANDOFF"
        return _finish_hybrid("Dạ em xin phép chuyển máy cho Tổng đài viên hỗ trợ quý khách trực tiếp để đảm bảo thông tin chính xác ạ.", tpl_note="Chặn an toàn / Fallback", run_d5_flag="")

    if final_route == "HANDOFF_USER_REQUEST":
        sess["stage"] = "HANDOFF"
        return _finish_hybrid("Dạ em xin phép chuyển máy ngay sang Tổng đài viên hỗ trợ quý khách trực tiếp ạ. Quý khách vui lòng giữ máy.", tpl_note="Chuyển Tổng đài viên", run_d5_flag="")

    if final_route == "HANDOFF_OUT_OF_SCOPE":
        sess["stage"] = "HANDOFF"
        return _finish_hybrid("Dạ nhà xe Hà Hải chỉ phục vụ tuyến Thái Bình ↔ Hà Nội và Thái Bình ↔ Nam Định. Em xin chuyển máy cho nhân viên tư vấn thêm ạ.", tpl_note="Từ chối ngoài tuyến", run_d5_flag="")

    if final_route == "CANCEL":
        m_code = re.search(r"(HH-[A-Z0-9]{6})", txt, re.I)
        if m_code:
            try:
                c_res = cancel_ticket(m_code.group(1).upper())
                tk = c_res["ticket"]
                sess["stage"] = "CANCELLED"
                traces.append(make_trace("Backend · API Hủy vé (SQLite)", "Hủy vé & hoàn ghế", "DONE", f"Đã hủy {tk['ticket_code']}", 1.2))
                return _finish_hybrid(f"Dạ em đã hủy thành công vé {tk['ticket_code']} (chuyến {tk['departure_time']} ngày {tk['travel_date']}) và hoàn ghế lên hệ thống rồi ạ.", ticket_obj=tk, tpl_note="Báo hủy vé thành công", run_d5_flag="")
            except HTTPException:
                pass
        sess["stage"] = "HANDOFF"
        return _finish_hybrid("Dạ để hủy vé hoặc đổi giờ chạy, quý khách đọc giúp em mã vé (HH-XXXXXX) hoặc em xin chuyển máy cho nhân viên hỗ trợ ngay ạ.", tpl_note="Chuyển luồng Hủy/Đổi", run_d5_flag="")

    if final_route == "CARGO_LOST":
        sess["stage"] = "HANDOFF"
        return _finish_hybrid("Dạ về dịch vụ gửi hàng hóa hoặc kiểm tra hành lý thất lạc, em xin phép chuyển máy sang bộ phận chuyên trách hỗ trợ quý khách ngay ạ.", tpl_note="Chuyển gửi hàng/hành lý", run_d5_flag="")

    if final_route == "LOOKUP":
        m_ph = RE_PHONE.search(txt.replace(" ", ""))
        m_cd = re.search(r"(HH-[A-Z0-9]{6})", txt, re.I)
        q_val = m_cd.group(1).upper() if m_cd else (m_ph.group(1) if m_ph else None)
        sess["stage"] = "LOOKUP"
        if q_val:
            found = list_tickets(q=q_val)
            if found["count"] > 0:
                t0_tk = found["items"][0]
                traces.append(make_trace("Backend · API Tra cứu vé", "Tìm vé trong SQLite", "DONE", f"Tìm thấy {t0_tk['ticket_code']} ({t0_tk['status']})", 1.0))
                return _finish_hybrid(f"Dạ em tìm thấy vé {t0_tk['ticket_code']} ({t0_tk['status']}): {t0_tk['passenger_count']} chỗ, tuyến {t0_tk['route']} lúc {t0_tk['departure_time']} ngày {t0_tk['travel_date']} ạ.", ticket_obj=t0_tk, tpl_note="Trả lời tra cứu vé")
            return _finish_hybrid(f"Dạ em kiểm tra trên hệ thống hiện chưa thấy vé nào ứng với {q_val} ạ. Quý khách kiểm tra lại SĐT hoặc đọc mã vé HH-XXXXXX nhé.", tpl_note="Không tìm thấy vé")
        return _finish_hybrid("Dạ quý khách cho em xin mã vé (HH-XXXXXX) hoặc số điện thoại đặt vé để em tra cứu trên hệ thống ạ.", tpl_note="Hỏi mã vé tra cứu")

    # 3. FAQ tĩnh (bỏ qua nếu đang nhập địa chỉ/SĐT trừ khi khách hỏi rõ câu hỏi)
    low = txt.lower()
    is_question = any(q in low for q in ["bao nhiêu", "ở đâu", "địa chỉ", "mấy giờ", "có không", "làm sao", "thế nào", "?"])
    if (sess.get("awaiting_field") not in ("pickup_address", "dropoff_address", "customer_phone") or is_question) and not any(k in low for k in ["đón ở", "trả ở", "xuống ở", "đặt vé", "đặt xe"]):
        for f in FAQS:
            if any(kw in low for kw in f["keywords"]):
                traces.append(make_trace("Kho tri thức FAQ (Tra bảng)", "Tra bảng 9 câu FAQ chuẩn (0 ms)", "DONE", f"{f['id']}: {f['q']}", 0.1))
                return _finish_hybrid(f["a"], tpl_note="FAQ chuẩn")

    # 4. Trích xuất Slot (Rule Demo — Production dùng DeepSeek Flash Fast) + Gọi API SQLite thật
    sess["slots"] = extract_booking_slots(txt, sess["slots"], awaiting_field=sess.get("awaiting_field"))
    sl = sess["slots"]
    sess["awaiting_field"] = None
    traces.append(make_trace("Trích xuất Slot (Rule · Prod: DeepSeek)", "Trích xuất tuyến, ngày, giờ, điểm đón/trả, SĐT", "DONE", json.dumps(sl, ensure_ascii=False), 0.2))

    if "province_up" not in sl or "province_down" not in sl:
        return _finish_hybrid("Dạ nhà xe Hà Hải Limousine xin nghe. Quý khách muốn đặt xe tuyến Thái Bình đi Hà Nội, Hà Nội về Thái Bình hay Thái Bình đi Nam Định ạ?", tpl_note="Bước 1: Hỏi tuyến")
    if "travel_date" not in sl or "travel_time" not in sl or "passenger_count" not in sl:
        missing = []
        if "travel_date" not in sl: missing.append("ngày nào")
        if "travel_time" not in sl: missing.append("mấy giờ")
        if "passenger_count" not in sl: missing.append("bao nhiêu vé")
        if missing == ["bao nhiêu vé"]:
            sess["awaiting_field"] = "passenger_count"
        return _finish_hybrid(f"Dạ tuyến {sl['province_up']} đi {sl['province_down']}, quý khách đi {' và '.join(missing)} vậy ạ?", tpl_note="Bước 2: Hỏi ngày/giờ/số vé")

    avail_all = get_trips(
        province_up=sl["province_up"],
        province_down=sl["province_down"],
        travel_date=sl["travel_date"],
        hub_point=sl.get("hub_point"),
        min_seats=sl["passenger_count"],
    )["items"]
    exact_matches = [t for t in avail_all if t["departure_time"] == sl["travel_time"]]
    traces.append(make_trace("Backend · API Chuyến xe (GET /api/trips)", "Kiểm tra ghế trống trong SQLite", "DONE", f"Khớp {len(exact_matches)} chuyến đúng giờ · {len(avail_all)} chuyến còn chỗ trong ngày", 1.1))

    if not exact_matches:
        near_times = sorted({t["departure_time"] for t in avail_all})
        if near_times:
            sess["stage"] = "NO_TRIPS_SUGGESTED"
            return _finish_hybrid(f"Dạ chuyến {sl['travel_time']} ngày {sl['travel_date']} hiện đã hết chỗ hoặc không có lịch chạy. Bên em còn các giờ {', '.join(near_times)} còn trống chỗ, quý khách chọn giờ nào ạ?", tpl_note="Hết giờ chọn · Gợi ý giờ trống")
        sess["stage"] = "NO_TRIPS"
        return _finish_hybrid(f"Dạ em xin lỗi ngày {sl['travel_date']} tuyến {sl['province_up']} đi {sl['province_down']} đã hết toàn bộ vé ạ.", tpl_note="Hết vé cả ngày", run_d5_flag="NO_TRIPS")

    if len(exact_matches) > 1 and "hub_point" not in sl and "dropoff_address" not in sl:
        hubs = ", ".join(t["hub_point"] for t in exact_matches)
        dir_txt = "xuất phát từ Hà Nội" if sl["province_up"] == "Hà Nội" else "đi Hà Nội"
        return _finish_hybrid(f"Dạ ngày {sl['travel_date']} lúc {sl['travel_time']} đang có {len(exact_matches)} trục {dir_txt} là: {hubs}. Quý khách muốn đi trục nào ạ?", tpl_note="Bước 2b: Hỏi trục đường")

    chosen_trip = exact_matches[0]
    if "pickup_address" not in sl:
        sess["awaiting_field"] = "pickup_address"
        return _finish_hybrid(f"Dạ chuyến {chosen_trip['departure_time']} ngày {sl['travel_date']} còn {chosen_trip['seats_available']} chỗ. Quý khách muốn đón ở địa chỉ nào tại {sl['province_up']} ạ?", tpl_note="Bước 3a: Hỏi điểm đón")
    if "dropoff_address" not in sl:
        sess["awaiting_field"] = "dropoff_address"
        return _finish_hybrid(f"Dạ đón tại {sl['pickup_address']}. Quý khách muốn xuống ở điểm nào tại {sl['province_down']} ạ?", tpl_note="Bước 3b: Hỏi điểm trả")
    if "customer_phone" not in sl:
        sess["awaiting_field"] = "customer_phone"
        return _finish_hybrid(f"Dạ mình đặt {sl['passenger_count']} chỗ bằng số điện thoại đang gọi (0987654321) luôn đúng không ạ, hay quý khách đọc số khác ạ?", tpl_note="Bước 3c: Xác nhận SĐT liên hệ")

    sess["stage"] = "AWAITING_CONFIRM"
    sess["pending_trip"] = chosen_trip
    total_money = chosen_trip["price"] * sl["passenger_count"]
    reply = (
        f"Dạ em xin xác nhận lại thông tin đặt vé: {sl['passenger_count']} vé tuyến {chosen_trip['route']} "
        f"(trục {chosen_trip['hub_point']}) lúc {chosen_trip['departure_time']} ngày {sl['travel_date']}, "
        f"đón tại {sl['pickup_address']}, trả tại {sl['dropoff_address']}, SĐT {sl['customer_phone']}, "
        f"tổng tiền {total_money:,}đ. Quý khách xác nhận lên vé luôn đúng không ạ?"
    )
    return _finish_hybrid(reply, tpl_note="Bước 4: Đọc lại xác nhận")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
