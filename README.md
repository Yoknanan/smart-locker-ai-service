# Smart Locker AI Service

FastAPI microservice สำหรับตรวจภาพสิ่งของก่อนฝากเข้าตู้ Smart Locker โดยใช้ OpenCV ตรวจคุณภาพภาพ, YOLO ตรวจจับวัตถุ และ Gemini ประเมินตามนโยบายของตู้ บริการคืนผลให้ Main Backend ซึ่งเป็นผู้ตรวจสิทธิ์และควบคุมการเปิดตู้

## เริ่มใช้งานบนเครื่อง

หลัง clone แล้ว ให้เปิด Terminal ที่โฟลเดอร์โปรเจกต์ ใช้ Python 3.11 และรันคำสั่งต่อไปนี้บน macOS หรือ Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

เปิด `.env` แล้วตั้ง `AI_SERVICE_API_KEY` เป็นคีย์ทดสอบที่แชร์กับ Backend ผ่านช่องทางส่วนตัว สร้างค่าใหม่ได้ด้วย `python -c 'import secrets; print(secrets.token_urlsafe(24))'`

| การตั้งค่า | Mock | โหมดจริง |
| --- | --- | --- |
| `AI_MODE` | `mock` | `real` |
| `AI_SERVICE_API_KEY` | คีย์ที่ตั้งเอง | คีย์ที่ตั้งเอง |
| `GEMINI_API_KEY` | เว้นว่างได้ | คีย์ Gemini ของโปรเจกต์ |
| `GEMINI_MODEL` | ไม่ถูกเรียกใช้ | ตั้งเป็น `gemini-3.5-flash-lite` ซึ่งเคยทดสอบกับภาพตัวอย่างสำเร็จ |
| `YOLO_MODEL` | ไม่ถูกเรียกใช้ | `yolo26n.pt` หรือ path ไปยัง weights ที่เตรียมไว้ |

เริ่มด้วย Mock เพื่อเช็กการเชื่อมต่อ โหมดนี้ตอบ `UNCERTAIN` และ `alert: false` ทุกครั้งที่รับภาพได้ ในโหมดจริง YOLO จะโหลด weights เมื่อมีคำขอที่ผ่านเกณฑ์ภาพ หากใช้ชื่อ weights เริ่มต้นและยังไม่มีไฟล์ Ultralytics จะพยายามดาวน์โหลด โหมดจริงส่งภาพไปยัง Gemini

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8001
```

เปิด [Swagger UI](http://127.0.0.1:8001/docs) แล้วกด **Authorize** ใส่ค่า `AI_SERVICE_API_KEY` จาก `.env` เลือก **POST /api/v1/inspect → Try it out** แล้วอัปโหลด [ภาพหนังสือตัวอย่าง](sample_images/book.jpg) หรือทดสอบผ่าน Terminal ตามตัวอย่างด้านล่าง แก้ `.env` แล้วให้รีสตาร์ต Uvicorn

## API สำหรับ Main Backend

| Method | Path | รายละเอียด |
| --- | --- | --- |
| GET | `/health` | ตอบ `{"status":"ok"}` เมื่อโปรเซสทำงาน ค่า health ไม่สะท้อนสถานะการเชื่อมต่อ Gemini |
| POST | `/api/v1/inspect` | ใช้ header `x-api-key` และ `multipart/form-data` ฟิลด์ `image` รับ JPEG/PNG สูงสุด 10 MiB ส่วน `request_id` เป็นข้อความและส่งหรือเว้นได้ |

บริการส่ง `request_id` เดิมกลับมาหรือสร้างให้เมื่อไม่ได้ส่งมา ใส่คีย์ของบริการไว้ในตัวแปร `AI_SERVICE_API_KEY` ใน shell ก่อนเรียก `curl`

```bash
curl -fsS --max-time 30 http://127.0.0.1:8001/api/v1/inspect \
  -H "x-api-key: ${AI_SERVICE_API_KEY:?Set the service key in this shell}" \
  -F 'image=@sample_images/book.jpg;type=image/jpeg' \
  -F 'request_id=INS-001'
```

ตัวอย่าง response จาก Mock โดยเวลาที่แสดงเป็นค่าตัวอย่าง

```json
{
  "request_id": "INS-001",
  "status": "completed",
  "decision": "UNCERTAIN",
  "risk_level": "unknown",
  "alert": false,
  "detected_items": [],
  "yolo_objects": [],
  "reason": "Mock mode: AI inspection was not performed",
  "metrics": {
    "preprocessing_ms": 0,
    "yolo_ms": 0,
    "gemini_ms": 0,
    "total_ms": 4.2
  }
}
```

`detected_items` คือรายการที่ Gemini ระบุจากภาพ ส่วน `yolo_objects` มีหนึ่งรายการต่อวัตถุที่ YOLO ตรวจพบ แต่ละรายการมี `class_name`, `confidence` และ `bbox` เป็นพิกัด `[x1, y1, x2, y2]` บนภาพหลังย่อ ผล `decision` ครอบคลุมทั้งภาพและ `reason` อธิบายเหตุผลสุดท้ายจากบริการ เวลาทุกค่าใน `metrics` มีหน่วยเป็นมิลลิวินาที

| HTTP status | ความหมาย |
| --- | --- |
| `200` | บริการส่งผลตรวจกลับมา ให้ดู `decision` ก่อนดำเนินการ |
| `400` | ไฟล์ภาพเสียหรืออ่านไม่ได้ |
| `401` | ขาดคีย์หรือคีย์ไม่ตรง |
| `413` | ไฟล์ใหญ่เกินขีดจำกัด |
| `415` | ชนิดไฟล์ไม่รองรับหรือไม่ตรงกับข้อมูลภาพ |
| `422` | ฟิลด์ที่ส่งมาไม่ตรงกับ API |

ดู [ตัวอย่าง Python client](examples/backend_client.py) และ [OpenAPI schema](http://127.0.0.1:8001/openapi.json) สำหรับรายละเอียดการเชื่อมต่อ ตั้ง timeout ฝั่ง Backend ที่ 30 วินาทีตามตัวอย่าง

## การตรวจภาพและแจ้งเตือน

1. **OpenCV** ย่อภาพให้ด้านยาวไม่เกิน 1280 px แล้วตรวจความสว่างกับความเบลอ
2. **YOLO** ตรวจจับวัตถุในภาพเดียวได้หลายชิ้น
3. **Gemini** รับภาพและผล YOLO เป็นข้อมูลประกอบ แล้วเสนอผลตาม [policy prompt](app/gemini_service.py) ผู้ใช้ส่งเฉพาะรูปผ่าน API
4. **[Decision Engine](app/decision.py)** ตรวจผล Gemini กับหลักฐานที่มีแล้วส่งคำตัดสินและ `alert` ให้ Backend

| ผล | เงื่อนไข | `alert` |
| --- | --- | --- |
| `ALLOW` | Gemini ระบุสิ่งของที่เห็นและประเมินความเสี่ยงต่ำ ผลไม่ขัดกับหลักฐานจาก YOLO | `false` |
| `REJECT` | Gemini เสนอให้ปฏิเสธและระบุของต้องห้ามที่เห็นชัดตามนโยบายต้นแบบ | `true` |
| `UNCERTAIN` | ภาพไม่ชัด ของถูกบัง ภาชนะปิด ผลโมเดลขัดกัน หรือวิเคราะห์ไม่สำเร็จ | `false` |

นโยบายไม่มี allowlist ของที่ฝากได้ เช่น กล้วยอาจได้ `ALLOW` ถ้าภาพชัดและผลผ่านเงื่อนไข ของต้องห้ามต้นแบบยังอิง [กฎของโปรเจกต์](app/decision.py) ภาพจากกล้องบอกได้เฉพาะสิ่งที่มองเห็นในภาพ

Backend ใช้ `alert: true` แสดงแจ้งเตือนหรือบันทึกเหตุการณ์ ก่อนสั่งเปิดตู้ต้องได้ `ALLOW`, `alert: false` และตรวจว่าคำขอตรงกัน สิทธิ์ เซสชัน และสถานะตู้ยังถูกต้อง ถ้าได้ `UNCERTAIN`, `REJECT`, timeout หรือ response ผิดรูปแบบ ให้ตู้ยังปิดอยู่

## รัน Docker และเชื่อมต่อกับเพื่อน

```bash
docker build -t smart-locker-ai .
docker run --rm --env-file .env -p 127.0.0.1:8001:8001 smart-locker-ai
```

ถ้า Main Backend อยู่ใน Docker network เดียวกันและชื่อบริการคือ `ai-service` ให้ Backend เรียก `http://ai-service:8001` ถ้า Backend อยู่คนละเครื่องบน LAN ให้ใช้ IP ของเครื่องที่รัน AI Service และเปิดให้รับการเชื่อมต่อบน LAN โดย bind Uvicorn ที่ `0.0.0.0` หรือปรับ port mapping ของ Docker ให้ตรงกับเครือข่ายที่ใช้

เก็บ `.env` ไว้ในเครื่องและส่งเฉพาะ `.env.example` ขึ้น GitHub ค่า API key อาจปรากฏในตัวอย่าง `curl` ที่ Swagger สร้างขึ้น ควรปิดค่านี้ก่อนแชร์ภาพหน้าจอ

## ทดสอบและประเมินผล

```bash
python -m pytest -q
```

ชุดทดสอบปกติใช้ภาพสังเคราะห์และ mock สำหรับโมเดล การทดสอบด้านล่างจะส่งภาพตัวอย่างไปยัง Gemini จริงและต้องตั้งคีย์กับชื่อโมเดลใน `.env` ก่อน

```bash
RUN_LIVE_GEMINI=1 python -m pytest -q tests/test_integration.py -k live_gemini
```

สำหรับวัดความแม่นยำ ให้คัดลอก [CSV template](evaluation/labels.template.csv) เป็น `evaluation/labels.csv` แล้วใส่ path ของภาพและผลที่คาดหวัง `ALLOW`, `REJECT` หรือ `UNCERTAIN` แต่ละ path อ้างอิงจากตำแหน่งของไฟล์ CSV รันคำสั่งประเมินขณะบริการเปิดอยู่

```bash
python -m evaluation.evaluate evaluation/labels.csv evaluation/output/results.csv
python -m evaluation.benchmark_yolo --rounds 5 sample_images/book.jpg
```

ตัวประเมินบันทึกผลรายภาพและสรุป accuracy, confusion matrix, false allows และเวลา ส่วน benchmark วัดเวลาและ FPS ของ YOLO หลังอุ่นโมเดล
