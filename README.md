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

เริ่มด้วย Mock เพื่อเช็กการเชื่อมต่อ โหมดนี้ตอบ `uncertain` ทุกครั้งที่รับภาพได้ ในโหมดจริง YOLO จะโหลด weights เมื่อมีคำขอที่ผ่านเกณฑ์ภาพ หากใช้ชื่อ weights เริ่มต้นและยังไม่มีไฟล์ Ultralytics จะพยายามดาวน์โหลด โหมดจริงส่งภาพไปยัง Gemini

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8001
```

เปิด [Swagger UI](http://127.0.0.1:8001/docs) แล้วกด **Authorize** ใส่ค่า `AI_SERVICE_API_KEY` จาก `.env` เลือก **POST /api/v1/inspect → Try it out** แล้วอัปโหลด [ภาพหนังสือตัวอย่าง](sample_images/book.jpg) หรือทดสอบผ่าน Terminal ตามตัวอย่างด้านล่าง แก้ `.env` แล้วให้รีสตาร์ต Uvicorn

## API สำหรับ Main Backend

| Method | Path | รายละเอียด |
| --- | --- | --- |
| GET | `/health` | ตอบ `{"status":"ok"}` เมื่อโปรเซสทำงาน |
| POST | `/api/v1/inspect` | ใช้ header `x-api-key` และ `multipart/form-data` ที่มีฟิลด์ `image` เพียงฟิลด์เดียว รับ JPEG/PNG สูงสุด 10 MiB |

ใส่คีย์บริการไว้ในตัวแปร `AI_SERVICE_API_KEY` ใน shell ก่อนเรียก `curl`

```bash
curl -fsS --max-time 30 http://127.0.0.1:8001/api/v1/inspect \
  -H "x-api-key: ${AI_SERVICE_API_KEY:?Set the service key in this shell}" \
  -F 'image=@sample_images/book.jpg;type=image/jpeg'
```

ตัวอย่างผลจากโหมดจริง โดยเวลาที่แสดงเป็นค่าตัวอย่าง

```json
{
  "item_name": "book",
  "detections": [{"class": "book", "confidence": 0.9}],
  "risk_level": "low",
  "decision": "allow",
  "reason": "Gemini assessed the visible items as low risk",
  "processing_time_ms": 1850
}
```

`item_name` สรุปชื่อของที่พบ `detections` รายงานชื่อและความมั่นใจจาก YOLO สูงสุด 50 รายการ และ `processing_time_ms` คือเวลาประมวลผลรวมเป็นมิลลิวินาที ค่า `decision` เป็นผลรวมทั้งภาพและใช้ตัวพิมพ์เล็ก ค่า `risk_level` เป็น `low`, `medium` หรือ `high` หากระบบประเมินความเสี่ยงไม่ได้ จะส่ง `uncertain` กับ `medium` ตามรูปแบบ Gateway

| HTTP status | ความหมาย |
| --- | --- |
| `200` | บริการส่งผลตรวจกลับมา ให้ตรวจ `decision` ก่อนดำเนินการ |
| `401` | ขาดคีย์หรือคีย์ไม่ตรง |
| `413` | ไฟล์ใหญ่เกินขีดจำกัด |
| `415` | ชนิดไฟล์ไม่รองรับหรือไม่ตรงกับข้อมูลภาพ |
| `422` | ภาพเสียหรือ multipart ไม่ตรงตามสัญญา |
| `500` | ข้อผิดพลาดภายในที่จัดการไม่ได้ |

ข้อผิดพลาด HTTP ส่ง JSON รูปแบบ `{"detail":"ข้อความ"}` ถ้าโมเดลขัดข้องระหว่างการตรวจ บริการอาจส่ง `200` พร้อม `decision: "uncertain"` ดู [ตัวอย่าง Python client](examples/backend_client.py) และ [OpenAPI schema](http://127.0.0.1:8001/openapi.json) สำหรับการเชื่อมต่อ โดยตัวอย่างใช้ timeout 30 วินาที

## การตรวจภาพและแจ้งเตือน

OpenCV ตรวจความสว่างและความเบลอ YOLO ตรวจจับวัตถุ แล้ว Gemini ใช้ภาพกับผล YOLO ประเมินตาม [policy prompt](app/gemini_service.py) จากนั้น [Decision Engine](app/decision.py) ตรวจผลก่อนส่งให้ Gateway

- `allow` เมื่อ Gemini ประเมินว่าของที่มองเห็นมีความเสี่ยงต่ำและหลักฐานสอดคล้องกัน
- `reject` เมื่อพบของต้องห้ามที่เห็นชัดตามนโยบาย เช่น ไฟแช็ก ให้ Gateway ใช้ผลนี้แจ้งเตือน
- `uncertain` เมื่อภาพไม่ชัด ของถูกบัง ผลตรวจขัดกัน หรือวิเคราะห์ไม่สำเร็จ สามารถให้ผู้ใช้ถ่ายใหม่ได้

Gateway ต้องตรวจสิทธิ์ เซสชัน และสถานะตู้ก่อนอนุญาตให้ฝาก ส่งผลให้ตู้ยังปิดเมื่อได้ `reject`, `uncertain`, timeout หรือ response ผิดรูปแบบ

ผู้เรียก API รุ่นเดิมต้องเปลี่ยนมาส่งฟิลด์ `image` เพียงฟิลด์เดียว และอ่านผลจาก schema ใหม่ โดยใช้ `decision: "reject"` สำหรับแจ้งเตือนแทนฟิลด์ `alert`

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
