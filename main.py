import logging
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from paddleocr import PaddleOCR

# كتم سجلات PaddleOCR الداخلية لتنظيف مخرجات 콘솔
logging.getLogger("ppocr").setLevel(logging.ERROR)

# تهيئة تطبيق FastAPI
app = FastAPI(
    title="Arabic OCR Service",
    description="خدمة ذكية لاستخراج النصوص العربية وإعادة تنظيمها هندسياً من اليمين إلى اليسار",
    version="1.0.0"
)

# تفعيل الـ CORS لتتمكن من استدعاء الخدمة من أي دومين أو فرونت-إند
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 🚀 تحميل نموذج الأوزان في الذاكرة مرة واحدة فقط عند إقلاع السيرفر لضمان السرعة القصوى
print("⏳ جاري تحميل محرك الأوزان المستقر للغة العربية في الذاكرة...")
ocr = PaddleOCR(use_angle_cls=True, lang='ar', show_log=False)
print("✅ المحرك جاهز تماماً واستقرت الأوزان بالذاكرة!")


@app.post("/ocr", summary="رفع صورة واستخراج النص العربي منها")
async def process_ocr(file: UploadFile = File(...)):
    # التأكد من أن الملف المرفوع هو صورة فعلاً
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="الملف المرفوع يجب أن يكون صورة.")
    
    try:
        # 1. قراءة بايتات الصورة المرفوعة مباشرة من الذاكرة
        file_bytes = await file.read()
        nparr = np.frombuffer(file_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="فشل في معالجة ملف الصورة، قد يكون تالفاً.")

        # 2. التكبير الصافي والنقي بمقدار مرتين (2x) لرفع دقة الحروف المتشابهة والنقاط
        width = int(img.shape[1] * 2)
        height = int(img.shape[0] * 2)
        scaled_img = cv2.resize(img, (width, height), interpolation=cv2.INTER_CUBIC)
        
        # 3. تمرير المصفوفة المكبرة مباشرة لمحرك الـ OCR (بدون حفظ على القرص)
        result = ocr.ocr(scaled_img, cls=True)
        
        if not result or not result[0]:
            return {
                "success": True,
                "filename": file.filename,
                "full_text": "",
                "lines": []
            }
        
        boxes = result[0]
        processed_boxes = []
        
        # حساب مراكز الصناديق وأبعادها وعكس الحروف للغة العربية
        for box in boxes:
            coords = box[0]
            text, score = box[1]
            
            cy = sum([p[1] for p in coords]) / 4
            cx = sum([p[0] for p in coords]) / 4
            h = max([p[1] for p in coords]) - min([p[1] for p in coords])
            
            processed_boxes.append({
                'cy': cy,
                'cx': cx,
                'h': h,
                'text': text[::-1]  # تصحيح قلب الحروف العربية
            })
        
        # فرز الصناديق عمودياً من الأعلى إلى الأسفل
        processed_boxes.sort(key=lambda item: item['cy'])
        
        # تجميع الكلمات في أسطر بناءً على تقارب الارتفاع (محور Y)
        lines = []
        if processed_boxes:
            current_line = [processed_boxes[0]]
            for box in processed_boxes[1:]:
                if abs(box['cy'] - current_line[-1]['cy']) < (box['h'] * 0.6):
                    current_line.append(box)
                else:
                    lines.append(current_line)
                    current_line = [box]
            lines.append(current_line)
        
        # ترتيب الكلمات داخل كل سطر من اليمين إلى اليسار (محور X تنازلي)
        final_lines = []
        for line in lines:
            line.sort(key=lambda item: item['cx'], reverse=True)
            line_text = " ".join([item['text'] for item in line])
            final_lines.append(line_text)
            
        # دمج الأسطر بالنهاية بفاصل سطر جديد
        full_text = "\n".join(final_lines)
        
        return {
            "success": True,
            "filename": file.filename,
            "full_text": full_text,
            "lines": final_lines
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"حدث خطأ داخلي أثناء المعالجة: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    # تشغيل السيرفر على البورت 8000
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)