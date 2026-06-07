import logging
import cv2
import numpy as np
import gc
import traceback
from typing import Optional
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from paddleocr import PaddleOCR
import os
from contextlib import asynccontextmanager

# تحديد متغيرات البيئة
DEBUG = os.getenv("DEBUG", "False").lower() == "true"
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", "10485760"))  # 10MB افتراضي
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")

# كتم سجلات PaddleOCR الداخلية لتنظيف مخرجات Console
logging.getLogger("ppocr").setLevel(logging.ERROR)
logging.getLogger("PIL").setLevel(logging.WARNING)

# إعداد نظام السجلات
logging.basicConfig(
    level=logging.INFO if DEBUG else logging.WARNING,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# متغير لحفظ محرك OCR
ocr_engine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """إدارة دورة حياة التطبيق - تحميل وتنظيف الموارد"""
    global ocr_engine
    
    # تحميل النموذج عند بدء التطبيق
    logger.info("⏳ جاري تحميل محرك الأوزان المستقر للغة العربية في الذاكرة...")
    try:
        ocr_engine = PaddleOCR(use_angle_cls=True, lang='ar', show_log=False)
        logger.info("✅ المحرك جاهز تماماً واستقرت الأوزان بالذاكرة!")
    except Exception as e:
        logger.error(f"❌ فشل في تحميل محرك OCR: {e}")
        raise
    
    yield
    
    # تنظيف الموارد عند إغلاق التطبيق
    logger.info("🔄 جاري تنظيف الموارد...")
    ocr_engine = None
    gc.collect()


# تهيئة تطبيق FastAPI مع إدارة دورة الحياة
app = FastAPI(
    title="Arabic OCR Service",
    description="خدمة ذكية لاستخراج النصوص العربية وإعادة تنظيمها هندسياً من اليمين إلى اليسار",
    version="1.0.0",
    docs_url="/docs" if DEBUG else None,  # إخفاء التوثيق في الإنتاج
    redoc_url="/redoc" if DEBUG else None,
    lifespan=lifespan
)

# تفعيل الـ CORS مع إعدادات محسنة للأمان
if ALLOWED_ORIGINS == ["*"]:
    # للتطوير المحلي فقط
    logger.warning("⚠️ تحذير: CORS مفتوح لجميع المصادر - استخدم للتطوير فقط!")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    max_age=600,  # cache preflight requests for 10 minutes
)


def validate_image_file(file: UploadFile) -> None:
    """التحقق من صحة الملف المرفوع"""
    # التحقق من نوع الملف
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400, 
            detail="الملف المرفوع يجب أن يكون صورة صالحة."
        )
    
    # التحقق من الامتداد
    allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    file_extension = os.path.splitext(file.filename.lower())[1] if file.filename else ''
    
    if file_extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"امتداد الملف غير مدعوم. الامتدادات المدعومة: {', '.join(allowed_extensions)}"
        )


def preprocess_image(img: np.ndarray) -> np.ndarray:
    """معالجة مسبقة للصورة لتحسين جودة OCR"""
    try:
        # التكبير الصافي والنقي بمقدار مرتين (2x) لرفع دقة الحروف
        height, width = img.shape[:2]
        new_width = int(width * 2)
        new_height = int(height * 2)
        
        # استخدام INTER_CUBIC للتكبير عالي الجودة
        scaled_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        
        # تحسينات إضافية للصورة (اختيارية)
        # تحويل لـ grayscale وتطبيق تنعيم طفيف
        if len(scaled_img.shape) == 3:
            gray = cv2.cvtColor(scaled_img, cv2.COLOR_BGR2GRAY)
            # تطبيق تحسين التباين إذا لزم الأمر
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            # تحويل مرة أخرى إلى BGR للـ OCR
            scaled_img = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        
        return scaled_img
        
    except Exception as e:
        logger.error(f"خطأ في معالجة الصورة: {e}")
        raise HTTPException(status_code=500, detail="فشل في معالجة الصورة")


def process_ocr_result(result) -> dict:
    """معالجة نتائج OCR وترتيبها للغة العربية"""
    if not result or not result[0]:
        return {
            "full_text": "",
            "lines": [],
            "word_count": 0,
            "line_count": 0
        }
    
    boxes = result[0]
    processed_boxes = []
    
    # معالجة كل صندوق نص
    for box in boxes:
        coords = box[0]
        text, confidence = box[1]
        
        # تجاهل النصوص ضعيفة الثقة
        if confidence < 0.5:
            continue
            
        # حساب المركز والأبعاد
        cy = sum([p[1] for p in coords]) / 4  # المركز الرأسي
        cx = sum([p[0] for p in coords]) / 4  # المركز الأفقي
        h = max([p[1] for p in coords]) - min([p[1] for p in coords])  # الارتفاع
        
        # تنظيف النص وعكس الحروف للعربية
        cleaned_text = text.strip()
        if cleaned_text:  # تجاهل النصوص الفارغة
            processed_boxes.append({
                'cy': cy,
                'cx': cx,
                'h': h,
                'text': cleaned_text[::-1],  # عكس الحروف للعربية
                'confidence': confidence
            })
    
    if not processed_boxes:
        return {
            "full_text": "",
            "lines": [],
            "word_count": 0,
            "line_count": 0
        }
    
    # ترتيب الصناديق عمودياً من الأعلى للأسفل
    processed_boxes.sort(key=lambda x: x['cy'])
    
    # تجميع الكلمات في أسطر
    lines = []
    current_line = [processed_boxes[0]]
    
    for box in processed_boxes[1:]:
        # إذا كان الفرق في الارتفاع صغير، فهما في نفس السطر
        height_threshold = min(box['h'], current_line[-1]['h']) * 0.6
        if abs(box['cy'] - current_line[-1]['cy']) < height_threshold:
            current_line.append(box)
        else:
            lines.append(current_line)
            current_line = [box]
    
    lines.append(current_line)
    
    # ترتيب الكلمات داخل كل سطر من اليمين لليسار
    final_lines = []
    total_words = 0
    
    for line in lines:
        line.sort(key=lambda x: x['cx'], reverse=True)
        line_text = " ".join([item['text'] for item in line])
        final_lines.append(line_text)
        total_words += len(line)
    
    full_text = "\n".join(final_lines)
    
    return {
        "full_text": full_text,
        "lines": final_lines,
        "word_count": total_words,
        "line_count": len(final_lines)
    }


# معالج الأخطاء العام
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """معالج الأخطاء العام للتطبيق"""
    error_id = str(hash(str(exc)))[:8]  # معرف فريد للخطأ
    
    if DEBUG:
        error_detail = {
            "error_id": error_id,
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc()
        }
        logger.error(f"خطأ [{error_id}]: {traceback.format_exc()}")
    else:
        error_detail = {
            "error_id": error_id,
            "message": "حدث خطأ داخلي في الخادم"
        }
        logger.error(f"خطأ [{error_id}]: {str(exc)}")
    
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "خطأ في الخادم",
            **error_detail
        }
    )


@app.get("/", summary="الصفحة الرئيسية")
async def root():
    """نقطة الدخول الرئيسية للخدمة"""
    return {
        "service": "خدمة استخراج النصوص العربية",
        "version": "1.0.0",
        "status": "متصل",
        "endpoints": {
            "ocr": "/ocr - لمعالجة الصور",
            "health": "/health - للتحقق من حالة الخدمة"
        }
    }


@app.get("/health", summary="فحص صحة الخدمة")
async def health_check():
    """فحص حالة الخدمة والموارد"""
    try:
        # التحقق من توفر محرك OCR
        ocr_status = "متاح" if ocr_engine is not None else "غير متاح"
        
        return {
            "status": "سليم",
            "service": "Arabic OCR Service",
            "ocr_engine": ocr_status,
            "version": "1.0.0",
            "timestamp": str(np.datetime64('now'))
        }
    except Exception as e:
        logger.error(f"خطأ في فحص الصحة: {e}")
        return JSONResponse(
            status_code=503,
            content={
                "status": "خطأ",
                "message": "الخدمة غير متاحة حالياً"
            }
        )


@app.post("/ocrlive", summary="رفع صورة واستخراج النص العربي منها")
async def process_ocr(file: UploadFile = File(..., description="ملف الصورة للمعالجة")):
    """
    معالجة صورة واستخراج النصوص العربية منها مع إعادة ترتيبها بشكل صحيح
    """
    global ocr_engine
    
    # التحقق من توفر محرك OCR
    if ocr_engine is None:
        raise HTTPException(
            status_code=503, 
            detail="محرك OCR غير متاح حالياً. يرجى المحاولة لاحقاً."
        )
    
    # التحقق من صحة الملف
    validate_image_file(file)
    
    # التحقق من حجم الملف
    file_size = 0
    file_bytes = await file.read()
    file_size = len(file_bytes)
    
    if file_size > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"حجم الملف كبير جداً. الحد الأقصى: {MAX_FILE_SIZE // (1024*1024)}MB"
        )
    
    if file_size == 0:
        raise HTTPException(status_code=400, detail="الملف فارغ أو تالف.")
    
    try:
        logger.info(f"معالجة ملف: {file.filename} ({file_size} بايت)")
        
        # تحويل البايتات إلى صورة
        nparr = np.frombuffer(file_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(
                status_code=400, 
                detail="فشل في قراءة الصورة. تأكد من أن الملف صورة صحيحة."
            )
        
        logger.info(f"أبعاد الصورة الأصلية: {img.shape[:2]}")
        
        # معالجة الصورة مسبقاً
        processed_img = preprocess_image(img)
        logger.info(f"أبعاد الصورة بعد المعالجة: {processed_img.shape[:2]}")
        
        # تطبيق OCR
        logger.info("بدء عملية استخراج النص...")
        result = ocr_engine.ocr(processed_img, cls=True)
        
        # معالجة النتائج
        processed_result = process_ocr_result(result)
        
        logger.info(f"تم استخراج {processed_result['word_count']} كلمة في {processed_result['line_count']} سطر")
        
        return {
            "success": True,
            "filename": file.filename,
            "file_size": file_size,
            "image_dimensions": {
                "original": {"width": img.shape[1], "height": img.shape[0]},
                "processed": {"width": processed_img.shape[1], "height": processed_img.shape[0]}
            },
            **processed_result
        }
        
    except HTTPException:
        raise  # إعادة إثارة HTTP exceptions كما هي
    except Exception as e:
        logger.error(f"خطأ في معالجة OCR: {e}")
        raise HTTPException(
            status_code=500, 
            detail=f"حدث خطأ أثناء معالجة الصورة: {str(e)}"
        )
    finally:
        # تنظيف الذاكرة
        gc.collect()


# تشغيل الخادم
if __name__ == "__main__":
    import uvicorn
    
    # إعدادات الخادم
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8001"))
    workers = int(os.getenv("WORKERS", "1"))
    
    if DEBUG:
        # للتطوير المحلي
        logger.info("🚀 تشغيل في وضع التطوير...")
        uvicorn.run(
            "main:app", 
            host=host, 
            port=port,
            reload=True,
            log_level="info"
        )
    else:
        # للإنتاج
        logger.info("🚀 تشغيل في وضع الإنتاج...")
        uvicorn.run(
            "main:app", 
            host=host, 
            port=port,
            workers=workers,
            log_level="warning"
        )