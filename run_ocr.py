import os
import cv2
import logging
from paddleocr import PaddleOCR

# 1. كتم سجلات PaddleOCR الداخلية لتنظيف مخرجات الشاشة
logging.getLogger("ppocr").setLevel(logging.ERROR)

print("⏳ جاري تهيئة محرك الأوزان المستقر للغة العربية...")
ocr = PaddleOCR(use_angle_cls=True, lang='ar', show_log=False)

image_name = 'page-1.png'
temp_scaled_name = 'temp_page_scaled.png'

if os.path.exists(image_name):
    # ---------------------------------------------------------
    # المرحلة الأولى: التكبير الصافي والنقي فقط (بدون فلاتر أبيض وأسود)
    # ---------------------------------------------------------
    print("🛠️ جاري تكبير الصورة بنقاء (تنعيم الحواف لتسهيل التعرف)...")
    
    # قراءة الصورة الأصلية كما هي بكامل ألوانها ونعومتها
    img = cv2.imread(image_name)
    
    # تكبير الصورة بمقدار مرتين (2x) باستخدام INTER_CUBIC المفضلة للـ OCR
    width = int(img.shape[1] * 2)
    height = int(img.shape[0] * 2)
    scaled_img = cv2.resize(img, (width, height), interpolation=cv2.INTER_CUBIC)
    
    # حفظ الصورة المكبرة مؤقتاً
    cv2.imwrite(temp_scaled_name, scaled_img)
    
    # ---------------------------------------------------------
    # المرحلة الثانية: استخراج النصوص ومعالجتها هندسياً
    # ---------------------------------------------------------
    print("📸 جاري قراءة النصوص من الصورة المكبرة النظيفة...")
    result = ocr.ocr(temp_scaled_name, cls=True)
    
    # حذف الصورة المؤقتة فوراً للحفاظ على نظافة المجلد
    if os.path.exists(temp_scaled_name):
        os.remove(temp_scaled_name)
        
    if result and result[0]:
        boxes = result[0]
        processed_boxes = []
        
        # حساب مراكز الصناديق وأبعادها وعكس الكلمات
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
                'text': text[::-1]  # عكس النص المقلوب القادم من المحرك
            })
        
        # فرز الصناديق من الأعلى إلى الأسفل (Y تصاعدي)
        processed_boxes.sort(key=lambda item: item['cy'])
        
        # تجميع الكلمات في أسطر منطقية بناءً على الارتفاع المتقارب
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
        
        # ---------------------------------------------------------
        # المرحلة الثالثة: ترتيب السطور من اليمين إلى اليسار وحفظها
        # ---------------------------------------------------------
        print("\n📝 --- النص العربي المستخرج النهائي (التكبير الصافي) ---")
        with open("extracted_text.txt", "w", encoding="utf-8") as f:
            for line in lines:
                # فرز كلمات السطر الواحد من اليمين إلى اليسار (X تنازلي)
                line.sort(key=lambda item: item['cx'], reverse=True)
                # دمج الكلمات لتكوين السطر الكامل
                line_text = " ".join([item['text'] for item in line])
                
                print(line_text)
                f.write(line_text + "\n")
                
        print("\n💾 ✅ تم حفظ النص المنسق والمحسن في: extracted_text.txt")
    else:
        print("⚠️ لم يتم العثور على أي نصوص داخل الصورة بعد التكبير.")
else:
    print(f"\n❌ لم يتم العثور على ملف الصورة الأصلي باسم '{image_name}'")