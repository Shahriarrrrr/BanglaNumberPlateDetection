import cv2
from datetime import datetime
import difflib
import easyocr
from translate import Translator

# Initialize translator
translator = Translator(from_lang="bn", to_lang="en")

# Read area words with UTF-8 encoding
with open('areas.txt', 'r', encoding='utf-8') as f:
    words = f.read().splitlines()

# Vehicle class characters in Bangla
vclass = [
    'গ', 'হ', 'ল', 'ঘ', 'চ', 'ট', 'থ', 'এ',
    'ক', 'খ', 'ভ', 'প', 'ছ', 'জ', 'ঝ', 'ব',
    'স', 'ত', 'দ', 'ফ', 'ঠ', 'ম', 'ন', 'অ',
    'ড', 'উ', 'ঢ', 'শ', 'ই', 'য', 'র'
]

# Generate area dictionary
area_dictionary = [f'{w}-{c}' for w in words for c in vclass]

# Bangla numerals plus the ASCII digits EasyOCR frequently substitutes for
# them (e.g. it reads ৮ as "8", ০ as "0"). Map every digit char to ASCII so
# the number parser keeps these instead of dumping them into the area field.
bn_to_ascii_digit = {
    '০': '0', '১': '1', '২': '2', '৩': '3', '৪': '4',
    '৫': '5', '৬': '6', '৭': '7', '৮': '8', '৯': '9',
}
nums = set(bn_to_ascii_digit) | set('0123456789')

def transliterate(text):
    """Transliterate Bangla text into English."""
    if not text.strip():
        return text  # Return original if text is empty
    try:
        result = text.replace('গ', 'G')
        result = translator.translate(result)
        return result
    except Exception as e:
        print(f"Error in transliteration: {e} for text: {text}")
        return text  # Fallback to original text

def is_valid_license(area, number):
    """Check if the area and number contain only valid characters."""
    allowed_chars = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789- ")
    return all(c in allowed_chars for c in area + number)

def extract_license_text(text, speed):
    print(text)
    result = text.strip()
    area = ""
    number = ""

    # Extract area and number from the text
    for c in result[::-1]:
        if c == "-":
            if len(number) <= 4:
                number += "-"
            else:
                area += "-"
        elif c in nums:
            number += bn_to_ascii_digit.get(c, c)  # normalize ৮/8 etc. to ASCII
        elif 'ঀ' <= c <= '৿' or c == ' ':
            area += c  # keep Bangla letters/space, drop OCR junk like ':' (misread 'গ')

    area = area[::-1]
    match = difflib.get_close_matches(area, area_dictionary, n=1, cutoff=0.5)

    if match:
        area = match[0]

    number = number[::-1]

    # Ensure proper formatting for the number part
    if number.find("-") == -1 and len(number) == 6:
        number = number[:2] + "-" + number[2:]

    # Transliterate area; the number is already normalized to ASCII digits in
    # the loop above, so it needs no (network-dependent) transliteration.
    area_english = transliterate(area)
    number_english = number.strip()

    # Validate license plate
    if not is_valid_license(area_english, number_english):
        print(f"Invalid license plate: {area_english}-{number_english}")
        return None

    # If the number length is incorrect, skip it
    if len(number_english) != 7:
        print(f"Invalid license number length: {number_english}")
        return None

    license_data = {
        "timestamp": datetime.now().isoformat(),
        "area_bangla": area.strip(),
        "area_english": area_english.strip(),
        "number_bangla": number.strip(),
        "number_english": number_english.strip(),
        "original_text": text,
        "speed": round(speed, 2)
    }

    return license_data

def process_plate_region(image, results, speed, reader=None):
    """
    Extract and read text from detected license plates
    Args:
        image: Input image
        results: Detection results
        reader: EasyOCR reader instance (optional)
    Returns:
        List of dictionaries containing plate information
    """
    if reader is None:
        reader = easyocr.Reader(['bn'])

    plates_text = []

    try:
        if not results.boxes:
            return plates_text

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Clamp to image bounds so the region is always valid. We always
            # append one entry per detected box (license_data=None when the box
            # is unusable) so the caller can align plates_text[idx] with
            # results.boxes[idx].
            h, w = image.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if x2 <= x1 or y2 <= y1:
                plates_text.append({"license_data": None, "bbox": (x1, y1, x2, y2)})
                continue

            plate_region = image[y1:y2, x1:x2]

            # Basic checks
            if plate_region.size == 0:
                plates_text.append({"license_data": None, "bbox": (x1, y1, x2, y2)})
                continue

            # Preprocess plate region
            plate_region = cv2.resize(plate_region, None, fx=2, fy=2)
            gray = cv2.cvtColor(plate_region, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            denoised = cv2.fastNlMeansDenoising(enhanced)

            # OCR processing
            ocr_results = reader.readtext(denoised)

            license_data = None
            if ocr_results:
                original_text = " ".join([detection[1] for detection in ocr_results])
                license_data = extract_license_text(original_text, speed)

            # The caller (final.py) draws the bounding box and label; we only
            # return the recognized data here so labels are not drawn twice.
            plates_text.append({
                "license_data": license_data,
                "bbox": (x1, y1, x2, y2)
            })

    except Exception as e:
        print(f"Error processing plate region: {e}")

    return plates_text