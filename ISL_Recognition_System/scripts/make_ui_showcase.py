import os
from PIL import Image, ImageDraw, ImageFont

OUT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "output", "figures", "ui_showcase.png",
)


def main():
    upload_dir = r"C:\Users\user\.gemini\antigravity\brain\37d180a0-dabd-4836-aee2-93c6bcde46a0\.user_uploaded"
    img1_path = os.path.join(upload_dir, "media_1797832598521_b9c65041.jpg")
    img2_path = os.path.join(upload_dir, "media_1797832839198_4847bb3c.jpg")

    im1 = Image.open(img1_path).convert("RGB")
    im2 = Image.open(img2_path).convert("RGB")

    # 1. Completely remove personal face & hair in panel (a) using an opaque privacy cover
    # In 1024x539 screenshot: webcam box is x=239..600, y=177..449; hand is x=255..428; face/head is x=428..582, y=180..395
    draw1 = ImageDraw.Draw(im1)
    # Draw rounded opaque privacy mask over head/face area (below top-right 'sentence' pill, right of hand)
    mask_box = (426, 178, 594, 396)
    draw1.rounded_rectangle(mask_box, radius=14, fill=(22, 42, 34), outline=(16, 185, 129), width=2)

    # Restore clean 'sentence' pill look on top-right so HUD stays crisp
    draw1.rounded_rectangle((534, 188, 586, 209), radius=10, fill=(255, 255, 255), outline=(110, 231, 183), width=1)
    try:
        hud_font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 10)
        priv_font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 13)
        sub_font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 10)
    except Exception:
        hud_font = priv_font = sub_font = ImageFont.load_default()
    draw1.text((542, 192), "sentence", fill=(15, 23, 42), font=hud_font)

    # Add neat privacy icon/label inside the masked region
    draw1.text((466, 270), "Face Hidden", fill=(236, 253, 245), font=priv_font)
    draw1.text((462, 290), "(Privacy Mode)", fill=(167, 243, 208), font=sub_font)

    # 2. Crop out personal browser tab/address bar (top 58 px) on both screenshots
    im1 = im1.crop((0, 58, im1.width, im1.height))
    im2 = im2.crop((0, 58, im2.width, im2.height))

    target_w = 1100
    h1 = int(im1.height * (target_w / im1.width))
    h2 = int(im2.height * (target_w / im2.width))
    im1 = im1.resize((target_w, h1), Image.Resampling.LANCZOS)
    im2 = im2.resize((target_w, h2), Image.Resampling.LANCZOS)

    pad = 24
    label_h = 34
    canvas_w = target_w * 2 + pad * 3
    canvas_h = max(h1, h2) + pad * 2 + label_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    canvas.paste(im1, (pad, pad))
    draw.rectangle([pad - 1, pad - 1, pad + target_w, pad + h1], outline=(100, 116, 139), width=2)
    x2 = pad * 2 + target_w
    canvas.paste(im2, (x2, pad))
    draw.rectangle([x2 - 1, pad - 1, x2 + target_w, pad + h2], outline=(100, 116, 139), width=2)

    try:
        cap_font = ImageFont.truetype("C:/Windows/Fonts/timesbd.ttf", 22)
    except Exception:
        cap_font = ImageFont.load_default()

    draw.text((pad + target_w // 2 - 220, pad + h1 + 8), "(a) Live Recognition Studio (Face Anonymized)", fill=(15, 23, 42), font=cap_font)
    draw.text((x2 + target_w // 2 - 230, pad + h2 + 8), "(b) Custom Sign Builder & Sample Management Interface", fill=(15, 23, 42), font=cap_font)

    canvas.save(OUT_PATH, dpi=(300, 300))
    print(f"[OK] Saved anonymized UI showcase: {OUT_PATH}")


if __name__ == "__main__":
    main()
