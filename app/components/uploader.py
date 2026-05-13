"""
components/uploader.py
-----------------------
Styled file uploader and image preview helpers.
"""

import streamlit as st
from PIL import Image
import io
from utils.preprocessing import pil_from_source


def render_image_uploader(key: str = "img_upload") -> object:
    """
    Render a styled image uploader and return the uploaded file object.
    """
    st.markdown("""
    <div style="
        border: 2px dashed rgba(0,212,255,0.35);
        border-radius: 16px;
        padding: 0.5rem 1rem;
        background: rgba(0,212,255,0.03);
        transition: all 0.3s ease;
    ">
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "📁 Drop meal image here · JPG / PNG / WEBP",
        type=["jpg", "jpeg", "png", "webp"],
        key=key,
        help="Upload a clear top-down photo of the meal for best results.",
    )

    st.markdown("</div>", unsafe_allow_html=True)
    return uploaded


def render_image_preview(source, caption: str = "Uploaded Meal") -> None:
    """
    Display a styled image preview with rounded corners and a glowing border.
    source: UploadedFile, PIL.Image, bytes, or file path.
    """
    try:
        img = pil_from_source(source)
    except Exception:
        if isinstance(source, Image.Image):
            img = source
        else:
            st.error("Could not load image for preview.")
            return

    # Resize for display
    max_w = 420
    w, h  = img.size
    if w > max_w:
        img = img.resize((max_w, int(h * max_w / w)), Image.LANCZOS)

    # Convert to bytes for HTML embedding
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    st.image(img, caption=caption, use_container_width=True)


def render_sample_gallery(image_paths: list, labels: list = None) -> int:
    """
    Display a clickable sample image gallery. Returns the index of the clicked image.
    Returns -1 if none clicked.
    image_paths: list of file paths or PIL images
    labels:      optional list of labels for captions
    """
    if not image_paths:
        return -1

    n    = min(len(image_paths), 6)   # max 6 thumbnails
    cols = st.columns(n)
    selected = -1

    for i, (col, path) in enumerate(zip(cols, image_paths[:n])):
        label_text = (labels[i] if labels and i < len(labels) else f"Sample {i+1}")
        with col:
            try:
                img = pil_from_source(path)
                img = img.resize((150, 150), Image.LANCZOS)
                if col.image(img, caption=label_text, use_container_width=True):
                    selected = i
            except Exception:
                col.warning("?")

    return selected
