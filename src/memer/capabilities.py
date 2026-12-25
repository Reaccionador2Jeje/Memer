"""Bounded auxiliary capabilities; no arbitrary shell execution."""
import base64
import io
import json
import urllib.parse
import urllib.request
import re
import zipfile
from pathlib import Path

MAX_BYTES = 8 * 1024 * 1024

def search(query, language="es"):
    if language not in ("es", "en"):
        raise ValueError("Unsupported language")
    query = query.strip()[:300]
    if not query:
        raise ValueError("Empty query")
    url = "https://" + language + ".wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action":"query","list":"search","srsearch":query,"srlimit":5,"format":"json"})
    req = urllib.request.Request(url, headers={"User-Agent":"Memer/0.1 (AtDev research)"})
    with urllib.request.urlopen(req, timeout=12) as response:
        data = json.loads(response.read(1024*1024))
    import html
    return [{"title":x["title"],"snippet":html.unescape(re.sub("<[^>]+>","",x["snippet"])),
             "url":"https://"+language+".wikipedia.org/?curid="+str(x["pageid"])}
            for x in data["query"]["search"]]

def decode(payload):
    if len(payload) > MAX_BYTES * 4 // 3 + 8:
        raise ValueError("File too large")
    raw = base64.b64decode(payload, validate=True)
    if len(raw) > MAX_BYTES:
        raise ValueError("File too large")
    return raw

def document(filename, payload):
    raw = decode(payload)
    ext = Path(filename).suffix.lower()
    if ext in (".txt",".md",".csv",".json",".py",".js",".html"):
        text = raw.decode("utf-8")
    elif ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted or len(reader.pages)>100:
            raise ValueError("Encrypted or oversized PDF")
        text = "\n".join((p.extract_text() or "")[:20000] for p in reader.pages)
    elif ext == ".docx":
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            if sum(i.file_size for i in z.infolist()) > 32*1024*1024:
                raise ValueError("Expanded document too large")
        from docx import Document
        doc = Document(io.BytesIO(raw))
        text = "\n".join([p.text for p in doc.paragraphs]+[" | ".join(c.text for c in row.cells) for t in doc.tables for row in t.rows])
    else:
        raise ValueError("Unsupported document")
    return {"text":text[:60000],"characters":len(text),"truncated":len(text)>60000}

def image_info(payload):
    from PIL import Image
    with Image.open(io.BytesIO(decode(payload))) as im:
        if im.width*im.height > 16000000:
            raise ValueError("Image too large")
        result = {"width":im.width,"height":im.height,"format":im.format,"mode":im.mode}
        sample = im.convert("RGB")
        sample.thumbnail((128,128))
        colors = sample.quantize(colors=5)
        palette = colors.getpalette()
        result["dominant_colors"] = ["#%02x%02x%02x"%tuple(palette[i*3:i*3+3]) for _,i in sorted(colors.getcolors(),reverse=True)]
        result["semantic_understanding"] = False
        return result

def coding_handoff(prompt, language="python"):
    if not prompt.strip():
        raise ValueError("Empty coding request")
    return {"target":"MemeCode","language":language,"prompt":prompt[:12000],
            "status":"handoff_required","executed":False}
