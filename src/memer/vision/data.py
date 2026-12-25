"""Image-caption ingestion and an original, deterministic synthetic benchmark.

The benchmark only contains abstract geometric shapes. It is not a substitute
for a licensed, diverse image-caption corpus.
"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import re
import unicodedata

import numpy as np
from PIL import Image

COLORS = {
    "red": (216, 43, 56), "blue": (40, 101, 223), "green": (39, 157, 91),
    "yellow": (244, 193, 43), "purple": (137, 74, 201), "orange": (239, 113, 40),
}
BACKGROUNDS = {"white": (246, 244, 237), "black": (29, 32, 40)}
SHAPES = ("circle", "square", "triangle", "diamond", "cross")
ALIASES = {
    "rojo": "red", "roja": "red", "azul": "blue", "verde": "green",
    "amarillo": "yellow", "amarilla": "yellow", "morado": "purple", "morada": "purple",
    "violeta": "purple", "naranja": "orange", "anaranjado": "orange",
    "blanco": "white", "blanca": "white", "negro": "black", "negra": "black",
    "circulo": "circle", "cuadrado": "square", "triangulo": "triangle",
    "rombo": "diamond", "diamante": "diamond", "cruz": "cross",
    "fondo": "background", "sobre": "on", "en": "on",
}
STOP = {"a", "an", "the", "un", "una", "el", "la", "de", "con", "with", "on"}


def words(text):
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    tokens = (ALIASES.get(w, w) for w in re.findall(r"[^\W_]+", text))
    return [w for w in tokens if w not in STOP]


class CaptionEncoder:
    def __init__(self, vocabulary):
        if not isinstance(vocabulary, list) or not 1 <= len(vocabulary) <= 4096:
            raise ValueError("invalid caption vocabulary")
        if any(not isinstance(x, str) or not x or len(x) > 128 for x in vocabulary):
            raise ValueError("invalid caption token")
        if len(set(vocabulary)) != len(vocabulary):
            raise ValueError("duplicate caption token")
        self.vocab = vocabulary
        self.lookup = {word: i for i, word in enumerate(vocabulary)}

    @classmethod
    def fit(cls, captions, max_words=512):
        counts = Counter(w for caption in captions for w in set(words(caption)))
        return cls(sorted(counts, key=lambda w: (-counts[w], w))[:max_words])

    def encode(self, captions):
        result = np.zeros((len(captions), len(self.vocab)), dtype=np.float32)
        for i, caption in enumerate(captions):
            for word in set(words(caption)):
                if word in self.lookup:
                    result[i, self.lookup[word]] = 1
        return result

    def unknown(self, caption):
        return sorted(set(words(caption)) - self.lookup.keys())


def synthetic(count, resolution, seed):
    """Render original geometrical training pairs; inference never calls this."""
    if not 1 <= count <= 100_000 or not 8 <= resolution <= 128:
        raise ValueError("invalid synthetic dataset dimensions")
    rng = np.random.default_rng(seed)
    axis = (np.arange(resolution, dtype=np.float32) + .5) / resolution * 2 - 1
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    images = np.empty((count, resolution, resolution, 3), np.float32)
    captions = []
    colors, backgrounds = list(COLORS), list(BACKGROUNDS)
    for i in range(count):
        name = rng.choice(SHAPES)
        color = rng.choice(colors)
        background = rng.choice(backgrounds)
        x = xx - rng.uniform(-.10, .10)
        y = yy - rng.uniform(-.10, .10)
        radius = rng.uniform(.48, .62)
        if name == "circle":
            distance = np.sqrt(x*x+y*y)-radius
        elif name == "square":
            distance = np.maximum(abs(x),abs(y))-radius*.88
        elif name == "diamond":
            distance = (abs(x)+abs(y))*.7071-radius*.72
        elif name == "triangle":
            distance = np.maximum(y-radius*.70, np.maximum(-y*.5+x*.866, -y*.5-x*.866)-radius*.36)
        else:
            distance = np.minimum(np.maximum(abs(x)-radius*.32, abs(y)-radius),
                                  np.maximum(abs(y)-radius*.32, abs(x)-radius))
        mask = np.clip(.5-distance*resolution*.7,0,1)[...,None]
        fg = np.array(COLORS[color],np.float32)/127.5-1
        bg = np.array(BACKGROUNDS[background],np.float32)/127.5-1
        images[i] = mask*fg+(1-mask)*bg
        captions.append(f"{color} {name} on {background} background")
    return images, captions


def load_pairs(manifest, resolution, maximum=5000):
    """Read JSONL {image: relative path, caption: text}; reject path escapes."""
    manifest = Path(manifest).resolve()
    root = manifest.parent
    images, captions, digests = [], [], []
    seen = set()
    if maximum < 1:
        raise ValueError("maximum must be positive")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        path = (root / row["image"]).resolve()
        caption = row["caption"]
        if not path.is_relative_to(root) or not path.is_file() or not isinstance(caption, str) or not caption.strip():
            raise ValueError("invalid image-caption pair")
        if path.stat().st_size > 25_000_000:
            raise ValueError("image exceeds 25 MB")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            continue
        with Image.open(path) as image:
            if image.width * image.height > 20_000_000:
                raise ValueError("image has too many pixels")
            image = image.convert("RGB")
            # Center crop avoids distorting aspect ratio.
            side = min(image.size)
            left, top = (image.width-side)//2, (image.height-side)//2
            image = image.crop((left,top,left+side,top+side)).resize((resolution,resolution), Image.Resampling.LANCZOS)
            images.append(np.asarray(image, dtype=np.float32)/127.5-1)
        captions.append(caption[:2048])
        digests.append(digest)
        seen.add(digest)
        if len(images) >= maximum:
            break
    if len(images) < 4:
        raise ValueError("need at least four unique images")
    return np.stack(images), captions, digests


ICONS = ("rocket","house","robot","tree","flower","car","boat","mountain")
ALIASES.update({
    "cohete":"rocket","casa":"house","robot":"robot","arbol":"tree","flor":"flower",
    "auto":"car","coche":"car","carro":"car","barco":"boat","montana":"mountain"
})


def synthetic_icons(count,resolution,seed):
    """Original abstract icons with captioned objects, colors and backgrounds."""
    from PIL import ImageDraw
    if not 1 <= count <= 100_000 or not 8 <= resolution <= 128:
        raise ValueError("invalid synthetic dataset dimensions")
    rng=np.random.default_rng(seed)
    images=np.empty((count,resolution,resolution,3),np.float32)
    captions=[]
    for i in range(count):
        icon=str(rng.choice(ICONS))
        color=str(rng.choice(list(COLORS)))
        background=str(rng.choice(list(BACKGROUNDS)))
        fg=COLORS[color]; bg=BACKGROUNDS[background]
        accent=tuple(int(.62*v+.38*255) for v in fg)
        dark=tuple(int(.48*v) for v in fg)
        image=Image.new("RGB",(128,128),bg)
        d=ImageDraw.Draw(image)
        dx=int(rng.integers(-5,6));dy=int(rng.integers(-5,6))
        def rect(box,fill):
            x0,y0,x1,y1=box
            d.rectangle((x0+dx,y0+dy,x1+dx,y1+dy),fill=fill)
        def ell(box,fill):
            x0,y0,x1,y1=box
            d.ellipse((x0+dx,y0+dy,x1+dx,y1+dy),fill=fill)
        def poly(points,fill):
            d.polygon([(x+dx,y+dy) for x,y in points],fill=fill)
        if icon=="rocket":
            poly([(64,17),(83,49),(83,85),(45,85),(45,49)],fg)
            poly([(45,65),(27,99),(45,93)],dark)
            poly([(83,65),(101,99),(83,93)],dark)
            ell((55,43,73,61),bg)
            poly([(53,86),(64,113),(75,86)],accent)
        elif icon=="house":
            rect((30,52,98,103),fg)
            poly([(20,53),(64,19),(108,53)],dark)
            rect((56,76,73,103),bg)
            rect((39,63,51,76),accent);rect((79,63,91,76),accent)
        elif icon=="robot":
            rect((36,32,92,75),fg);rect((42,79,86,103),dark)
            rect((61,20,67,32),dark);ell((57,15,71,25),fg)
            ell((45,43,57,56),bg);ell((71,43,83,56),bg)
            rect((54,63,74,67),bg)
            rect((24,80,35,102),fg);rect((92,80,103,102),fg)
        elif icon=="tree":
            rect((57,70,71,106),dark)
            ell((25,42,103,86),fg);ell((39,22,89,77),fg)
            ell((35,35,56,57),accent)
        elif icon=="flower":
            rect((60,58,68,109),dark)
            poly([(61,97),(39,84),(44,101)],fg)
            poly([(68,81),(90,68),(85,89)],fg)
            for angle in np.linspace(0,2*np.pi,6,endpoint=False):
                cx=64+int(22*np.cos(angle));cy=46+int(22*np.sin(angle))
                ell((cx-14,cy-14,cx+14,cy+14),fg)
            ell((52,34,76,58),accent)
        elif icon=="car":
            poly([(24,64),(39,44),(84,44),(100,64)],fg)
            rect((22,63,106,87),fg)
            poly([(42,49),(57,49),(57,61),(32,61)],bg)
            poly([(62,49),(81,49),(91,61),(62,61)],bg)
            ell((32,77,54,99),dark);ell((76,77,98,99),dark)
            ell((39,84,47,92),accent);ell((83,84,91,92),accent)
        elif icon=="boat":
            poly([(20,82),(109,82),(91,101),(38,101)],fg)
            rect((61,22,66,82),dark)
            poly([(59,27),(31,76),(59,76)],fg)
            poly([(68,35),(96,76),(68,76)],accent)
        else:
            poly([(17,104),(48,40),(70,104)],dark)
            poly([(42,104),(84,23),(111,104)],fg)
            poly([(70,48),(84,23),(95,54),(83,48),(78,55)],accent)
        image=image.resize((resolution,resolution),Image.Resampling.LANCZOS)
        images[i]=np.asarray(image,dtype=np.float32)/127.5-1
        captions.append(f"{color} {icon} on {background} background")
    return images,captions
