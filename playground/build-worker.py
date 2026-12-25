"""Build the self-contained Cloudflare Worker from checked-in Memer sources."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent.parent
def read(name): return (root/name).read_text(encoding="utf-8")
manifest=json.loads(read("playground/model-manifest.json"))
sources={p[4:]:read(p) for p in ["src/memer/__init__.py","src/memer/trainer/__init__.py","src/memer/trainer/model.py","src/memer/trainer/tokenizer.py","src/memer/vision/__init__.py","src/memer/vision/diffusion.py","src/memer/vision/data.py","src/memer/local_runtime.py"]}
remote=read("playground/index.html").replace("— Playground</header>",'— Playground remoto · <a style="color:white" href="/">Modelos locales</a></header>')
import re
remote=re.sub(r"\bhistory\b","conversation",remote)
assets={
 "/": ["text/html; charset=utf-8",read("playground/local.html")],
 "/remote": ["text/html; charset=utf-8",remote],
 "/local/worker.mjs": ["application/javascript; charset=utf-8",read("playground/local-worker.mjs")],
 "/local/client.mjs": ["application/javascript; charset=utf-8",read("playground/local-client.mjs")],
 "/local/sources.json": ["application/json",json.dumps(sources,ensure_ascii=False)],
 "/local/manifest.json": ["application/json",json.dumps(manifest)],
}
target=root/"playground"/"dist"/"worker.mjs"
target.parent.mkdir(exist_ok=True)
target.write_text("const manifest="+json.dumps(manifest,ensure_ascii=False)+";\nconst assets="+json.dumps(assets,ensure_ascii=False)+";\n"+read("playground/worker-router.mjs"),encoding="utf-8")
print(target)
