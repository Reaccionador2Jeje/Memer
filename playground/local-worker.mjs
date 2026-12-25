import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/pyodide.mjs";
let py, manifest, active = null, busy = false;
const status = (id, text) => postMessage({id, type:"status", text});
async function getBytes(url, spec, id) {
  let cache, data;
  const request = new Request(url + "?sha256=" + spec.sha256);
  try { cache = await caches.open("memer-int8-v1"); } catch {}
  const saved = cache && await cache.match(request).catch(()=>null);
  async function valid(bytes) {
    if (bytes.byteLength !== spec.bytes) return false;
    const hash = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),x=>x.toString(16).padStart(2,"0")).join("");
    return hash === spec.sha256;
  }
  if (saved) {
    data=await saved.arrayBuffer();
    if(await valid(data)) return data;
    await cache.delete(request).catch(()=>{});
  }
  status(id,"Descargando "+spec.file+"…");
  const response=await fetch(request,{credentials:"omit",cache:"no-store"});
  if(!response.ok) throw Error("No se pudo descargar el modelo ("+response.status+")");
  data=await response.arrayBuffer();
  if(!await valid(data)) throw Error("El archivo descargado no coincide con su SHA-256.");
  if(cache) await cache.put(request,new Response(data)).catch(()=>{});
  return data;
}
async function initialize(id) {
  if(py && manifest) return;
  status(id,"Cargando Python y NumPy en tu dispositivo…");
  const instance=await loadPyodide();
  await instance.loadPackage(["numpy","pillow"]);
  const [sourcesResponse, manifestResponse]=await Promise.all([fetch("/local/sources.json"),fetch("/local/manifest.json")]);
  if(!sourcesResponse.ok || !manifestResponse.ok) throw Error("No se pudo cargar el runtime.");
  const sources=await sourcesResponse.json(), index=await manifestResponse.json();
  if(index.format!=="memer-int8-npz-v1" || index.models.length!==5) throw Error("Manifiesto incompatible");
  instance.FS.mkdirTree("/memer-src");
  for(const [path,content] of Object.entries(sources)){
    if(!/^memer\/[a-z0-9_./]+\.py$/.test(path)||path.includes("..")) throw Error("Ruta de código inválida");
    const dest="/memer-src/"+path;
    instance.FS.mkdirTree(dest.slice(0,dest.lastIndexOf("/")));
    instance.FS.writeFile(dest,content);
  }
  instance.runPython("import sys\nsys.path.insert(0, '/memer-src')\nfrom memer.local_runtime import activate, infer");
  py=instance;manifest=index;
}
self.onmessage=async ({data:req})=>{
  const {id,model}=req;
  if(busy){postMessage({id,type:"error",text:"Ya hay una tarea en ejecución."});return}
  busy=true;
  try {
    await initialize(id);
    const spec=manifest.models.find(m=>m.id===model);
    if(!spec) throw Error("Modelo no publicado");
    if(active!==model){
      active=null;
      const data=await getBytes("/local/weights/"+encodeURIComponent(spec.file),spec,id);
      status(id,"Verificando y reconstruyendo los tensores INT8…");
      py.FS.writeFile("/weights.npz",new Uint8Array(data));
      py.globals.set("_model_id",model);py.globals.set("_sha",spec.sha256);
      try {py.runPython("activate('/weights.npz', _model_id, _sha)");active=model;}
      finally {py.FS.unlink("/weights.npz");}
    }
    status(id,model.startsWith("a3-")?"Generando texto localmente…":"Generando imagen localmente…");
    py.globals.set("_request",JSON.stringify({model,prompt:req.prompt,seed:req.seed,tokens:req.tokens,steps:req.steps}));
    const result=JSON.parse(py.runPython("infer(_request)"));
    postMessage({id,type:"result",result});
  } catch(e){postMessage({id,type:"error",text:String(e.message||e).slice(-1600)});}
  finally{busy=false;}
};
