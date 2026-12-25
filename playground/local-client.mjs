const $=id=>document.getElementById(id);
let worker=null, requestId=0, running=false;
function state(value){running=value;$("send").disabled=value;$("cancel").disabled=!value;$("model").disabled=value;$("purge").disabled=value;}
function mode(){const vision=$("model").value.startsWith("vision-");$("text-opts").hidden=vision;$("image-opts").hidden=!vision;$("hint").textContent=vision?"Generador experimental de geometría o iconos. No genera fotografías ni escenas complejas.":"Modelo experimental de texto. No es todavía un asistente general.";$("prompt").placeholder=vision?($("model").value.endsWith("icons")?"cohete rojo sobre fondo negro":"círculo rojo sobre fondo blanco"):"Usuario: Hola.\nMemer:";}
$("model").onchange=mode;mode();
function show(text){$("status").textContent=text;}
function resetWorker(){if(worker)worker.terminate();worker=null;requestId++;state(false);}
function newWorker(){
  const w=new Worker("/local/worker.mjs",{type:"module"});
  w.onmessage=({data})=>{
    if(data.id!==requestId)return;
    if(data.type==="status")show(data.text);
    else if(data.type==="error"){show("Error: "+data.text);state(false);}
    else if(data.type==="result"){
      const r=data.result;
      if(r.kind==="text"){$("output").textContent=r.text||"(El modelo terminó sin tokens de salida)";}
      else {const url="data:image/png;base64,"+r.png;$("image").src=url;$("image").hidden=false;$("download").href=url;$("download").hidden=false;$("output").textContent=r.width+" × "+r.height+" píxeles nativos"+(r.unknown?.length?"\nPalabras no reconocidas: "+r.unknown.join(", "):"");}
      show("Completado localmente · "+r.model);state(false);
    }
  };
  w.onerror=e=>{show("No se pudo iniciar el runtime: "+e.message);resetWorker();};
  return w;
}
$("send").onclick=()=>{
  const prompt=$("prompt").value.trim(),seed=Number($("seed").value);
  if(!prompt){show("Escribe una solicitud.");return;}
  if(!Number.isInteger(seed)||seed<0||seed>4294967295){show("Semilla inválida.");return;}
  $("output").textContent="";$("image").hidden=true;$("download").hidden=true;state(true);show("Iniciando…");
  try{worker??=newWorker();worker.postMessage({id:++requestId,model:$("model").value,prompt,seed,tokens:Number($("tokens").value),steps:Number($("steps").value)});}
  catch(e){show(e.message);resetWorker();}
};
$("cancel").onclick=()=>{resetWorker();show("Generación cancelada.");};
$("purge").onclick=async()=>{resetWorker();try{await caches.delete("memer-int8-v1");show("Caché eliminada. Los pesos se descargarán la próxima vez.");}catch(e){show("No se pudo borrar la caché: "+e.message);}};
$("mic").onclick=()=>{const R=window.SpeechRecognition||window.webkitSpeechRecognition;if(!R){show("Dictado no disponible en este navegador.");return;}const r=new R();r.lang="es-CL";r.onresult=e=>$("prompt").value=e.results[0][0].transcript;r.onerror=e=>show(e.error);r.start();};
$("speak").onclick=()=>{if(!window.speechSynthesis){show("Lectura de voz no disponible.");return;}const u=new SpeechSynthesisUtterance($("output").textContent.slice(0,4000));u.lang="es-CL";speechSynthesis.cancel();speechSynthesis.speak(u);};
