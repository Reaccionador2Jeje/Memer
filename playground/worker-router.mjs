export default {async fetch(request){
  const u=new URL(request.url), p=u.pathname;
  const headers={"X-Content-Type-Options":"nosniff","Referrer-Policy":"no-referrer","Cache-Control":"no-cache"};
  if(request.method!=="GET"&&request.method!=="HEAD")return new Response("Method not allowed",{status:405,headers:{Allow:"GET, HEAD"}});
  if(p==="/health")return Response.json({status:"ok",service:"memer-playground",inference:"browser-wasm",models:manifest.models.map(x=>x.id),revision:manifest.revision},{headers});
  if(Object.hasOwn(assets,p)){
    const [type,body]=assets[p];return new Response(request.method==="HEAD"?null:body,{headers:{...headers,"Content-Type":type}});
  }
  if(p.startsWith("/local/weights/")){
    const file=p.slice("/local/weights/".length);
    const model=manifest.models.find(x=>x.file===file);
    if(!model)return new Response("Unknown model",{status:404,headers});
    try{
      const upstream=await fetch("https://huggingface.co/AtdevDev/Memer/resolve/"+manifest.revision+"/"+model.file,{method:request.method,redirect:"follow"});
      if(!upstream.ok)return new Response("Model download unavailable",{status:502,headers});
      return new Response(request.method==="HEAD"?null:upstream.body,{headers:{...headers,"Content-Type":"application/octet-stream","Cache-Control":"public, max-age=86400","Content-Length":String(model.bytes)}});
    }catch{return new Response("Model download unavailable",{status:502,headers});}
  }
  return new Response("Not found",{status:404,headers});
}};