// Cache only public app shell/catalogue/reference assets, never private API responses.
const CACHE='phyto-public-v3.0.2';
self.addEventListener('install', e=>{e.waitUntil(caches.open(CACHE).then(async c=>{await c.addAll(['/','/icon.svg','/manifest.webmanifest','/api/catalog']);const html=await (await c.match('/')).text();const paths=[...html.matchAll(/(?:src|href)="(\/assets\/[^" ]+)"/g)].map(x=>x[1]);await c.addAll(paths);const catalogue=await (await c.match('/api/catalog')).json();await Promise.allSettled(catalogue.map(x=>x.image&&c.add(x.image)))}));self.skipWaiting()});
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(k=>k!==CACHE).map(k=>caches.delete(k)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{
 const u=new URL(e.request.url);if(e.request.method!=='GET'||u.origin!==self.location.origin)return;
 const pub=u.pathname==='/api/catalog'||u.pathname.startsWith('/samples/')||u.pathname.startsWith('/botanical/')||u.pathname.startsWith('/assets/')||u.pathname==='/icon.svg'||u.pathname==='/manifest.webmanifest'||(e.request.mode==='navigate'&&u.pathname==='/');
 if(!pub)return;
 e.respondWith(fetch(e.request).then(r=>{if(r.ok){const copy=r.clone();caches.open(CACHE).then(c=>c.put(e.request,copy))}return r}).catch(async()=>{const hit=await caches.match(e.request);if(hit)return hit;if(e.request.mode==='navigate')return await caches.match('/')||Response.error();return Response.error()}));
});
