// Modo sin conexión: después de la primera visita con internet, la app, el modelo (31 MB), ONNX Runtime y los
// ejemplos quedan en el equipo. La página: red primero (para recibir cambios), copia guardada si no hay red.
// Lo demás: copia guardada primero. Al cambiar el modelo o las librerías, subir VERSION.
const VERSION = "corazon-v2-1";
// Los ejemplos que la app abre por sí misma (botones y ?ejemplo=). Los demo_*.dcm se abren desde el equipo.
const BASE = ["./", "ejemplos/con_cardiomegalia.png", "ejemplos/sin_cardiomegalia.png", "ejemplos/con_cardiomegalia.dcm"];
const EXTERNOS = /^https:\/\/(cdn\.jsdelivr\.net|fonts\.googleapis\.com|fonts\.gstatic\.com)\//;

self.addEventListener("install", e => {
  e.waitUntil(caches.open(VERSION).then(c => Promise.all(BASE.map(u => c.add(u).catch(() => null)))));
  self.skipWaiting();
});
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== VERSION).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});

// La página manda la lista de lo que ya descargó (modelo, wasm, fuentes) para guardarlo sin esperar otra visita.
self.addEventListener("message", e => {
  if (!e.data || e.data.tipo !== "guardar") return;
  const urls = e.data.urls.filter(u => (u.startsWith(self.registration.scope) || EXTERNOS.test(u)) &&
    !/favicon\.ico$/.test(u));   // la app no tiene favicon: su 404 no debe contar como falta
  e.waitUntil(caches.open(VERSION).then(async c => {
    let faltan = 0;
    for (const u of urls) {
      if (await c.match(u, { ignoreSearch: true })) continue;
      try { await c.add(u); } catch { faltan++; }
    }
    if (e.ports[0]) e.ports[0].postMessage({ faltan });
  }));
});

self.addEventListener("fetch", e => {
  const r = e.request;
  if (r.method !== "GET") return;
  if (!r.url.startsWith(self.registration.scope) && !EXTERNOS.test(r.url)) return;
  if (r.mode === "navigate") {
    e.respondWith(fetch(r).then(resp => {
      const copia = resp.clone(); caches.open(VERSION).then(c => c.put("./", copia)); return resp;
    }).catch(() => caches.match("./")));
    return;
  }
  e.respondWith(caches.match(r, { ignoreSearch: true }).then(g => g || fetch(r).then(resp => {
    if (resp.ok && resp.type !== "opaque") { const copia = resp.clone(); caches.open(VERSION).then(c => c.put(r, copia)); }
    return resp;
  })));
});
