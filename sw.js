// Garde l'interface et le moteur IA disponibles hors ligne (les modèles sont gérés par Transformers.js)
const C = 'hubia-shell-v1';
const SHELL = ['./', 'index.html', 'worker.js', 'manifest.webmanifest', 'icon-180.png', 'icon-512.png'];
self.addEventListener('install', e => { e.waitUntil(caches.open(C).then(c => c.addAll(SHELL)).then(() => self.skipWaiting())); });
self.addEventListener('activate', e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k.startsWith('hubia-shell') && k !== C).map(k => caches.delete(k)))).then(() => self.clients.claim())); });
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET') return;
  const own = u.origin === location.origin;
  const cdn = u.hostname === 'cdn.jsdelivr.net';
  if (!own && !cdn) return; // API et fichiers Hugging Face : réseau direct
  e.respondWith((async () => {
    const c = await caches.open(C);
    if (own) { // réseau d'abord pour recevoir les mises à jour
      try { const r = await fetch(e.request); if (r.ok) c.put(e.request, r.clone()); return r; }
      catch { return (await c.match(e.request)) || (await c.match('index.html')); }
    }
    const hit = await c.match(e.request); if (hit) return hit;
    const r = await fetch(e.request); if (r.ok) c.put(e.request, r.clone()); return r;
  })());
});
