// Worker : télécharge, met en cache et exécute les modèles Hugging Face (Transformers.js)
import { pipeline, env, TextStreamer, InterruptableStoppingCriteria } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';

env.allowLocalModels = false;
env.useBrowserCache = true;

let cur = null, curKey = null, curTask = null;
const stopper = new InterruptableStoppingCriteria();
const post = (m, t) => self.postMessage(m, t || []);

async function hasWebGPU() {
  try { return !!(self.navigator.gpu && await self.navigator.gpu.requestAdapter()); } catch { return false; }
}

const raw = r => r && ({ data: r.data, width: r.width, height: r.height, channels: r.channels });

async function load({ id, model, task, dtype, device }) {
  const key = [model, task, dtype || '', device].join('|');
  if (cur && curKey === key) return post({ type: 'ready', id, device: cur._dev, meta: meta() });
  if (cur) { try { await cur.dispose(); } catch {} cur = null; curKey = null; }

  let dev = device;
  if (dev === 'auto') dev = (await hasWebGPU()) ? 'webgpu' : 'wasm';
  if (dev === 'webgpu' && ['q8', 'int8', 'uint8'].includes(dtype)) dev = 'wasm'; // 8 bits mal géré par WebGPU

  const files = {};
  const progress_callback = p => {
    if (p.status === 'progress' && p.file) {
      files[p.file] = { loaded: p.loaded || 0, total: p.total || 0 };
      let loaded = 0, total = 0;
      for (const f of Object.values(files)) { loaded += f.loaded; total += f.total; }
      post({ type: 'progress', id, loaded, total, file: p.file });
    } else if (p.status === 'initiate' && p.file) {
      post({ type: 'progress', id, file: p.file, loaded: 0, total: 0, status: 'initiate' });
    }
  };
  const opts = { progress_callback, device: dev };
  if (dtype) opts.dtype = dtype;
  try {
    cur = await pipeline(task, model, opts);
  } catch (e) {
    if (dev !== 'webgpu') throw e;
    post({ type: 'note', id, text: 'WebGPU indisponible pour ce modèle, bascule sur le processeur…' });
    dev = 'wasm';
    cur = await pipeline(task, model, { ...opts, device: 'wasm' });
  }
  cur._dev = dev; curKey = key; curTask = task;
  post({ type: 'ready', id, device: dev, meta: meta() });
}

function meta() {
  const t = cur?.tokenizer;
  return { mask: t?.mask_token || null, chat: !!t?.chat_template, sr: cur?.processor?.feature_extractor?.config?.sampling_rate || 16000 };
}

const firstText = o => { const x = Array.isArray(o) ? o[0] : o; return x?.translation_text ?? x?.summary_text ?? x?.generated_text ?? ''; };

async function exec(id, task, inp, onToken) {
  if (!cur) throw new Error('Aucun modèle chargé');
  let out;
  switch (task) {
    case 'text-generation': {
      const tok = cur.tokenizer;
      const input = tok.chat_template ? inp.messages
        : inp.messages.filter(m => m.role !== 'system').map(m => m.content).join('\n');
      const streamer = new TextStreamer(tok, { skip_prompt: true, skip_special_tokens: true, callback_function: t => onToken?.(t) });
      stopper.reset();
      const g = { max_new_tokens: inp.max || 256, streamer, stopping_criteria: stopper, return_full_text: false };
      if (inp.temp > 0) Object.assign(g, { do_sample: true, temperature: inp.temp, top_p: 0.95 }); else g.do_sample = false;
      const o = await cur(input, g);
      let txt = o[0].generated_text;
      if (Array.isArray(txt)) txt = txt.at(-1)?.content ?? '';
      out = { text: txt };
      break;
    }
    case 'translation': {
      const g = { max_new_tokens: 400 };
      if (inp.src) g.src_lang = inp.src;
      if (inp.tgt) g.tgt_lang = inp.tgt;
      out = { text: firstText(await cur(inp.text, g)) }; break;
    }
    case 'summarization':
    case 'text2text-generation':
      out = { text: firstText(await cur(inp.text, { max_new_tokens: 300 })) }; break;
    case 'text-classification':
      out = { labels: await cur(inp.text, { top_k: 5 }) }; break;
    case 'zero-shot-classification': {
      const o = await cur(inp.text, inp.labels);
      out = { labels: o.labels.map((l, i) => ({ label: l, score: o.scores[i] })) }; break;
    }
    case 'question-answering': {
      let o = await cur(inp.question, inp.context);
      if (Array.isArray(o)) o = o[0];
      out = { text: o?.answer || '(pas de réponse trouvée)', score: o?.score }; break;
    }
    case 'fill-mask': {
      const m = cur.tokenizer.mask_token;
      const text = inp.text.replace(/\[MASK\]|<mask>|___/g, m);
      if (!text.includes(m)) throw new Error('Écrivez ___ à la place du mot manquant');
      const o = await cur(text, { top_k: 5 });
      out = { labels: o.map(x => ({ label: x.token_str.trim(), score: x.score, extra: x.sequence })) }; break;
    }
    case 'token-classification':
      out = { entities: (await cur(inp.text)).map(e => ({ entity: e.entity, word: e.word, score: e.score })) }; break;
    case 'feature-extraction': {
      const t = await cur([inp.a, inp.b], { pooling: 'mean', normalize: true });
      const [x, y] = t.tolist();
      let s = 0; for (let i = 0; i < x.length; i++) s += x[i] * y[i];
      out = { similarity: s, dims: x.length }; break;
    }
    case 'image-classification':
      out = { labels: await cur(inp.url, { top_k: 5 }) }; break;
    case 'zero-shot-image-classification':
      out = { labels: await cur(inp.url, inp.labels) }; break;
    case 'object-detection':
      out = { boxes: await cur(inp.url, { threshold: inp.threshold ?? 0.5, percentage: false }) }; break;
    case 'zero-shot-object-detection':
      out = { boxes: await cur(inp.url, inp.labels, { threshold: inp.threshold ?? 0.1, percentage: false }) }; break;
    case 'image-segmentation':
    case 'background-removal': {
      let o = await cur(inp.url);
      if (!Array.isArray(o)) o = [o];
      out = { segments: o.map(s => s.mask ? { label: s.label, score: s.score, mask: raw(s.mask) } : { label: 'premier plan', cutout: raw(s) }) };
      break;
    }
    case 'depth-estimation': {
      let o = await cur(inp.url);
      if (Array.isArray(o)) o = o[0];
      out = { image: raw(o.depth) }; break;
    }
    case 'image-to-text':
      out = { text: firstText(await cur(inp.url, { max_new_tokens: 80 })) }; break;
    case 'automatic-speech-recognition': {
      const g = { chunk_length_s: 30, stride_length_s: 5 };
      if (inp.whisper) { g.task = 'transcribe'; if (inp.lang) g.language = inp.lang; }
      const o = await cur(inp.audio, g);
      out = { text: (Array.isArray(o) ? o[0] : o).text.trim() }; break;
    }
    case 'audio-classification':
      out = { labels: await cur(inp.audio, { top_k: 5 }) }; break;
    case 'text-to-speech':
    case 'text-to-audio': {
      const o = await cur(inp.text);
      out = { audio: o.audio, sr: o.sampling_rate }; break;
    }
    default:
      throw new Error('Catégorie non prise en charge : ' + task);
  }
  return out;
}

async function run({ id, task, inp }) {
  const out = await exec(id, task, inp, t => post({ type: 'token', id, text: t }));
  post({ type: 'result', id, out }, out?.audio?.buffer ? [out.audio.buffer] : []);
}

// Banc d'essai : 1 passage de chauffe puis N passages chronométrés
async function bench({ id, task, inp, runs = 3 }) {
  const clone = () => inp.audio ? { ...inp, audio: inp.audio.slice() } : inp;
  const t0 = performance.now();
  let out = await exec(id, task, clone());
  const warm = performance.now() - t0;
  post({ type: 'progress', id, loaded: 1, total: runs + 1 });
  const times = []; let tokens = 0, audioSec = 0;
  for (let i = 0; i < runs; i++) {
    const s = performance.now();
    out = await exec(id, task, clone());
    times.push(performance.now() - s);
    if (out?.text != null && task === 'text-generation') tokens += cur.tokenizer.encode(out.text).length;
    if (out?.audio) audioSec += out.audio.length / out.sr;
    post({ type: 'progress', id, loaded: i + 2, total: runs + 1 });
  }
  times.sort((a, b) => a - b);
  const avg = times.reduce((a, b) => a + b, 0) / times.length;
  const totalS = times.reduce((a, b) => a + b, 0) / 1000;
  post({ type: 'result', id, out: { warm, avg, min: times[0], max: times.at(-1), runs, tps: tokens ? tokens / totalS : null, audioOut: audioSec ? audioSec / totalS : null, device: cur._dev } });
}

self.onmessage = async e => {
  const m = e.data;
  try {
    if (m.type === 'load') await load(m);
    else if (m.type === 'run') await run(m);
    else if (m.type === 'bench') await bench(m);
    else if (m.type === 'stop') stopper.interrupt();
    else if (m.type === 'unload') {
      if (cur && (!m.model || curKey?.startsWith(m.model + '|'))) { try { await cur.dispose(); } catch {} cur = null; curKey = null; }
      post({ type: 'result', id: m.id, out: true });
    }
  } catch (err) {
    post({ type: 'error', id: m.id, error: String(err?.message || err) });
  }
};
