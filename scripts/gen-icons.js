#!/usr/bin/env node
// gen-icons.js - draw PRE's app icon and write it in every format the launchers need.
//
//   node scripts/gen-icons.js            write the files (see OUT below)
//   node scripts/gen-icons.js --preview <dir>   also save large previews of each variant
//
// The picture is drawn here (a dark rounded tile with the PRE wordmark in the
// GUI's own heading font and brand gradient) and rendered by a Chrome-family
// browser through puppeteer-core, so the result does not depend on the fonts
// of the machine that later shows it. Sizes of 32 px and below show a single
// "P": three letters do not survive at that size.
//
// There are two pictures: the app (the wordmark) and the terminal chat (the
// wordmark over a prompt), so the two icons can be told apart side by side.
//
// Output (all committed, so no installer needs a drawing tool):
//   web/public/icons/pre-<size>.png            16 24 32 48 64 128 192 256 512   (Linux, the web page, the manifest)
//   web/public/icons/pre-terminal-<size>.png   16 24 32 48 64 128 256
//   web/public/icons/pre.ico, pre-terminal.ico 16 20 24 32 40 48 64 256          (Windows shortcuts)
//   engine/PRE Desktop.app/Contents/Resources/AppIcon.icns                       (macOS; only written on macOS)
//   web/launchers/macos/PRE Terminal.app/Contents/Resources/AppIcon.icns
//
// Needs: web/node_modules (puppeteer-core) and Chrome, Edge, Brave or Chromium.
// PRE_CHROME points at a browser in an unusual place.

'use strict';

const fs = require('fs');
const os = require('os');
const path = require('path');
const zlib = require('zlib');
const { execFileSync } = require('child_process');

const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'web', 'public', 'icons');
const FONT = path.join(ROOT, 'web', 'public', 'fonts', 'calendas_plus_bold.woff2');
const ICNS = path.join(ROOT, 'engine', 'PRE Desktop.app', 'Contents', 'Resources', 'AppIcon.icns');
const ICNS_TERMINAL = path.join(ROOT, 'web', 'launchers', 'macos', 'PRE Terminal.app', 'Contents', 'Resources', 'AppIcon.icns');

const PNG_SIZES = [16, 24, 32, 48, 64, 128, 192, 256, 512];
const PNG_SIZES_TERMINAL = [16, 24, 32, 48, 64, 128, 256];
const ICO_SIZES = [16, 20, 24, 32, 40, 48, 64, 256];
const ICNS_SIZES = [16, 32, 128, 256, 512]; // each also at @2x, except the largest (a 1024 px picture triples the file)
const SMALL = 32; // at or below this, the mark is a single letter

// ── The picture ──────────────────────────────────────────────────────────────

/**
 * The page that draws one icon. `variant` is 'plain' (the tile fills the
 * square: Windows, Linux, the web) or 'mac' (the tile sits inside the margin
 * macOS icons keep, with their soft shadow).
 */
function pageHtml(size, variant, mark = 'app') {
  const s = size;
  const mac = variant === 'mac';
  const terminal = mark === 'terminal';
  const inset = mac ? s * (100 / 1024) : 0;
  const box = s - inset * 2;
  const radius = mac ? s * (185 / 1024) : s * 0.225;
  const small = box <= SMALL;
  const fontSize = small ? box * 0.74 : box * (terminal ? 0.27 : 0.345);
  const spacing = small ? 0 : box * (terminal ? 0.032 : 0.04);
  // The terminal picture: a prompt alone when small, the wordmark over a prompt otherwise
  const promptOnly = terminal && box <= 64;
  const promptSize = promptOnly ? box * 0.5 : box * 0.25;
  const prompt = `<div id="prompt"><span>&gt;</span><b>_</b></div>`;
  const body = terminal
    ? (promptOnly ? prompt : `<div id="mark">PRE</div>${prompt}`)
    : `<div id="mark">${small ? 'P' : 'PRE'}</div>`;
  const stroke = box >= 64 ? Math.max(1, box / 256) : 0;
  const shadow = mac && s >= 64 ? `box-shadow: 0 ${s * 0.012}px ${s * 0.03}px rgba(0,0,0,0.35);` : '';
  return `<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    @font-face { font-family: 'Calendas Plus'; font-weight: 700; src: url('file://${FONT.replace(/'/g, "\\'")}') format('woff2'); }
    html, body { margin: 0; padding: 0; background: transparent; width: ${s}px; height: ${s}px; overflow: hidden; }
    #tile {
      position: absolute; left: ${inset}px; top: ${inset}px; width: ${box}px; height: ${box}px;
      border-radius: ${radius}px; box-sizing: border-box;
      background: linear-gradient(145deg, #1d2331 0%, #12151c 55%, #0b0d10 100%);
      ${stroke ? `border: ${stroke}px solid rgba(255,255,255,0.09);` : ''}
      ${shadow}
      display: flex; flex-direction: column; align-items: center; justify-content: center;
    }
    #prompt {
      font-family: 'SF Mono', Menlo, Consolas, 'DejaVu Sans Mono', monospace; font-weight: 700;
      font-size: ${promptSize}px; line-height: 1; letter-spacing: ${promptSize * 0.04}px;
      color: #aab4c3; margin-top: ${promptOnly ? -box * 0.04 : box * 0.035}px;
      -webkit-font-smoothing: antialiased;
    }
    #prompt b { color: #6cb4ee; font-weight: 700; }
    #mark {
      font-family: 'Calendas Plus', Georgia, 'Times New Roman', serif; font-weight: 700;
      font-size: ${fontSize}px; line-height: 1; letter-spacing: ${spacing}px; padding-left: ${spacing}px;
      background: linear-gradient(135deg, #6cb4ee 0%, #a78bfa 100%);
      -webkit-background-clip: text; background-clip: text; color: transparent;
      -webkit-font-smoothing: antialiased;
      transform: translateY(${small ? -box * 0.03 : -box * 0.012}px);
    }
  </style></head><body><div id="tile">${body}</div></body></html>`;
}

// ── Browser ──────────────────────────────────────────────────────────────────

function findChrome() {
  const candidates = [
    process.env.PRE_CHROME,
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
    '/Applications/Brave Browser.app/Contents/MacOS/Brave Browser',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
    '/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser', '/usr/bin/microsoft-edge', '/usr/bin/brave-browser',
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  ].filter(Boolean);
  return candidates.find((p) => fs.existsSync(p)) || null;
}

// ── PNG (reading back what the browser drew) ─────────────────────────────────

/** Decode an 8-bit RGB or RGBA, non-interlaced PNG to { width, height, rgba }. */
function decodePng(buf) {
  if (buf.readUInt32BE(0) !== 0x89504e47) throw new Error('not a PNG');
  let pos = 8;
  let width = 0, height = 0, colorType = 0;
  const idat = [];
  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos);
    const type = buf.toString('ascii', pos + 4, pos + 8);
    const data = buf.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0); height = data.readUInt32BE(4);
      colorType = data[9];
      if (data[8] !== 8 || (colorType !== 6 && colorType !== 2) || data[12] !== 0) {
        throw new Error(`unsupported PNG (depth ${data[8]}, colour type ${colorType}, interlace ${data[12]})`);
      }
    } else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
    pos += 12 + len;
  }
  const bpp = colorType === 6 ? 4 : 3;
  const raw = zlib.inflateSync(Buffer.concat(idat));
  const stride = width * bpp;
  const out = Buffer.alloc(width * height * 4);
  let prev = Buffer.alloc(stride);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const line = Buffer.from(raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1)));
    for (let i = 0; i < stride; i++) {
      const a = i >= bpp ? line[i - bpp] : 0;
      const b = prev[i];
      const c = i >= bpp ? prev[i - bpp] : 0;
      let add = 0;
      if (filter === 1) add = a;
      else if (filter === 2) add = b;
      else if (filter === 3) add = (a + b) >> 1;
      else if (filter === 4) {
        const p = a + b - c;
        const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
        add = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      }
      line[i] = (line[i] + add) & 0xff;
    }
    for (let x = 0; x < width; x++) {
      out[(y * width + x) * 4] = line[x * bpp];
      out[(y * width + x) * 4 + 1] = line[x * bpp + 1];
      out[(y * width + x) * 4 + 2] = line[x * bpp + 2];
      out[(y * width + x) * 4 + 3] = bpp === 4 ? line[x * bpp + 3] : 255;
    }
    prev = line;
  }
  return { width, height, rgba: out };
}

// ── ICO ──────────────────────────────────────────────────────────────────────

/** One icon image as Windows stores small sizes: a 32-bit bitmap plus its 1-bit mask. */
function icoBitmap({ width, height, rgba }) {
  const header = Buffer.alloc(40);
  header.writeUInt32LE(40, 0);
  header.writeInt32LE(width, 4);
  header.writeInt32LE(height * 2, 8); // colour rows + mask rows
  header.writeUInt16LE(1, 12);
  header.writeUInt16LE(32, 14);
  header.writeUInt32LE(0, 16);
  header.writeUInt32LE(width * height * 4, 20);
  const pixels = Buffer.alloc(width * height * 4);
  const maskStride = Math.ceil(width / 32) * 4;
  const mask = Buffer.alloc(maskStride * height);
  for (let y = 0; y < height; y++) {
    const src = (height - 1 - y) * width * 4; // rows are stored bottom-up
    for (let x = 0; x < width; x++) {
      const r = rgba[src + x * 4], g = rgba[src + x * 4 + 1], b = rgba[src + x * 4 + 2], a = rgba[src + x * 4 + 3];
      const d = (y * width + x) * 4;
      pixels[d] = b; pixels[d + 1] = g; pixels[d + 2] = r; pixels[d + 3] = a;
      if (a === 0) mask[y * maskStride + (x >> 3)] |= 0x80 >> (x & 7);
    }
  }
  return Buffer.concat([header, pixels, mask]);
}

/** Build an .ico from [{ size, png }]: bitmaps below 256 px, PNG at 256 (the layout every Windows reads). */
function buildIco(images) {
  const entries = images.map(({ size, png }) => ({ size, data: size >= 256 ? png : icoBitmap(decodePng(png)) }));
  const dir = Buffer.alloc(6 + entries.length * 16);
  dir.writeUInt16LE(0, 0); dir.writeUInt16LE(1, 2); dir.writeUInt16LE(entries.length, 4);
  let offset = dir.length;
  entries.forEach((e, i) => {
    const at = 6 + i * 16;
    dir[at] = e.size >= 256 ? 0 : e.size;
    dir[at + 1] = e.size >= 256 ? 0 : e.size;
    dir[at + 2] = 0; dir[at + 3] = 0;
    dir.writeUInt16LE(1, at + 4);
    dir.writeUInt16LE(32, at + 6);
    dir.writeUInt32LE(e.data.length, at + 8);
    dir.writeUInt32LE(offset, at + 12);
    offset += e.data.length;
  });
  return Buffer.concat([dir, ...entries.map((e) => e.data)]);
}

// ── Main ─────────────────────────────────────────────────────────────────────

async function main() {
  const previewAt = process.argv.indexOf('--preview');
  const previewDir = previewAt > -1 ? process.argv[previewAt + 1] : null;

  const chrome = findChrome();
  if (!chrome) throw new Error('No Chrome, Edge, Brave or Chromium found. Set PRE_CHROME to one.');
  const puppeteer = require(path.join(ROOT, 'web', 'node_modules', 'puppeteer-core'));
  const browser = await puppeteer.launch({ executablePath: chrome, headless: 'new', args: ['--no-first-run', '--allow-file-access-from-files'] });

  const render = async (size, variant, mark = 'app') => {
    const page = await browser.newPage();
    await page.setViewport({ width: size, height: size, deviceScaleFactor: 1 });
    const file = path.join(os.tmpdir(), `pre-icon-${process.pid}-${variant}-${mark}-${size}.html`);
    fs.writeFileSync(file, pageHtml(size, variant, mark));
    try {
      await page.goto('file://' + file, { waitUntil: 'load' });
      // Ask for the font by name: a picture without the wordmark would not load it on its own
      const loaded = await page.evaluate(async () => {
        await document.fonts.load("700 20px 'Calendas Plus'");
        await document.fonts.ready;
        return document.fonts.check("700 20px 'Calendas Plus'");
      });
      if (!loaded) throw new Error('the heading font did not load: ' + FONT);
      return Buffer.from(await page.screenshot({ type: 'png', omitBackground: true }));
    } finally {
      await page.close();
      fs.rmSync(file, { force: true });
    }
  };

  try {
    fs.mkdirSync(OUT, { recursive: true });

    const pictures = [
      { mark: 'app', name: 'pre', sizes: PNG_SIZES, icns: ICNS },
      { mark: 'terminal', name: 'pre-terminal', sizes: PNG_SIZES_TERMINAL, icns: ICNS_TERMINAL },
    ];
    for (const pic of pictures) {
      for (const size of pic.sizes) {
        fs.writeFileSync(path.join(OUT, `${pic.name}-${size}.png`), await render(size, 'plain', pic.mark));
      }
      console.log(`PNG  ${pic.sizes.join(' ')}  -> ${path.relative(ROOT, OUT)}/${pic.name}-<size>.png`);

      const icoImages = [];
      for (const size of ICO_SIZES) icoImages.push({ size, png: await render(size, 'plain', pic.mark) });
      fs.writeFileSync(path.join(OUT, `${pic.name}.ico`), buildIco(icoImages));
      console.log(`ICO  ${ICO_SIZES.join(' ')}  -> ${path.relative(ROOT, path.join(OUT, pic.name + '.ico'))}`);

      if (process.platform === 'darwin') {
        const set = fs.mkdtempSync(path.join(os.tmpdir(), 'pre-iconset-')) + '/AppIcon.iconset';
        fs.mkdirSync(set);
        for (const size of ICNS_SIZES) {
          fs.writeFileSync(path.join(set, `icon_${size}x${size}.png`), await render(size, 'mac', pic.mark));
          if (size < 512) fs.writeFileSync(path.join(set, `icon_${size}x${size}@2x.png`), await render(size * 2, 'mac', pic.mark));
        }
        fs.mkdirSync(path.dirname(pic.icns), { recursive: true });
        execFileSync('iconutil', ['-c', 'icns', set, '-o', pic.icns]);
        fs.rmSync(path.dirname(set), { recursive: true, force: true });
        console.log(`ICNS ${ICNS_SIZES.join(' ')} -> ${path.relative(ROOT, pic.icns)}`);
      } else {
        console.log('ICNS skipped: iconutil is a macOS tool. Run this on a Mac to refresh the macOS icons.');
      }
    }

    if (previewDir) {
      fs.mkdirSync(previewDir, { recursive: true });
      for (const mark of ['app', 'terminal']) {
        fs.writeFileSync(path.join(previewDir, `${mark}-plain-512.png`), await render(512, 'plain', mark));
        fs.writeFileSync(path.join(previewDir, `${mark}-mac-512.png`), await render(512, 'mac', mark));
        for (const size of [16, 24, 32, 48, 64]) fs.writeFileSync(path.join(previewDir, `${mark}-plain-${size}.png`), await render(size, 'plain', mark));
      }
      console.log(`previews -> ${previewDir}`);
    }
  } finally {
    await browser.close();
  }
}

if (require.main === module) {
  main().catch((err) => { console.error('gen-icons: ' + err.message); process.exit(1); });
}

module.exports = { buildIco, decodePng, icoBitmap, pageHtml, PNG_SIZES, ICO_SIZES };
