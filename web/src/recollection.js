// Bounded evidence for a caller that has permission to review ONE session.
// Claims and links live in the caller's reversible overlay. Replaying this
// function cannot promote an old claim or mutate PRE's memory/graph.
const { createHash } = require('crypto');

function recollect(sessionId, now = Date.now()) {
  const fs = require('fs');
  const path = require('path');
  const { SESSIONS_DIR } = require('./constants');
  const { IS_WIN } = require('./platform');
  if (!/^[A-Za-z0-9_:.\-]{1,150}$/.test(sessionId)) throw Error('Invalid scope');
  const file = path.join(SESSIONS_DIR, (IS_WIN ? sessionId.replace(/:/g, '--') : sessionId) + '.jsonl');
  const entries = [];
  if (fs.existsSync(file) && fs.lstatSync(file).isFile()) {
    const fd = fs.openSync(file, 'r');
    try {
      const {size, mtimeMs} = fs.fstatSync(fd);
      if (mtimeMs >= now - 36*3600000) {
        const tail = Buffer.alloc(Math.min(size, 256*1024));
        const start = size-tail.length;
        const count = fs.readSync(fd, tail, 0, tail.length, start);
        let end = count;
        for (let i=0; i<48 && end>0; i++) {
          if (tail[end-1]===10) end--;
          if (!end) break;
          const pos = tail.lastIndexOf(10,end-1)+1;
          if (!pos && start) break;
          const line = tail.toString('utf8',pos,end);
          end = pos;
          let m;
          try { m=JSON.parse(line); } catch { continue; }
          if (m?.role !== 'user' || typeof m.content !== 'string' || m.tool_calls?.length) continue;
          const text = m.content.slice(0,640);
          const id = createHash('sha256').update(JSON.stringify([sessionId,start+pos,text])).digest('hex').slice(0,24);
          entries.unshift({id,text,turn:'byte '+(start+pos),at:Number.isFinite(m.ts)?m.ts:null});
        }
      }
    } finally { fs.closeSync(fd); }
  }
  const notes = require('./memory').getAllMemories().filter(m => m.scope === 'global')
    .sort((a,b) => b.mtimeMs - a.mtimeMs).slice(0, 36)
    .map(m => ({ name: m.name.slice(0, 80), text: m.body.slice(0, 320), at: m.mtimeMs,
      verified: m.verified || null }));
  const entities = require('./knowledge-graph').listEntities().slice(0, 120)
    .map(e => ({ name: String(e.name).slice(0, 80), id: String(e.id).slice(0, 80) }));
  return { entries: entries.slice(-16), notes, entities };
}
module.exports = { recollect };
