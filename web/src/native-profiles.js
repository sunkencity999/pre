'use strict';
// Device-local, crash-recoverable leases. Store exact readings, never a command,
// window title, display path, or model-supplied restoration instructions.
const fs = require('node:fs'), path = require('node:path'), crypto = require('node:crypto');
const profiles = {night:18,focus:55,battery:32,presentation:80};
const check = ok=>{if(!ok)throw Error('Profile unavailable or changed');};
const hash = value=>crypto.createHash('sha256').update(JSON.stringify(value)).digest('hex');
const locks = new Set();
function journal(home){
  const dir=path.join(home,'.holon'),file=path.join(dir,'system-profile-v1.json');
  function trusted(stat){
    check(!stat.isSymbolicLink() && (!process.getuid || (stat.uid===process.getuid() && !(stat.mode&0o022))));
  }
  function load(){
    try{
      trusted(fs.lstatSync(dir));
      const stat=fs.lstatSync(file);trusted(stat);check(stat.isFile()&&stat.size<=8192);
      const j=JSON.parse(fs.readFileSync(file,'utf8'));
      check(j.version===1 && Array.isArray(j.rows) && j.rows.length<=2 && Object.hasOwn(profiles,j.name)
        && Number.isSafeInteger(j.until) && typeof j.id==='string');
      for(const r of j.rows)check(['brightness','mute'].includes(r.key)&&typeof r.device==='string'&&
        (r.key==='brightness'? [r.before,r.after].every(v=>Number.isFinite(v)&&v>=0&&v<=2147483647):r.before===false&&r.after===true));
      return j;
    }catch(e){if(e.code==='ENOENT')return null;throw e;}
  }
  function save(j){
    if(!j){fs.unlinkSync(file);return;}
    fs.mkdirSync(dir,{recursive:true,mode:0o700});trusted(fs.lstatSync(dir));
    const tmp=file+'.'+crypto.randomUUID();
    fs.writeFileSync(tmp,JSON.stringify(j),{flag:'wx',mode:0o600});
    fs.renameSync(tmp,file);
  }
  return {file,load,save};
}
function manager({home,now=Date.now,storage=journal(home),channels,epoch=()=>true}){
  const status=()=>{
    const j=storage.load();
    if(j?.start)return {name:j.name,until:j.until,start:j.start,quiet:false,state:j.skipped?'skipped':'scheduled',controls:[]};
    return j?{name:j.name,until:j.until,state:j.until<=now()?'restore_due':'active',
      quiet:j.until>now()&&j.name!=='battery',controls:j.rows.map(r=>r.key)}:{state:'idle'};
  };
  async function observe(key,signal){
    signal?.throwIfAborted();
    const c=channels()[key];check(c);
    const reading=await c.read(signal);
    check(reading&&reading.id!=null);
    return {c,reading,device:hash(reading.id)};
  }
  async function inspect(j,signal){
    const out=[];
    for(const r of j.rows) {
      try{
        const {reading,device}=await observe(r.key,signal);
        const state=device!==r.device?'disconnected':reading.raw===r.before?'original':reading.raw===r.after?'restore':'override';
        out.push({key:r.key,state,raw:reading.raw});
      }catch{out.push({key:r.key,state:'unavailable'});}
    }
    return out;
  }
  // Save the remaining rows after every verified step. Interrupted writes are
  // compared with both values on the next run. Never guess at another device.
  async function restore(j,signal){
    const restored=[],kept=[],pending=[];
    for(const row of [...j.rows].reverse()){
      signal?.throwIfAborted();
      try{
        const {c,device,reading}=await observe(row.key,signal);
        check(device===row.device);
        if(reading.raw===row.after){
          signal?.throwIfAborted();
          await c.write(reading,row.before,signal);
          const again=await observe(row.key,signal);
          check(again.device===row.device&&again.reading.raw===row.before);
          restored.push(row.key);
        }else if(reading.raw!==row.before)kept.push(row.key);
      }catch{pending.push(row.key);continue;}
      j.rows=j.rows.filter(r=>r!==row);
      storage.save(j);
    }
    if(!pending.length)storage.save(null);
    return {restored,kept,pending};
  }
  async function run(a,signal,expected,automatic=false){
    const {action,name,minutes,delay=0}=a;
    if(action==='profile_status'){check(Object.keys(a).length===1);return {state:'verified',action,value:status()};}
    check(!locks.has(storage.file));
    locks.add(storage.file);
    try{
      const old=storage.load();
      const scheduled=action==='apply_profile'&&automatic;
      let summary,plan,rows=[],skipped=[];
      if(action==='apply_profile'){
        check((scheduled?old?.start&&old.plan===expected:!old)&&Object.keys(a).every(k=>['action','name','minutes','delay'].includes(k))
          &&Number.isInteger(delay)&&delay>=0&&delay<=1440&&Object.hasOwn(profiles,name)&&typeof name==='string'
          &&Number.isInteger(minutes)&&minutes>=1&&minutes<=1440);
        for(const key of name==='night'?['brightness','mute']:['brightness']){
          try{
            const {c,reading,device}=await observe(key,signal);
            const target=c.target(reading,profiles[name]);
            if(target!==reading.raw)rows.push({key,device,before:reading.raw,after:target,
              label:c.describe(reading,target)});
          }catch{skipped.push(key);}
        }
        if(!scheduled)check(name!=='battery'||rows.length);
        summary=(delay?'Start once in '+delay+' min if unchanged · ':'')+name+' · '+minutes+' min · '+[...rows.map(r=>r.label),...(name==='battery'?[]:['quiet Holon alerts'])].join(', ')+
          (skipped.length?' · unavailable: '+skipped.join(', '):'')+' · restore unchanged settings on expiry';
        plan=hash([action,name,minutes,delay,rows,skipped,epoch()]);
      }else{
        check(old&&Object.keys(a).length===1&&['restore_profile','dismiss_profile'].includes(action));
        if(automatic)check(old.until<=now()&&action==='restore_profile');
        const observed=await inspect(old,signal);
        summary=old.start?'Clear '+old.name+' schedule. No settings will change.':action==='dismiss_profile'?'End '+old.name+' and discard its restore record. Keep all current settings.':
          'End '+old.name+' · '+observed.map((o,i)=>o.state==='restore'?old.rows[i].label.split(' → ').reverse().join(' → '):o.key+' '+o.state).join(', ')+' · keep manual adjustments';
        plan=hash([action,old,observed]);
      }
      signal?.throwIfAborted();
      if(expected===undefined&&!automatic)return {state:'review',action,summary,plan};
      if(scheduled&&(expected!==plan||old.until<=now()||now()-old.start>300000)){
        storage.save({...old,skipped:true});return {state:'skipped',action};
      }
      check(automatic||expected===plan);
      if(action==='dismiss_profile'||(old?.start&&!scheduled)){storage.save(null);return {state:'verified',action,value:status()};}
      if(old&&!scheduled){
        const pending={...old,until:Math.min(old.until,now()),review:true};
        storage.save(pending);
        const result=await restore(pending,signal);
        return {state:result.pending.length?'uncertain':'verified',action,...result,value:status()};
      }
      const start=now()+delay*60000;
      const j={version:1,id:crypto.randomUUID(),name,until:scheduled?old.until:start+minutes*60000,rows:[]};
      if(delay&&!scheduled){
        storage.save({...j,start,plan,minutes,delay});
        return {state:'verified',action,value:status(),skipped};
      }
      storage.save(j);
      try{
        for(const row of rows){
          const {c,reading,device}=await observe(row.key,signal);
          check(device===row.device&&reading.raw===row.before);
          signal?.throwIfAborted();
          j.rows.push(row);storage.save(j);
          await c.write(reading,row.after,signal);
          const after=await observe(row.key,signal);
          check(after.device===row.device&&after.reading.raw===row.after);
        }
        signal?.throwIfAborted();
        return {state:'verified',action,value:status(),skipped};
      }catch{
        j.until=now();j.review=true;storage.save(j);
        if(!signal?.aborted)await restore(j,signal);
        return {state:'uncertain',action,value:status()};
      }
    }finally{locks.delete(storage.file);}
  }
  return {status,run,async due(signal){
    const j=storage.load();
    if(!j||locks.has(storage.file)||j.review||j.skipped)return;
    if(j.start){
      if(j.start<=now())return run({action:'apply_profile',name:j.name,minutes:j.minutes,delay:j.delay},signal,j.plan,true);
    }else if(j.until<=now())return run({action:'restore_profile'},signal,undefined,true);
  }};
}
module.exports={profiles,manager};
