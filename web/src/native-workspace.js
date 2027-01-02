'use strict';
const path=require('node:path');
const check=ok=>{if(!ok)throw Error('Select a single, movable application window');};
function workspace({platform,ps,find,exists,exec}){
  const mac=platform==='darwin',win=platform==='win32',linux=platform==='linux';
  const jxa=path.join(__dirname,'layout.jxa'),powershell=path.join(__dirname,'layout.ps1');
  const osa=mac&&find('osascript'),wm=linux&&find('wmctrl');
  const enabled=!!((osa&&exists(jxa))||(win&&exists(ps)&&exists(powershell))||wm);
  async function list(signal){
    if(mac)return JSON.parse(await exec(osa,['-l','JavaScript',jxa],signal));
    if(!wm)return;
    const lines=(await exec(wm,['-lpGx'],signal)).split('\n'),apps=[];
    for(const line of lines){
      const fields=line.trim().split(/\s+/);
      if(!/^0x[a-f\d]+$/i.test(fields[0])||!Number(fields[2])||fields[1]==='-1')continue;
      const name=fields[7]?.split('.').pop()?.slice(0,80);
      if(!name||/holon/i.test(name))continue;
      apps.push({handle:fields[0],name,pid:Number(fields[2]),bounds:fields.slice(3,7).map(Number)});
    }
    const info=await exec(wm,['-d'],signal);
    const area=info.split('\n').find(x=>/^\d+\s+\*/.test(x))?.match(/WA:\s*(-?\d+),(-?\d+)\s+(\d+)x(\d+)/);
    check(area);
    return {desktop:{x:+area[1],y:+area[2],w:+area[3],h:+area[4]},apps:apps.slice(0,48)};
  }
  async function inspect(pid,signal,from,to){
    check(Number.isSafeInteger(pid)&&pid>0&&pid<2147483648);
    if(mac)return JSON.parse(await exec(osa,['-l','JavaScript',jxa,String(pid),...(to?[...from.bounds,...to].map(String):[])],signal));
    if(win)return JSON.parse(await exec(ps,['-NoProfile','-NonInteractive','-File',powershell,'-ProcessId',String(pid),
      ...(to?['-From',from.bounds.join(','),'-To',to.join(',')]:[])],signal));
    if(to){
      await exec(wm,['-i','-r',from.handle,'-e','0,'+to.join(',')],signal);
      await require('node:timers/promises').setTimeout(190,undefined,{signal:signal||undefined});
    }
    const {apps,desktop}=await list(signal);
    const hits=apps.filter(a=>a.pid===pid);
    check(hits.length===1);
    return {...hits[0],desktop};
  }
  async function prepare(pid,name,signal){
    check(enabled&&['left','right','fill'].includes(name));
    const before=await inspect(pid,signal);
    const {x,y,w,h}=before.desktop;
    check(before.pid===pid&&before.name&&!/holon/i.test(before.name)&&before.bounds.length===4&&
      [...before.bounds,x,y,w,h].every(Number.isSafeInteger)&&w>0&&h>0);
    const half=Math.floor(w/2);
    const target=[x+(name==='right'?half:0),y,name==='fill'?w:half,h];
    return {before,target,async apply(){
      const live=await inspect(pid,signal);
      check(live.handle===before.handle&&live.name===before.name&&live.pid===before.pid&&
        live.bounds.join()===before.bounds.join()&&['x','y','w','h'].every(k=>live.desktop[k]===before.desktop[k]));
      const after=await inspect(pid,signal,before,target);
      check(before.handle===after.handle&&after.pid===pid&&before.name===after.name);
      return after.bounds;
    }};
  }
  return {enabled,list,prepare};
}
module.exports={workspace};
