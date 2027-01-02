'use strict';
// Only the host sees display identifiers. A review binds the selected panel, setting and
// stored level. The model never supplies a path, WMI instance, GSettings key or executable.
const path = require('node:path');
const fs = require('node:fs');
const check = ok => { if (!ok) throw Error('Display unavailable or changed'); };
const inRange = (n,max) => Number.isInteger(n) && n >= 0 && n <= max;
const displayNames = ['brightness','adaptive_brightness','auto_rotate','touch_sounds'];
const adaptiveGuid = 'fbd9aa66-9553-4097-ba44-ed6e9d65eab8';
function nearest(reading, value) {
  if (reading.levels) return reading.levels.reduce((a,b)=>Math.abs(a-value)<=Math.abs(b-value)?a:b);
  if (reading.max) return Math.round(Math.max(1,Math.round(value*reading.max/100))*100/reading.max);
  return value;
}
function displays({platform,exec,find,exists,ps,power,files=fs,desktop=process.env.XDG_CURRENT_DESKTOP||''}) {
  const result={};
  if (platform==='darwin') {
    const osa=find('osascript'), file=path.join(__dirname,'brightness.jxa');
    if (osa && exists(file)) {
      const run=(args,s)=>exec(osa,['-l','JavaScript',file,...args],s);
      result.brightness={
        async read(a,s) {
          const {id,raw,writable}=JSON.parse(await run([],s));
          check(typeof id==='string' && /^\d+$/.test(id) && Number.isFinite(raw) && raw>=0 && raw<=1);
          return {id,raw,value:Math.round(raw*100),writable:writable===true};
        },
        write:(a,s,prior)=>run([prior.id,String(prior.raw),String(a.raw??a.value/100)],s)
      };
    }
  }
  if (platform==='win32') {
    const file=path.join(__dirname,'brightness.ps1');
    if (exists(ps) && exists(file)) {
      const run=(args,s)=>exec(ps,['-NoProfile','-NonInteractive','-File',file,...args],s);
      result.brightness={
        async read(a,s) {
          const {id,raw,levels,writable}=JSON.parse(await run([],s));
          check(typeof id==='string' && /^[A-F0-9]{64}$/.test(id) && inRange(raw,100));
          check(Array.isArray(levels) && levels.length<=100 && levels.every(v=>inRange(v,100)&&v>0));
          return {id,raw,levels,value:raw,writable:writable===true&&levels.length>0};
        },
        write:(a,s,prior)=>run(['-Percent',String(nearest(prior,a.value)),'-Previous',String(prior.raw),'-Panel',prior.id],s)
      };
    }
    if (power && exists(power)) {
      const active=async s=>{
        const out=await exec(power,['/getactivescheme'],s);
        const id=out.match(/\b[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}\b/i)?.[0];
        check(id);return id.toLowerCase();
      };
      result.adaptive_brightness={
        async read(a,s) {
          const id=await active(s);
          const out=await exec(power,['/query',id,'SUB_VIDEO',adaptiveGuid],s);
          const values=Array.from(out.matchAll(/0x([\da-f]+)\s*$/gim),m=>parseInt(m[1],16));
          check(out.toLowerCase().includes(adaptiveGuid) && values.length>=2 && values.slice(-2).every(n=>inRange(n,1)));
          return {id,value:values.at(a.source==='ac'?-2:-1)===1,writable:true};
        },
        async write(a,s,prior) {
          await exec(power,[a.source==='ac'?'/setacvalueindex':'/setdcvalueindex',prior.id,'SUB_VIDEO',adaptiveGuid,a.enabled?'1':'0'],s);
          // Never deliberately switch the user back to an earlier plan.
          check(await active(s)===prior.id);
          await exec(power,['/setactive',prior.id],s);
        }
      };
    }
  }
  if (platform==='linux') {
    const gnome=/gnome|unity/i.test(desktop);
    const ctl=find('brightnessctl'), gsettings=gnome&&find('gsettings'), bus=gnome&&find('gdbus');
    const base='/sys/class/backlight';
    const gdbus=(method,args,s)=>exec(bus,['call','--session','--dest','org.gnome.SettingsDaemon.Power','--object-path',
      '/org/gnome/SettingsDaemon/Power','--method','org.freedesktop.DBus.Properties.'+method,
      'org.gnome.SettingsDaemon.Power.Screen','Brightness',...args],s);
    function panel() {
      if(!exists(base))return;
      const names=files.readdirSync(base);
      if(names.length!==1||!/^[a-z0-9][a-z0-9_.:-]*$/i.test(names[0]))return;
      const dir=path.join(base,names[0]);
      const number=key=>{
        const val=files.readFileSync(path.join(dir,key),'utf8').trim();
        check(/^\d+$/.test(val));return Number(val);
      };
      const max=number('max_brightness'),raw=number('brightness');
      check(max>0&&inRange(max,0x7fffffff)&&inRange(raw,max));
      const file=path.join(dir,'brightness');
      let direct=false;
      try{files.accessSync(file,fs.constants.W_OK);direct=true;}catch{}
      return {id:files.realpathSync(dir),name:names[0],file,raw,max,direct,value:Math.round(raw*100/max),writable:direct||!!ctl};
    }
    if (bus || exists(base)) result.brightness={
      async read(a,s) {
        const device=panel();
        if (device?.writable || !bus) {check(device);return device;}
        // GNOME can mediate backlight access even without a writable sysfs entry.
        try {
          const reply=await gdbus('Get',[],s);
          const raw=Number(reply.match(/<(\d+)>/)?.[1]);
          check(inRange(raw,100));return {id:'gnome',raw,value:raw,writable:true};
        } catch(e) {if(device)return device;throw e;}
      },
      async write(a,s,prior) {
        if(prior.id==='gnome')return gdbus('Set',['<'+a.value+'>'],s);
        const device=panel();
        check(device && device.id===prior.id && device.raw===prior.raw && device.max===prior.max);
        const level=a.raw??Math.max(1,Math.round(a.value*device.max/100));
        check(inRange(level,device.max)&&level>0);
        const raw=String(level);
        if (device.direct) files.writeFileSync(device.file,raw,{flag:'r+'});
        else {check(ctl);await exec(ctl,['--class=backlight','--device='+device.name,'set',raw],s);}
      }
    };
    if(gsettings) {
      const preference=(schema,key,inverted=false)=>({
        async read(a,s) {
          const value=await exec(gsettings,['get',schema,key],s);
          check(value==='true'||value==='false');
          const writable=(await exec(gsettings,['writable',schema,key],s))==='true';
          return {id:schema+'.'+key,value:(value==='true')!==inverted,writable};
        },
        write:(a,s)=>exec(gsettings,['set',schema,key,String(a.enabled!==inverted)],s)
      });
      result.adaptive_brightness=preference('org.gnome.settings-daemon.plugins.power','ambient-enabled');
      result.auto_rotate=preference('org.gnome.settings-daemon.peripherals.touchscreen','orientation-lock',true);
      result.touch_sounds=preference('org.gnome.desktop.sound','input-feedback-sounds');
    }
  }
  return result;
}
module.exports={displays,displayNames,nearest};
