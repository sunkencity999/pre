'use strict';
const path=require('node:path'),os=require('node:os'),fs=require('node:fs'),crypto=require('node:crypto');
const {nearest}=require('./native-display');
const plans={balanced:'381b4222-f694-41f0-9685-ff5bb260df2e','power-saver':'a1841308-3541-4fab-bc81-f71556f20b4a',performance:'8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c'};
const areas=['audio','network','power','focus','workspace','storage','peripherals','apps'];
const changes=['apply_profile','restore_profile','dismiss_profile','open_panel','media_key','set_output','set_power_mode','layout_window','restart_service'];
const operations=['profile_status','system_status',...changes];
const check=ok=>{if(!ok)throw Error('Unavailable system control');};
const clean=s=>String(s).replace(/[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]/g,' ').trim().slice(0,100);
const macPanels=['Sound-Settings.extension','Network-Settings.extension','Battery-Settings.extension','Focus-Settings.extension','Displays-Settings.extension','General-Settings.extension?Storage','Print-Scan-Settings.extension','LoginItems-Settings.extension'];
const winPanels=['sound','network-status','powersleep','quiethours','display','storagesense','printers','appsfeatures'];
const gnomePanels=['sound','network','power','notifications','display','system','printers','applications'];
function system({platform,find,exec,exists,home,ps,sys,controls,display,profiles,allowed}){
  const win=platform==='win32',mac=platform==='darwin',linux=platform==='linux';
  const pactl=linux&&find('pactl'),switcher=mac&&find('SwitchAudioSource');
  const file=path.join(__dirname,'system-info.ps1'),script=win&&exists(ps)&&exists(file);
  const info=(name,s)=>exec(ps,['-NoProfile','-NonInteractive','-File',file,'-Area',name],s);
  const run=(name,args,s)=>{const bin=find(name);check(bin);return exec(bin,args,s);};
  const panel=mac?find('open'):win?path.win32.join(sys,'..','explorer.exe'):find('gnome-control-center');
  const media=mac?find('osascript'):win?script:find('playerctl');
  const power=win?path.win32.join(sys,'powercfg.exe'):linux&&find('powerprofilesctl');
  const windows=require('./native-workspace').workspace({platform,ps,find,exists,exec});
  const actions=['system_status','profile_status','apply_profile','restore_profile','dismiss_profile'];
  if(windows.enabled)actions.push('layout_window');
  const services=Object.keys(allowed).filter(k=>/^restart\.[a-zA-Z0-9][a-zA-Z0-9_.-]*$/.test(k));
  if(services.length&&controls.service_status)actions.push('restart_service');
  if(panel&&exists(panel))actions.push('open_panel');
  if(media)actions.push('media_key');
  if(switcher||pactl)actions.push('set_output');
  if(power&&exists(power))actions.push('set_power_mode');

  async function outputs(s){
    if(switcher)return {current:await exec(switcher,['-c','-t','output'],s),names:(await exec(switcher,['-a','-t','output'],s)).split('\n')};
    if(pactl)return {current:await exec(pactl,['get-default-sink'],s),names:(await exec(pactl,['list','short','sinks'],s)).split('\n').map(x=>x.split('\t')[1]).filter(Boolean)};
    if(mac){
      const cards=JSON.parse(await run('system_profiler',['SPAudioDataType','-json'],s)).SPAudioDataType.flatMap(x=>x._items||[]);
      return {current:cards.find(x=>x.coreaudio_default_audio_output_device)?._name,names:cards.filter(x=>x.coreaudio_device_output).map(x=>x._name)};
    }
    if(script){
      const current=await exec(ps,['-NoProfile','-NonInteractive','-File',path.join(__dirname,'volume.ps1'),'-Identity'],s);
      return {current,names:[current]};
    }
    throw Error('Unknown audio output');
  }
  function channels(){
    const panel=display.brightness;
    const out={};
    if(panel)out.brightness={
      async read(s){
        const d=await panel.read({},s);
        check(d.writable&&Number.isFinite(d.raw)&&d.raw>0&&(!mac||d.raw>=0.01)&&(!d.levels||d.levels.includes(d.raw)));
        return {...d,id:[platform,d.id,d.max,d.levels]};
      },
      target(d,percent){
        const raw=mac?Math.fround(percent/100):d.max?Math.max(1,Math.round(d.max*percent/100)):nearest(d,percent);
        return percent===80?Math.max(d.raw,raw):Math.min(d.raw,raw);
      },
      describe(d,v){return 'Brightness '+d.value+'% → '+Math.round(v*100/(mac?1:d.max||100))+'%';},
      async write(d,v,s){
        check(v>0&&v<=(mac?1:d.max||100)&&(!mac||v>=0.01)&&(!d.levels||d.levels.includes(v)));
        await panel.write({raw:v,value:v},s,{...d,id:d.id[1]});
        if(!mac)await require('node:timers/promises').setTimeout(200,undefined,{signal:s||undefined});
      }
    };
    if(controls.set_mute)out.mute={
      async read(s){
        const {current,names}=await outputs(s);
        check(current&&names.filter(n=>n===current).length===1);
        return {id:[platform,current],raw:await controls.get_mute({},s)};
      },
      target:()=>true,describe:()=> 'Speakers on → muted',
      async write(d,v,s){
        check(typeof v==='boolean'&&(await outputs(s)).current===d.id[1]);
        await controls.set_mute({action:'set_mute',enabled:v},s);
      }
    };
    return out;
  }
  async function status(area,s){
    if(area==='focus')return {profile:profiles.status(),scope:'Holon Living Deck interruptions. OS focus is managed in Settings.'};
    if(area==='network'){
      const links=Object.entries(os.networkInterfaces()).filter(([,rows])=>rows?.some(x=>!x.internal)).map(([name])=>clean(name)).slice(0,24);
      const link=win&&script?JSON.parse(await info(area,s)):null;
      return {links,link,tunnelInterface:links.some(n=>/tailscale|utun|^tun|^wg/i.test(n)),
        detail:'Interfaces alone cannot verify VPN membership or model reachability. Check the configured model in Connections.'};
    }
    if(area==='storage'){
      const disk=fs.statfsSync(home);
      const folders={};
      for(const name of ['Downloads','Desktop','Documents','Movies','Pictures','Music']){
        // Only summarize the first level. No path argument, recursive crawl, links or file names.
        try{
          const dir=path.join(home,name);
          if(!fs.lstatSync(dir).isDirectory())continue;
          const handle=fs.opendirSync(dir);
          let bytes=0,count=0,seen=0;
          try{for(let e;(e=handle.readSync());){
            if(++seen>512)break;
            if(!e.isFile())continue;
            const st=fs.lstatSync(path.join(dir,e.name));if(st.isFile()){bytes+=st.size;count++;}
          }}finally{handle.closeSync();}
          folders[name]={bytes,count,partial:seen>512};
        }catch{}
      }
      return {freeBytes:disk.bavail*disk.bsize,totalBytes:disk.blocks*disk.bsize,folders,scope:'Top-level files only, up to 512 entries per folder'};
    }
    if(win){check(script);const data=JSON.parse(await info(area,s));return data??{available:false};}
    if(area==='audio'){
      const {current,names}=await outputs(s);
      return {current:clean(current),outputs:names.slice(0,24).map(clean),canSwitch:!!(switcher||pactl)};
    }
    if(area==='apps'){
      const text=await run('ps',mac?['-A','-o','rss=,ucomm=']:['-e','-o','rss=,comm='],s);
      const totals=new Map();
      for(const line of text.split('\n')){
        const match=line.trim().match(/^(\d+)\s+(.+)/);
        if(match){const app=clean(path.basename(match[2]));totals.set(app,(totals.get(app)||0)+Number(match[1]));}
      }
      return {topByRssKiB:[...totals].sort((a,b)=>b[1]-a[1]).slice(0,12)};
    }
    if(area==='workspace'){
      if(windows.enabled)return windows.list(s);
      return {monitors:(await run('xrandr',['--listmonitors'],s)).slice(0,1100)};
    }
    if(area==='power'){
      if(mac)return {battery:await run('pmset',['-g','batt'],s),thermal:await run('pmset',['-g','therm'],s).catch(()=>null)};
      const supplies=[];
      for(const key of fs.readdirSync('/sys/class/power_supply').slice(0,10)){
        const read=k=>{try{return clean(fs.readFileSync(path.join('/sys/class/power_supply',key,k),'utf8'));}catch{return null;}};
        supplies.push({type:read('type'),capacity:read('capacity'),charging:read('status'),online:read('online')});
      }
      const thermal=[];
      try{
        for(const zone of fs.readdirSync('/sys/class/thermal').filter(x=>/^thermal_zone\d+$/.test(x)).slice(0,8)){
          const raw=Number(fs.readFileSync('/sys/class/thermal/'+zone+'/temp','utf8'));
          if(Number.isFinite(raw))thermal.push(raw/1000);
        }
      }catch{}
      return {supplies,thermalC:thermal,mode:power?await exec(power,['get'],s):null};
    }
    const printers=await run('lpstat',['-p'],s).catch(()=>null);
    let usb=[];
    if(mac){
      const text=await run('ioreg',['-r','-c','IOUSBHostDevice','-d','1'],s).catch(()=>null);
      usb=(text||'').split('\n').filter(x=>x.includes('<class')).map(x=>clean(x.split('<class')[0])).slice(0,30);
    }else usb=(await run('lsusb',[],s).catch(()=>'' )).split('\n').filter(Boolean).slice(0,30).map(clean);
    return {printers:printers?.slice(0,1400)??null,usb:usb.length?usb:null};
  }
  async function perform(a,s,expected){
    const {action,name}=a;
    check(actions.includes(action));
    if(action.includes('profile'))return profiles.run(a,s,expected);
    if(action==='layout_window'){
      check(Object.keys(a).length===3&&['action','pid','name'].every(k=>Object.hasOwn(a,k)));
      const {before,target,apply}=await windows.prepare(a.pid,name,s);
      const plan=crypto.createHash('sha256').update(JSON.stringify([action,name,before.pid,before.name,before.handle,before.bounds,target])).digest('hex');
      if(expected===undefined)return {state:'review',action,plan,summary:'Arrange '+clean(before.name)+' ('+a.pid+') · '+name+' · '+target[2]+' × '+target[3]};
      check(plan===expected);s?.throwIfAborted();
      const bounds=await apply();
      return {state:bounds.join()===target.join()?'verified':'uncertain',action,previous:before.bounds,value:bounds};
    }
    check(Object.keys(a).length===2&&Object.hasOwn(a,'name')&&typeof name==='string');
    const index=areas.indexOf(name);
    let summary,apply,previous,verify;
    if(action==='system_status'){check(index>=0);return {state:'verified',action,area:name,value:await status(name,s)};}
    if(action==='restart_service'){
      // A service name can select only a locally enrolled, fixed restart recipe.
      // Starting the recipe is not evidence of a restart. Check the live process.
      const recipe='restart.'+name;
      check(services.includes(recipe));
      async function pid(){
        if(win){
          const out=await exec(ps,['-NoProfile','-NonInteractive','-Command',
            "(Get-CimInstance Win32_Service -Filter \"Name='"+name+"' AND State='Running'\").ProcessId"],s);
          return Number(out);
        }
        if(mac){
          const out=await run('launchctl',['print','gui/'+process.getuid()+'/'+name],s);
          return Number(out.match(/^\s*pid = (\d+)\s*$/m)?.[1]);
        }
        return Number(await run('systemctl',['--user','show',name,'--property=MainPID','--value'],s));
      }
      const previous=await pid();check(Number.isSafeInteger(previous)&&previous>0);
      const plan=crypto.createHash('sha256').update(JSON.stringify([action,recipe,allowed[recipe],previous])).digest('hex');
      if(expected===undefined)return {state:'review',action,plan,summary:'Run '+recipe+' once. Service '+name+' will be interrupted. Save open work.'};
      check(expected===plan);s?.throwIfAborted();
      await controls.run_recipe({name:recipe},s);
      for(let i=0;i<5;i++){
        await require('node:timers/promises').setTimeout(300,undefined,{signal:s||undefined});
        const current=await pid();
        if(Number.isSafeInteger(current)&&current>0&&current!==previous)return {state:'verified',action,name,value:'Running with a new process'};
      }
      return {state:'uncertain',action};
    }
    if(action==='open_panel'){
      check(index>=0);summary='Open '+name+' settings on this computer';
      const arg=mac?'x-apple.systempreferences:com.apple.'+macPanels[index]:win?'ms-settings:'+winPanels[index]:gnomePanels[index];
      apply=()=>exec(panel,[arg],s);
    }else if(action==='media_key'){
      check(['toggle','next','previous'].includes(name));
      summary='Send playback '+name+' to the current player';
      apply=()=>{
        if(win)return info(name,s);
        if(!mac)return exec(media,[name==='toggle'?'play-pause':name],s);
        const cmd={toggle:'playpause',next:'nextTrack',previous:'previousTrack'}[name];
        const js="ObjC.import('AppKit'); const players=['com.apple.Music','com.spotify.client'].filter(id=>$.NSRunningApplication.runningApplicationsWithBundleIdentifier(id).count);"+
          "if(players.length!==1)throw Error('Select one player');Application(players[0])."+cmd+"()";
        return exec(media,['-l','JavaScript','-e',js],s);
      };
    }else if(action==='set_output'){
      const list=await outputs(s);
      check(name&&name===clean(name)&&!name.startsWith('-')&&list.names.filter(n=>n===name).length===1&&list.current);
      previous=list.current;
      summary='Default audio output '+clean(previous)+' → '+name;
      apply=()=>switcher?exec(switcher,['-s',name,'-t','output'],s):exec(pactl,['set-default-sink',name],s);
      verify=async()=>(await outputs(s)).current;
    }else{
      check(action==='set_power_mode'&&['balanced','power-saver','performance'].includes(name));
      if(win){
        const listing=(await exec(power,['/list'],s)).toLowerCase();
        check(listing.includes(plans[name]));
        verify=async()=>{
          const text=await exec(power,['/getactivescheme'],s);
          const current=text.match(/[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}/i)?.[0]?.toLowerCase();
          check(current);
          return Object.keys(plans).find(k=>plans[k]===current)||current;
        };
      }else verify=()=>exec(power,['get'],s);
      previous=await verify();
      summary='Power profile '+clean(previous)+' → '+name;
      apply=()=>exec(power,win?['/setactive',plans[name]]:['set',name],s);
    }
    const plan=crypto.createHash('sha256').update(JSON.stringify([platform,action,name,previous])).digest('hex');
    if(expected===undefined)return {state:'review',action,summary,plan};
    check(expected===plan);s?.throwIfAborted();
    await apply();
    if(!verify)return {state:'handoff',action,name,detail:'Request sent. The effect was not verified.'};
    const value=await verify();return {state:value===name?'verified':'uncertain',action,value,previous};
  }
  return {actions,perform,channels};
}
module.exports={areas,changes,operations,system};
