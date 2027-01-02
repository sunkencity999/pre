const {adapter}=require('../src/native-actions');
const {create,target}=require('../src/native-routing');
const fake={exists:()=>true,custom:()=>({}),desktop:''};
const change={action:'set_brightness',value:53};
const ctrl=()=>new AbortController().signal;
const routes=(host,ask='set display brightness to 53%')=>{
  const router=create({inventory:host.inventory,invoke:host.perform});
  return router.prepare(ask).then(()=>router);
};
function mac(){
  let raw=0.331, id='1';
  const writes=[];
  const exec=jest.fn(async(file,args)=>{
    expect(args.slice(0,2)).toEqual(['-l','JavaScript']);
    expect(args[2]).toMatch(/brightness\.jxa$/);
    if(args.length>3){
      expect(args.slice(3,5)).toEqual([id,String(raw)]);
      writes.push(args[5]);raw=Number(args[5]);
    }
    return JSON.stringify({raw,id,writable:true});
  });
  return {...adapter({...fake,platform:'darwin',exec}),exec,writes,replace:()=>{id='2';},adjust:()=>{raw+=.001;}};
}

test('brightness is direct, single-use, scoped and reviewed without exposing host details',async()=>{
  const host=mac();
  const normal=await routes(host,'Tell me about ocean tides');
  expect(host.exec).not.toHaveBeenCalled();
  expect(normal.summary().actions).not.toContain('set_brightness');
  const router=await routes(host);
  expect(router.summary().actions).toContain('set_brightness');
  expect(router.tools([{function:{name:'computer'}}]).map(t=>t.function.name)).toEqual(['native_action']);
  expect(await host.perform({action:'get_brightness'})).toEqual({action:'get_brightness',value:33,state:'verified',units:'percent',writable:true});
  const confirm=jest.fn(async review=>{
    expect(review.summary).toContain('33% → 53%');
    expect(host.writes).toHaveLength(0);return true;
  });
  const out=JSON.parse(await router.call(change,{signal:ctrl(),confirm}));
  expect(out).toMatchObject({state:'verified',value:53,previous:33,undo:{value:33}});
  expect(out).not.toHaveProperty('id');
  expect(await router.call(change,{signal:ctrl(),confirm})).toMatch(/already attempted/);
  expect(host.writes).toEqual(['0.53']);expect(confirm).toHaveBeenCalledTimes(1);
});

test('rejects stale target or sub-percent changes, malformed values, refusal, Stop and missing hardware',async()=>{
  const host=mac();
  for(const value of [0,-1,101,NaN,5.4,'50',true,undefined])
    await expect(host.perform({...change,value})).rejects.toThrow();
  for(const extra of [{name:'a'},{source:'battery'},{key:'anything'},{enabled:true}])
    await expect(host.perform({...change,...extra})).rejects.toThrow();
  expect(host.exec).not.toHaveBeenCalled();
  for(const move of [host.adjust,host.replace]){
    const review=await host.perform(change);
    move();
    await expect(host.perform(change,ctrl(),review.plan)).rejects.toThrow(/changed/);
  }
  const decline=await routes(host);
  expect(await decline.call(change,{confirm:async()=>false})).toMatch(/declined/);
  expect(decline.tools([{function:{name:'computer'}}])).toEqual([]);
  const stop=await routes(host),c=new AbortController();
  await stop.call(change,{signal:c.signal,confirm:async()=>{c.abort();return true;}});
  expect(host.writes).toEqual([]);
  host.exec.mockRejectedValue(Error('unavailable'));
  const offline=await routes(host);
  expect(offline.summary().actions).not.toContain('get_brightness');
  expect(offline.summary().actions).toContain('get_volume');
  expect(offline.tools([{function:{name:'computer'}}])[0].function.name).toBe('computer');
});

test('Windows reviews the actual WMI step and binds a unique panel without showing its ID',async()=>{
  let raw=20;
  const id='F'.repeat(64);
  const host=adapter({...fake,platform:'win32',exec:async(file,args)=>{
    if(!args.includes('-File'))throw Error('no powercfg');
    if(args.includes('-Percent')){
      expect(args.slice(-6)).toEqual(['-Percent','60','-Previous','20','-Panel',id]);raw=60;
    }
    return JSON.stringify({raw,id,writable:true,levels:[10,20,40,60,80,100]});
  }});
  const router=await routes(host);
  const confirm=jest.fn(async({summary})=>{
    expect(summary).toContain('20% → 60%');expect(summary).toContain('53%');
    expect(summary).not.toContain(id);return true;
  });
  expect(JSON.parse(await router.call(change,{signal:ctrl(),confirm}))).toMatchObject({value:60,requested:53,state:'verified'});
  expect(confirm).toHaveBeenCalledTimes(1);
});
test('Windows adaptive brightness is scoped to one power source and plan',async()=>{
  const guid='fbd9aa66-9553-4097-ba44-ed6e9d65eab8';
  let plan='381b4222-f694-41f0-9685-ff5bb260df2e',enabled=false;
  const exec=jest.fn(async(file,args)=>{
    if(args[0]==='/getactivescheme')return 'Plan '+plan;
    if(args[0]==='/query')return guid+'\nAC 0x00000001\nDC 0x0000000'+Number(enabled);
    if(args[0]==='/setdcvalueindex'){expect(args.slice(1)).toEqual([plan,'SUB_VIDEO',guid,'1']);enabled=true;return '';}
    expect(args).toEqual(['/setactive',plan]);return '';
  });
  const host=adapter({...fake,platform:'win32',exec});
  const q={action:'set_adaptive_brightness',source:'battery',enabled:true};
  await expect(host.perform({...q,source:'all'})).rejects.toThrow();
  const review=await host.perform(q);
  plan='381b4222-f694-41f0-9685-ff5bb260df2f';
  await expect(host.perform(q,ctrl(),review.plan)).rejects.toThrow(/changed/);
  expect(enabled).toBe(false);
  const result=await host.perform(q,ctrl(),(await host.perform(q)).plan);
  expect(result).toMatchObject({source:'battery',previous:false,value:true,state:'verified',undo:{enabled:false}});
});

test('Linux controller binds one backlight, rounds to hardware scale and refuses an ambiguous target',async()=>{
  let devices=['intel_backlight'],raw=2;
  const files={readdirSync:()=>devices,readFileSync:f=>String(f.endsWith('max_brightness')?8:raw),
    accessSync(){throw Error('no direct access');},realpathSync:()=>'/one'};
  const exec=jest.fn(async(file,args)=>{
    expect(args).toEqual(['--class=backlight','--device=intel_backlight','set','4']);raw=4;
  });
  const host=adapter({...fake,platform:'linux',files,exec});
  const review=await host.perform(change);
  expect(review.target).toBe(50);
  expect(await host.perform(change,ctrl(),review.plan)).toMatchObject({previous:25,value:50,state:'verified'});
  devices.push('other');
  expect((await host.inventory()).actions).not.toContain('set_brightness');
  await expect(host.perform(change)).rejects.toThrow();
  expect(exec).toHaveBeenCalledTimes(1);
});

test('Linux reports read-only and uncertain panels honestly, including when a write appeared successful',async()=>{
  const files={readdirSync:()=>['panel'],readFileSync:f=>String(f.endsWith('max_brightness')?100:22),
    accessSync(){throw Error();},realpathSync:()=>'/one',writeFileSync:jest.fn()};
  const host=adapter({...fake,exists:p=>!p.endsWith('brightnessctl'),platform:'linux',files});
  const inv=await host.inventory();
  expect(inv.actions).toContain('get_brightness');expect(inv.actions).not.toContain('set_brightness');
  await expect(host.perform(change)).rejects.toThrow(/read-only/);
  files.accessSync=()=>{};
  const router=await routes(host);
  expect(await router.call(change,{signal:ctrl(),confirm:async()=>true})).toMatch(/uncertain/);
  expect(files.writeFileSync).toHaveBeenCalledTimes(1);
  expect(router.guard('computer')).toMatch(/Stop/);
});

test('GNOME maps auto-rotate to inverse orientation lock and keeps policy-controlled settings read-only',async()=>{
  let locked='true';
  const host=adapter({...fake,platform:'linux',desktop:'GNOME',files:{readdirSync:()=>[]},exec:async(file,args)=>{
    const [verb,,key,value]=args;
    if(key==='input-feedback-sounds')throw Error('missing');
    if(key==='ambient-enabled')return 'false';
    if(key!=='orientation-lock')throw Error('no backlight');
    if(verb==='get')return locked;
    if(verb==='set'){locked=value;return '';}
    return 'true';
  }});
  const inv=await host.inventory();
  expect(inv.actions).toContain('get_adaptive_brightness');
  expect(inv.actions).not.toContain('set_adaptive_brightness');
  expect(inv.actions).not.toContain('get_touch_sounds');
  const q={action:'set_auto_rotate',enabled:true};
  const result=await host.perform(q,ctrl(),(await host.perform(q)).plan);
  expect(result).toMatchObject({state:'verified',value:true,previous:false});
  expect(locked).toBe('false');
});

for(const platform of ['linux','darwin','win32'])test(platform+' speaker mute has independent boolean approval',async()=>{
  let muted=false;
  const exec=jest.fn(async(file,args)=>{
    if(platform==='linux'){
      if(args[0]==='set-sink-mute')muted=args[2]==='1';
      return muted?'Mute: yes':'Mute: no';
    }
    if(platform==='darwin'){
      if(args[1].startsWith('set volume'))muted=args[1].includes('with output');
      return String(muted);
    }
    if(args.at(-1)!=='Read')muted=args.at(-1)==='On';
    return muted?'1':'0';
  });
  const host=adapter({...fake,platform,exec});
  const router=await routes(host,'mute the speakers');
  const q={action:'set_mute',enabled:true};
  await expect(host.perform({...q,enabled:1})).rejects.toThrow();
  await expect(host.perform({...q,value:1})).rejects.toThrow();
  const out=await router.call(q,{signal:ctrl(),confirm:async({summary})=>summary==='Speaker mute · off → on'});
  expect(JSON.parse(out)).toMatchObject({value:true,previous:false,undo:{enabled:false}});
});
test('ignores the wrong device, screenshot, typed text and non-display changes',()=>{
  for(const text of ['adjust StackChan brightness','mute my mic','click brightness','adjust image brightness','set keyboard brightness'])expect(target(text)).toBe('');
  expect(target('increase screen brightness')).toBe('get_brightness');
  expect(target('turn on automatic brightness')).toBe('get_adaptive_brightness');
  expect(target('mute the speakers')).toBe('get_mute');
});
