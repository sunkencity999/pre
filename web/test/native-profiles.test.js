const fs=require('node:fs'),path=require('node:path'),os=require('node:os');
const {manager}=require('../src/native-profiles');
const {adapter}=require('../src/native-actions');
const {create,target}=require('../src/native-routing');
let home;
beforeEach(()=>{home=fs.mkdtempSync(path.join(os.tmpdir(),'pre-system-'));});
afterEach(()=>fs.rmSync(home,{recursive:true,force:true}));
function fixture(){
  const f={now:10000,brightness:69,mute:false,id:'primary'};
  const control=key=>({
    read:async()=>({raw:f[key],id:key==='mute'?'speakers':f.id}),
    target:(_,pct)=>key==='mute'?true:pct,
    describe:(d,n)=>key+' '+d.raw+' → '+n,
    write:async(_,v)=>{if(f.fail===key)throw Error();f[key]=v;}
  });
  const make=()=>manager({home,now:()=>f.now,channels:()=>({brightness:control('brightness'),mute:control('mute')})});
  const api=make();
  return {f,api,make,confirm:async a=>api.run(a,null,(await api.run(a)).plan)};
}
const night={action:'apply_profile',name:'night',minutes:2};
const restore={action:'restore_profile'};
test('approved expiry restores the exact baseline across a restart',async()=>{
  const {f,api,make,confirm}=fixture();
  expect((await api.run(night)).summary).toContain('69 → 18');
  expect(f.brightness).toBe(69);
  expect((await confirm(night)).value).toMatchObject({state:'active',quiet:true,until:130000});
  expect(f).toMatchObject({brightness:18,mute:true});
  await expect(api.run(night)).rejects.toThrow();
  const newer=make();
  await newer.due();
  expect(f.mute).toBe(true);
  f.now+=120000;
  await newer.due();
  expect(f).toMatchObject({brightness:69,mute:false});
  expect(api.status().state).toBe('idle');
});
test('manual overrides are left alone and a different panel is never written',async()=>{
  const {f,api,confirm}=fixture();
  await confirm(night);
  f.brightness=33;f.id='another';
  expect((await confirm(restore)).pending).toEqual(['brightness']);
  f.id='primary';
  expect((await confirm(restore)).kept).toEqual(['brightness']);
  expect(f.brightness).toBe(33);
  expect(api.status().state).toBe('idle');
});
test('unverified second write rolls back the first and no stale review or malformed write runs',async()=>{
  const {f,api,confirm}=fixture();
  const review=await api.run(night);f.brightness=70;
  await expect(api.run(night,null,review.plan)).rejects.toThrow();
  for(const v of [{minutes:1.5},{minutes:0},{minutes:1441},{name:'__proto__'},{extra:true}]){
    await expect(api.run({...night,...v})).rejects.toThrow();
  }
  await expect(api.run(night,AbortSignal.abort())).rejects.toThrow();
  f.fail='mute';
  expect((await confirm(night)).state).toBe('uncertain');
  expect(f.brightness).toBe(70);
  expect(api.status().state).toBe('idle');
});
test('desktop panel and mute use exact raw brightness, require approval and keep IDs local',async()=>{
  let raw=Math.fround(0.5007619857788086),muted=false;
  const start=raw;
  const host=adapter({platform:'darwin',home,custom:()=>({}),exists:()=>true,exec:async(file,args)=>{
    if(file.endsWith('SwitchAudioSource'))return 'device-private';
    if(args[0]==='-l'){
      if(args.length>3)raw=Math.fround(Number(args.at(-1)));
      return JSON.stringify({id:'99999',raw,writable:true});
    }
    if(args[1].startsWith('set volume'))muted=args[1].includes('with output');
    return String(muted);
  }});
  const route=create({inventory:host.inventory,invoke:host.perform});
  await route.prepare('Use my night profile');
  const confirm=jest.fn(async q=>{expect(q.summary).not.toMatch(/device-private|99999/);return true;});
  const response=await route.call(night,{confirm});
  expect(response).not.toMatch(/device-private|99999/);
  expect(JSON.parse(response).value.state).toBe('active');
  expect(muted).toBe(true);
  await route.call(restore,{confirm});
  expect(raw).toBe(start);expect(muted).toBe(false);
  expect(confirm).toHaveBeenCalledTimes(2);
});
test('a system panel is a reviewed handoff, commands and arbitrary targets never run',async()=>{
  const calls=[];
  const host=adapter({platform:'linux',home,custom:()=>({}),exists:()=>true,exec:async(f,args)=>{calls.push(args);return '';}});
  const args={action:'open_panel',name:'audio'};
  for(const q of [{...args,name:';echo bad'},{...args,cmd:'x'},{action:'media_key',name:'-help'}])
    await expect(host.perform(q)).rejects.toThrow();
  const review=await host.perform(args);
  expect(calls.length).toBe(0);
  expect((await host.perform(args,null,review.plan)).state).toBe('handoff');
  expect(calls).toEqual([['sound']]);
  expect(target("Apply my night profile")).toBe('profile_status');
  expect(target("type night profile")).toBe('');
  expect(target("Check network status")).toBe('system_status');
});
test('only listed output names may be selected, with independent readback',async()=>{
  let selected='headphones';
  const host=adapter({platform:'linux',home,custom:()=>({}),exists:()=>true,exec:async(_,args)=>{
    if(args[0]==='get-default-sink')return selected;
    if(args[0]==='list')return '0\theadphones\n1\tspeakers';
    if(args[0]==='set-default-sink')selected=args[1];
  }});
  const a={action:'set_output',name:'speakers'};
  await expect(host.perform({...a,name:'unknown'})).rejects.toThrow();
  const plan=await host.perform(a);
  expect(selected).toBe('headphones');
  expect(await host.perform(a,null,plan.plan)).toMatchObject({state:'verified',value:'speakers'});
});
test('window placement binds a unique application, process, geometry and live window',async()=>{
  let bounds=[10,20,640,480],handle='0x1000';
  const writes=[];
  const host=adapter({platform:'linux',home,custom:()=>({}),exists:()=>true,exec:async(_,args)=>{
    if(args[0]==='-lpGx')return handle+' 0 987 '+bounds.join(' ')+' editor.Editor local Private title';
    if(args[0]==='-d')return '0 * DG: 1440x900 VP: 0,0 WA: 0,24 1440x876  Desk';
    if(args[0]==='-i'){writes.push(args);bounds=args.at(-1).split(',').slice(1).map(Number);}
  }});
  const args={action:'layout_window',pid:987,name:'left'};
  const stale=await host.perform(args);
  expect(stale.summary).not.toContain('Private');
  handle='0x2000';
  await expect(host.perform(args,null,stale.plan)).rejects.toThrow();
  expect(writes).toEqual([]);
  const review=await host.perform(args);
  const result=await host.perform(args,null,review.plan);
  expect(result.state).toBe('verified');
  expect(bounds).toEqual([0,24,720,876]);
  expect(writes).toHaveLength(1);
});
test('service restart requires owner enrollment, binds the old PID, and verifies a new PID',async()=>{
  let current='150',launches=0;
  const host=adapter({platform:'linux',home,custom:()=>({'restart.indexer':['/home/test/restart-indexer']}),exists:()=>true,
    exec:async file=>{
      if(file.endsWith('systemctl'))return current;
      if(file.endsWith('restart-indexer')){current='160';launches++;return '';}
    }});
  const args={action:'restart_service',name:'indexer'};
  await expect(host.perform({...args,name:'other'})).rejects.toThrow();
  const stale=await host.perform(args);current='152';
  await expect(host.perform(args,null,stale.plan)).rejects.toThrow();
  expect(launches).toBe(0);
  const plan=await host.perform(args);
  expect((await host.perform(args,null,plan.plan)).state).toBe('verified');
  expect(launches).toBe(1);
});
test('one scheduled start binds the approved state and restores at the original deadline',async()=>{
  const {f,api,confirm}=fixture();
  await confirm({...night,delay:1});
  expect(api.status().state).toBe('scheduled');
  expect(f.mute).toBe(false);
  f.now+=60000;await api.due();
  expect(f.mute).toBe(true);
  f.now+=120000;await api.due();
  expect(f.mute).toBe(false);
  await confirm({...night,delay:2});
  f.brightness=75;f.now+=120000;await api.due();
  expect(api.status().state).toBe('skipped');
  expect(f.brightness).toBe(75);expect(f.mute).toBe(false);
  await confirm({action:'dismiss_profile'});
  expect(api.status().state).toBe('idle');
});
test('Windows only switches to an installed power plan and verifies the active scheme',async()=>{
  const balanced='381b4222-f694-41f0-9685-ff5bb260df2e',save='a1841308-3541-4fab-bc81-f71556f20b4a';
  let current=balanced;
  const host=adapter({platform:'win32',home,custom:()=>({}),exists:()=>true,exec:async(_,args)=>{
    if(args[0]==='/list')return balanced+' '+save;
    if(args[0]==='/getactivescheme')return 'Active: '+current;
    if(args[0]==='/setactive')current=args[1];
  }});
  const args={action:'set_power_mode',name:'power-saver'};
  await expect(host.perform({...args,name:'performance'})).rejects.toThrow();
  const r=await host.perform(args);
  expect(current).toBe(balanced);
  expect((await host.perform(args,null,r.plan)).state).toBe('verified');
  expect(current).toBe(save);
});
