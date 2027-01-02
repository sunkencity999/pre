const {adapter}=require('../src/native-actions');
const {create,target}=require('../src/native-routing');
function machine(platform){
  let v=22;
  const calls=[];
  const api=adapter({platform,custom:()=>({}),exists:()=>true,exec:async(file,args)=>{
    calls.push([file,args]);
    if(platform==='darwin'){
      if(args[1].startsWith('set volume'))v=Number(args[1].split(' ').pop());
      if(args[0]==='-g')return 'Battery Power:\n displaysleep 12\nAC Power:\n displaysleep 0';
    }else if(platform==='win32'){
      if(args.includes('-Percent'))v=Number(args.at(-1));
      if(args[0]==='/query')return 'AC: 0x00000000\nDC: 0x00000258';
    }else if(args[0]==='set-sink-volume')v=parseInt(args.at(-1));
    return platform==='linux'?v+'%':String(v);
  }});
  return {...api,calls};
}
for(const platform of ['linux','win32','darwin'])test(platform+' approved readback, review expiry and refusal',async()=>{
  const host=machine(platform);
  const make=()=>create({inventory:host.inventory,invoke:host.perform});
  const plan=make();
  await plan.prepare('set my volume to 35');
  const q={action:'set_volume',value:35};
  expect(plan.tools([{function:{name:'computer'}}]).map(t=>t.function.name)).toEqual(['native_action']);
  expect(plan.guard('computer')).toMatch(/first/);
  const first=await host.perform(q);
  expect(await plan.call(q,{confirm:async()=>false})).toMatch(/declined/);
  expect(plan.guard('computer')).toMatch(/declined/);
  const next=make();await next.prepare('volume');
  const out=JSON.parse(await next.call(q,{confirm:async()=>true}));
  expect(out).toMatchObject({state:'verified',value:35,previous:22,undo:{value:22}});
  await expect(host.perform(q,null,first.plan)).rejects.toThrow(/changed/);
  expect(await next.call(q,{})).toMatch(/already attempted/);
  if(platform!=='linux'){
    expect((await host.perform({action:'get_display_sleep',source:'ac'})).value).toBe(0);
    expect((await host.perform({action:'get_display_sleep',source:'battery'})).value).toBe(platform==='win32'?10:12);
  }
});
test('reject malformed, unknown, injected or out of scope inputs before running',async()=>{
  const host=machine('win32');
  for(const args of [{action:'service_status',name:'x;run'},{action:'set_volume',value:101},{action:'run_recipe',name:'missing'},
      {action:'set_display_sleep',source:'either',value:2},{action:'constructor'},{action:'set_volume',value:30,args:['x']}]){
    await expect(host.perform(args)).rejects.toThrow();
  }
  expect(host.calls).toHaveLength(0);
  expect(target('use the screen to increase the volume')).toBe('');
  expect(target('set robot volume')).toBe('');
  expect(target('my display should stay on')).toBe('get_display_sleep');
});
test('uncertain write holds subsequent steps, even if a second tool was offered',async()=>{
  const mock=create({inventory:machine('linux').inventory,invoke:async(q,s,key)=>key?null:{state:'review',plan:'e'.repeat(64)}});
  await mock.prepare('change volume');
  expect(await mock.call({action:'set_volume',value:40},{confirm:async()=>true})).toMatch(/uncertain/);
  expect(mock.guard('computer')).toBeTruthy();
});
test('dedicated desktop operations rank ahead of screen and fall back without inventing tools',async()=>{
  const router=create({inventory:async()=>null});
  const list=['computer','bash','window_list'].map(name=>({function:{name}}));
  await router.prepare('List my open windows');
  expect(router.tools(list).map(t=>t.function.name)).toEqual(['window_list']);
  router.guard('window_list');
  expect(router.tools(list)).toHaveLength(3);
  await router.prepare('Show me how to open the app');
  expect(router.tools(list)).toEqual(list);
});
test('cli recipes are fixed locally and changing the configuration discards the review',async()=>{
  const files={summary:[process.execPath,'--version']};
  const exec=jest.fn(async()=> 'local result');
  const host=adapter({custom:()=>files,exec});
  const args={action:'run_recipe',name:'summary'};
  const plan=await host.perform(args);
  files.summary[1]='--help';
  await expect(host.perform(args,null,plan.plan)).rejects.toThrow(/changed/);
  await expect(host.perform({...args,argv:['different']})).rejects.toThrow();
  expect(exec).not.toHaveBeenCalled();
  const accepted=await host.perform(args);
  expect(await host.perform(args,null,accepted.plan)).toMatchObject({state:'completed',exit:0});
  expect(exec).toHaveBeenCalledTimes(1);
  expect(exec.mock.calls[0].slice(0,2)).toEqual([process.execPath,['--help']]);
});
