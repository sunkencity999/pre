const http = require('http');
const {traits, outputLimit, chatOptions} = require('../src/inference');
const {streamChat,runWithProviderOverride} = require('../src/ollama');
const provider = {type:'openai', base_url:'http://host.docker.internal:1234/v1', model:'test'};
test('default metering follows location, never overrides explicit limits', () => {
  for(const host of ['host.docker.internal','192.168.1.3','100.64.1.1','100.127.0.1','foo.bar.ts.net','[fd7a:115c:a1e0::1]']) {
    const p={...provider,base_url:'http://'+host};
    expect(outputLimit(p)).toBe(65536);
    expect(outputLimit({...p,max_tokens:52000})).toBe(52000);
    expect(outputLimit({...p,metered:true})).toBe(4096);
  }
  for(const host of ['100.128.0.1','100.63.1.1','10.example.org','[2606:4700:4700::1111]','api.example.org'])
    expect(outputLimit({...provider,base_url:'https://'+host})).toBe(4096);
  expect(outputLimit({...provider,max_tokens:40},500,80)).toBe(40);
  expect(outputLimit(provider,500,12)).toBe(12);
  expect(()=>outputLimit(provider,500,-3)).toThrow();
  expect(traits({...provider,metered:true}).local).toBe(true);
});
test('only protocol-safe parameters are accepted',()=>{
  expect(chatOptions(provider,{temperature:0,top_p:.85,num_ctx:10,stream:false})).toEqual({temperature:0,top_p:.85});
  expect(chatOptions(provider,{temperature:NaN,top_p:2},'low')).toEqual({});
  expect(chatOptions({...provider,model:'o3',reasoning_effort:true},{temperature:1},'high')).toEqual({reasoning_effort:'high'});
});
test('real HTTP request preserves structured output and sampling without overriding control fields',async()=>{
  let body;
  const srv=http.createServer((req,res)=>{
    let chunks='';req.on('data',c=>chunks+=c);
    req.on('end',()=>{
      body=JSON.parse(chunks);
      res.writeHead(200,{'Content-Type':'text/event-stream'});
      res.end('data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: {"choices":[],"usage":{"completion_tokens":5,"completion_tokens_details":{"reasoning_tokens":2}}}\n\ndata: [DONE]\n\n');
    });
  });
  await new Promise(r=>srv.listen(0,'127.0.0.1',r));
  try {
    const p={...provider,base_url:'http://127.0.0.1:'+srv.address().port+'/v1',max_tokens:52000};
    const r=await runWithProviderOverride(p,()=>streamChat({messages:[{role:'user',content:'test'}],
      extraOptions:{temperature:.4,top_p:.85,model:'other',max_tokens:6,stream:false,think:true},think:false,
      maxTokens:65536,responseFormat:{type:'json_object'}}));
    expect(body).toMatchObject({temperature:.4,top_p:.85,max_tokens:52000,model:'test',stream:true,response_format:{type:'json_object'}});
    expect(body).not.toHaveProperty('think');
    expect(r.stats.reasoning_tokens).toBe(2);
  } finally {srv.close();}
});
test('unsupported controls fall back once on parameter rejection, never on auth failure',async()=>{
  const sent=[];
  let status=400;
  const srv=http.createServer((req,res)=>{
    let chunks='';req.on('data',c=>chunks+=c);
    req.on('end',()=>{
      const body=JSON.parse(chunks);sent.push(body);
      if(body.temperature!=null){
        res.writeHead(status,{'Content-Type':'application/json'});
        res.end(JSON.stringify({error:{message:'Unsupported temperature'}}));
      }else{
        res.writeHead(200,{'Content-Type':'text/event-stream'});
        res.end('data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n');
      }
    });
  });
  await new Promise(r=>srv.listen(0,'127.0.0.1',r));
  try {
    const p={...provider,base_url:'http://127.0.0.1:'+srv.address().port+'/v1'};
    const ask=()=>runWithProviderOverride(p,()=>streamChat({messages:[{role:'user',content:'test'}],
      extraOptions:{temperature:.4},maxTokens:50000,responseFormat:{type:'json_object'}}));
    expect((await ask()).stats.controls_rejected).toBe(true);
    expect(sent).toHaveLength(2);
    expect(sent[1]).toMatchObject({max_tokens:50000,response_format:{type:'json_object'}});
    expect(sent[1].temperature).toBeUndefined();
    status=401;
    await expect(ask()).rejects.toThrow();
    expect(sent).toHaveLength(3);
  } finally {srv.close();}
});

test('reasoning extension fields are negotiated, bounded and independent of max tokens',()=>{
  const {reasoningOptions}=require('../src/inference');
  expect(reasoningOptions(provider,{kind:'budget',value:128,max_tokens:1})).toEqual({reasoning_budget_tokens:128});
  expect(reasoningOptions(provider,{kind:'template',value:false})).toEqual({chat_template_kwargs:{enable_thinking:false}});
  expect(reasoningOptions(provider,{kind:'effort',value:'none'})).toEqual({reasoning_effort:'none'});
  expect(reasoningOptions({...provider,base_url:'https://example.org/v1'},{kind:'budget',value:200})).toEqual({});
  for(const value of [-1,65537,1.5,'256',NaN])expect(reasoningOptions(provider,{kind:'budget',value})).toEqual({});
});
test('a declined budget preserves independent sampling, schema and usage on one safe retry',async()=>{
  const sent=[];
  const srv=http.createServer((req,res)=>{
    let raw='';req.on('data',part=>raw+=part);
    req.on('end',()=>{
      const body=JSON.parse(raw);sent.push(body);
      if('reasoning_budget_tokens' in body){
        res.writeHead(422);
        return res.end('{"error":{"message":"Not supported","param":"reasoning_budget_tokens"}}');
      }
      res.writeHead(200,{'Content-Type':'text/event-stream'});
      res.end('data: {"choices":[{"delta":{"reasoning":"private"}}]}\n\ndata: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: {"choices":[],"usage":{"completion_tokens":4,"completion_tokens_details":{"reasoning_tokens":3}}}\n\ndata: [DONE]\n\n');
    });
  });
  await new Promise(r=>srv.listen(0,'127.0.0.1',r));
  try{
    const p={...provider,base_url:'http://127.0.0.1:'+srv.address().port+'/v1'};
    const result=await runWithProviderOverride(p,()=>streamChat({messages:[{role:'user',content:'hi'}],
      extraOptions:{temperature:.65},reasoningControl:{kind:'budget',value:32},maxTokens:52000,responseFormat:{type:'json_object'}}));
    expect(sent).toHaveLength(2);
    expect(sent[0]).toMatchObject({temperature:.65,max_tokens:52000,reasoning_budget_tokens:32});
    const {reasoning_budget_tokens,...other}=sent[0];
    expect(sent[1]).toEqual(other);
    expect(result.response).toBe('ok');
    expect(result.thinking).toBe('private');
    expect(result.stats).toMatchObject({reasoning_tokens:3,rejected_control:'reasoning'});
  }finally{srv.close();}
});
