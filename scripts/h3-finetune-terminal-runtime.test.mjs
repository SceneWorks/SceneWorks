// Pure CPU/in-process fakes. Never creates a listener, child process, GPU context or model run.
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import os from 'node:os';
import { mkdtemp, mkdir, readFile, writeFile, rm, symlink, cp, access, stat, realpath } from 'node:fs/promises';
import { spawnOwned,campaignCargoEnv,executeNativeComparison,executeFixture,validateComparisonProof,OwnedService,ProcessObservations,loadIdentity,bindCompletedMedia,renderedKeyframes,executeAPICase,verifyAPIBindings,privateEnvironment,authorized,hardware,verifyGenerationSourcePrepCancel,SOURCE_PREP_CHUNK_BYTES,verifyOwnershipEquivalence,verifyIdentificationCoverage,bindsStagedFixture,verifyCacheCoverage,observedSourceBytes,verifyDenseSourceDtypes,assertControlledConfiguration,requestedAdapterBindings,ownedExitBoundMs,advertisedStallBudget,cancelDrainBoundMs,postDrainShutdownMs,STALL_BUDGET_EVENT,WORKER_VIDEO_STALL_GRACE_SECONDS,DEFAULT_CANCEL_DRAIN_SECONDS,serviceBuildLayout,assertOwnedServiceBinary,SERVICE_SHUTDOWN_GRACE_SECONDS,API_CONNECTION_DRAIN_SECONDS,stripVerbatim,canonicalWindowsPath,productComponentClosureDigests,tracedJobId } from './h3-finetune-terminal-runtime.mjs';
import { CASE_SHUTDOWN_BOUND_FILE,assertOwnedNativeBinary,hashFile,verifyInputs,validateEvidence,validatePeakMetrics,requiredCases,SOURCE,validateBackendReadback,executionPlanDigest } from './h3-finetune-terminal.mjs';
import { buildScenario,caseBook } from './h3-finetune-terminal-cases.mjs';
import { liveOwnedProcesses,processInfo,portHolder,formatPortHolder,parseLsofListen,parseNetstatListen,parseEtimeSeconds,boundApiPort,recordedProcesses,sameProcess,campaignRunRoots,legacyWeightsRunParents,legacyWeightsRunRoots,isServicePort,isBindFailure } from './lib/h3-owned-processes.mjs';
import { runScenario } from './h3-finetune-terminal-api.mjs';
const pause=()=>new Promise(resolve=>setTimeout(resolve,1));
// Tests must never write under a real HF cache: neither the Windows campaign root nor the HF_HOME
// / ~/.cache/huggingface this process inherited. Every path a test materializes stays in its temp dir.
const REAL_HF_ROOTS=[process.env.HF_HOME,process.env.HF_HUB_CACHE,'E:\\huggingface',path.join(os.homedir(),'.cache','huggingface')].filter(Boolean).map(p=>path.resolve(p).toLowerCase());
function assertTestOwned(file,temporary){
  const resolved=path.resolve(file),lower=resolved.toLowerCase();
  assert.ok(lower.startsWith(path.resolve(temporary).toLowerCase()+path.sep),`${resolved} escapes the test temp dir ${temporary}`);
  for(const real of REAL_HF_ROOTS)assert.ok(lower!==real&&!lower.startsWith(real+path.sep),`${resolved} is under the real HF cache ${real}`);
}
const sw='a'.repeat(40),inf='b'.repeat(40),semantic='c'.repeat(64);
// A fake dev-host: each workspace's cargo launch gets its sticky slot under the test root, so a test
// never reads the developer's DEV_HOST_ROOT and never runs dev-host or cargo.
function devHost(root){
  const slot=project=>path.join(root,'dev-host','build',project,'slot-0');
  return {slot,env:{DEV_HOST_ROOT:path.join(root,'dev-host'),DEV_HOST_BIN:'/unit_fake/dev-host'},cargoExec:(bin,args)=>{assert.equal(bin,'/unit_fake/dev-host');assert.deepEqual(args.slice(0,4),['env','--format','github','--project']);return `CARGO_TARGET_DIR=${slot(args[4])}\nTMPDIR=${path.join(root,'tmp')}\n`;}}; // dev-host: allow-path test fixture
}
async function fixture(t,group='capability',check='image',backend='mlx') {
  const root=await mkdtemp(path.join(os.tmpdir(),'sc26691-runtime-unit-fake-'));t.after(()=>rm(root,{recursive:true,force:true}));
  const dir=path.join(root,'case');await mkdir(dir);const native=path.join(root,'native');await mkdir(native);
  const input=path.join(root,'synthetic-checkpoint');await writeFile(input,'unit_fake NOT MODEL WEIGHTS');const digest=await hashFile(input);
  const component=path.join(root,'synthetic-component');await writeFile(component,'unit_fake component');const componentHash=await hashFile(component);
  const scenarioPath=path.join(root,'scenario.json');
  const c={...requiredCases().find(c=>c.id===`${backend}.${group}.${check}`),timeoutSeconds:30,evidence:'evidence.json',inputs:[{path:input,sha256:digest,role:'checkpoint'},{path:component,sha256:componentHash,role:'component'}],loadHostBudgetBytes:100000,loadDeviceBudgetBytes:100000,minimumControlDelta:0.01,controlStream:'video',runtime:{port:0,gpuId:'unit_fake_gpu',deviceId:'unit_fake_device',scenario:scenarioPath,sampleIntervalMs:1}};
  const p={proof_kind:'unit_fake',sceneworks:sw,inference:inf,source:SOURCE,output:root,responsibleTask:'sc-26691'};
  const execution={licenseAuthority:{kind:'unit_fake',acknowledged:true,approvedBy:'unit_fake only',reference:'synthetic consent, never real approval',approvedAt:'2026-10-25T00:00:00Z',subjects:[{role:'source',sha256:digest},{role:'component',sha256:componentHash}]},label:'test',mode:'image_to_video',model:{modelId:'imported_unit_fake',sourcePath:input,sha256:digest,baseModel:'minimax_h3',partition:'fl2va',topology:'full',componentTier:'q4',supportedModes:['image_to_video'],components:[{sha256:componentHash,source:'unit_fake',revision:inf,licenseAcknowledged:true}]},sampling:{contractSource:'unit_fake recipe',steps:50,width:576,height:320,fps:24,duration:5.1667}};
  const parameters={proof_kind:'unit_fake',baseUrl:'http://127.0.0.1:0',projectId:'unit_fake_project',requestedGpu:'unit_fake_gpu',timeoutSeconds:30,seed:42,assets:{imageA:'unit_fake_red',imageB:'unit_fake_blue'},sensitivity:{minimumControlDelta:0.01,maximumBaselineDelta:0.005}};
  const scenario=(group==='capability'||(group==='lifecycle'&&check==='cancel'))?buildScenario(c,parameters,[execution]):{baseUrl:parameters.baseUrl,caseId:c.id,timeoutSeconds:30,steps:[{id:'import',method:'POST',path:'/api/v1/models/import',body:{modelId:'imported_unit_fake',sourcePath:input,licenseAcknowledged:true},expectedStatus:201,assert:[{pointer:'/payload/modelId',equals:'imported_unit_fake'}]},{id:'installed',waitJob:{$capture:'import/id'},assert:[{pointer:'/result/modelId',equals:'imported_unit_fake'}]}]};
  await writeFile(scenarioPath,JSON.stringify(scenario));c.inputs.push({path:scenarioPath,sha256:await hashFile(scenarioPath),role:'scenario'});
  c.declaredSourceBindings=[execution];
  return {root,dir,native,input,digest,component,componentHash,p,c,scenario,execution,parameters};
}
async function replaceScenario(f,c,executions,parameters=f.parameters){
  Object.assign(f.c,c);f.c.declaredSourceBindings=executions;f.scenario=buildScenario(f.c,parameters,executions);await writeFile(f.c.runtime.scenario,JSON.stringify(f.scenario));f.c.inputs.find(v=>v.role==='scenario').sha256=await hashFile(f.c.runtime.scenario);return f.scenario;
}
// The fake OS hands out a fresh ephemeral port per bind, across every fake service in this file.
let fakeEphemeralPort=49152;
function fakeRuntime(f,{wrongListener=false,backend='mlx',health=['ok'],signalWhileActive=false}={}) {
  let healthCalls=0;
  let pid=7000,jobNo=0,nativeLoadCount=0,serviceDir,activeWorker,heartbeat=Date.now();const children=[],calls=[],jobs=new Map(),assets=new Map();
  const preparationCancel=f.c.id.endsWith('.generation-source-prep-cancel');
  const prepSpan=jobId=>({name:'h3_import_preparation',jobId,checkpointId:'unit_fake_source',phase:'source-and-normalization'});
  // The REAL worker line (CUDA run 40855384972 worker-1.log): flat fields, no top-level jobId; the
  // job/phase/checkpoint arrive only through the span scope the product formatter emits (sc-26691).
  const sealProgress=(jobId,fields)=>({message:'Actual native artifact-seal acquisition work',event:'artifact_seal_hash_progress',...fields,level:'info',reportedAt:new Date().toISOString(),span:prepSpan(jobId),spans:[prepSpan(jobId)]});
  const preparationSource=()=>path.join(serviceDir,'data','source-prep','model.safetensors');
  const spawnOwned=(argv,env,cwd,logPath)=>{
    const kind=argv[0]===process.execPath?'guardian':env.SCENEWORKS_WORKER_ONLY==='1'?'worker':'api';
    serviceDir=path.dirname(env.SCENEWORKS_CONFIG_DIR);let code=null,logs='';let resolveExit;const done=new Promise(r=>resolveExit=r);
    const child={pid:++pid,kind,env,argv,logPath,exitCode:()=>code,log:()=>logs,append:v=>{logs+=JSON.stringify(v)+'\n';},close:()=>{if(code!==null)return;code=0;resolveExit({code:0,signal:null});},stdin:{end:()=>{calls.push(['end',kind,child.pid]);child.close();if(kind==='guardian')for(const c of children.filter(c=>c.kind==='api'&&c.env.SCENEWORKS_PARENT_PID===String(child.pid)))c.close();}},signal:s=>{assert.equal(s,'SIGTERM');assert.ok(signalWhileActive||[...jobs.values()].every(j=>['completed','canceled','failed'].includes(j.status)),'no signal before cooperative completion');calls.push(['signal',kind,child.pid,s]);child.close();},exit:async()=>{const result=await done;await writeFile(logPath,logs,{flag:'wx'});return result;}};
    children.push(child);calls.push(['spawn',kind,child.pid]);if(kind==='worker'){activeWorker=child;nativeLoadCount=0;}
    if(kind==='api')child.append({event:'api_listening',level:'info',address:`127.0.0.1:${env.SCENEWORKS_API_PORT==='0'?++fakeEphemeralPort:env.SCENEWORKS_API_PORT}`,message:'SceneWorks API bootstrap health/access surface listening'});
    return child;
  };
  const slots=devHost(f.root);
  const deps={proof_kind:'unit_fake',platform:'darwin',env:slots.env,cargoExec:slots.cargoExec,sleep:pause,spawnOwned,requireFreePort:async port=>{calls.push(['free',port]);},listenerPid:async()=>wrongListener?99999:children.filter(c=>c.kind==='api'&&c.exitCode()===null).at(-1)?.pid,
    runProcess:async(argv,options)=>{calls.push(['build',argv]);assert.ok(argv.includes('sceneworks-rust-api'));const binary=path.join(options.env.CARGO_TARGET_DIR,'release','sceneworks-rust-api');await mkdir(path.dirname(binary),{recursive:true});await writeFile(binary,'unit_fake binary, never executable');await writeFile(options.logPath,'unit_fake build log',{flag:'wx'});},
    hardware:async()=>({device:'unit_fake CPU fake, not native hardware',driver:'unit_fake'}),
    decode:async file=>({sha256:await hashFile(file),proof_kind:'unit_fake',streams:[{codec_type:'video',codec_name:'h264',width:576,height:320,avg_frame_rate:'24/1',r_frame_rate:'24/1',nb_read_frames:'124',nb_frames:'124',duration:String(124/24),start_time:'0'},{codec_type:'audio',codec_name:'aac',sample_rate:'32000',channels:2,nb_read_frames:'162',duration:String(124/24),start_time:'0',proof_kind:'unit_fake'}]}),
    delta:async(a,b)=> (await readFile(a,'utf8'))===(await readFile(b,'utf8'))?0:0.1,
    sample:async service=>({at:new Date().toISOString(),pid:service.worker.pid,host:100,device:200,deviceCounterAt:new Date().toISOString(),method:backend==='mlx'?'mlx-allocator-cumulative-high-water':'sampled-device-used',deviceId:'unit_fake_device'}),
    fetch:async(url,options)=>{
      calls.push(['request',url.pathname,options.method]);assert.ok(options.headers['X-SceneWorks-Token']);let value,status=200;
      if(url.pathname==='/api/v1/health')value={status:health[Math.min(healthCalls++,health.length-1)],service:'sceneworks-api'};
      else if(url.pathname==='/api/v1/workers'){const active=[...jobs.values()].find(j=>!['completed','canceled','failed','interrupted'].includes(j.status));value=[{id:activeWorker.env.SCENEWORKS_WORKER_ID,status:active?'busy':'idle',currentJobId:active?.id??null,lastSeenAt:new Date(++heartbeat).toISOString()}];}
      else if(url.pathname==='/api/v1/models/library-roots')value={roots:[{rootId:'unit_fake_root',path:f.root}]};
      else if(url.pathname==='/api/v1/models/import'){const body=JSON.parse(options.body);const id=`import-${++jobNo}`;value={id,status:'queued',payload:body};const actual=body.expectedSha256&&body.sourcePath?await hashFile(body.sourcePath):null,mismatch=actual&&actual!==body.expectedSha256;jobs.set(id,{id,status:mismatch?'failed':'queued',payload:body,result:mismatch?{}:{modelId:body.modelId},...(mismatch?{error:`Imported model failed its integrity check (sha256 ${actual}, source declares ${body.expectedSha256})`}:{})});status=201;}
      else if(url.pathname==='/api/v1/video/jobs'&&preparationCancel){
        // Cold preparation: the generation stays in preparation and emits an actual partial
        // ColdContentRead checkpoint. It is never completed before the cancellation action.
        const body=JSON.parse(options.body),id=`video-${++jobNo}`,source=preparationSource();
        await mkdir(path.dirname(source),{recursive:true});await writeFile(source,await readFile(f.input));
        const sourceBytes=(await stat(source)).size;
        // Hash cancellation is BEFORE codec copying: no normalization copy event may be emitted.
        // The core checksum can complete before the native seal starts: these are different observers.
        activeWorker.append({jobId:id,span:prepSpan(id),event:'source_file_hash_progress',path:source,acquisition:'ColdContentRead',state:'Acquired',hashed_bytes:sourceBytes,source_bytes:sourceBytes});
        activeWorker.append(sealProgress(id,{path:source,acquisition:'ColdContentRead',state:'Reading',hashed_bytes:1,source_bytes:null}));
        activeWorker.append(sealProgress(id,{path:source,acquisition:'ColdContentRead',state:'Reading',hashed_bytes:SOURCE_PREP_CHUNK_BYTES,source_bytes:sourceBytes}));
        // Real shapes (campaign 40874652324's hybrid POST /video/jobs): the server-canonical
        // modelProvenance.plan carries NO checkpointId; payload.expectedImportedModelRef does. The
        // stored payload moves requestedGpu to the job and adds advanced server defaults.
        const sourceBindingIdentity=`sha256:${'b'.repeat(64)}`,modelProvenance={plan:{planId:'unit_fake_plan',schemaVersion:1,semanticDigest:`sha256:${semantic}`,sourceBindingIdentity}},{requestedGpu,...stored}=body,payload={...stored,advanced:{...stored.advanced,referenceImageResizeMode:'match'},expectedImportedModelRef:{baseModel:'minimax_h3_ref',checkpointId:'unit_fake_source',declaredPartition:'ref2va',family:'minimax-h3',modelId:body.model,planId:'unit_fake_plan',semanticDigest:`sha256:${semantic}`,sourceBindingIdentity},generationSetId:id};jobs.set(id,{id,status:'preparing',requestedGpu,payload,modelProvenance,result:{modelId:body.model}});value={id,status:'queued',requestedGpu,payload,modelProvenance};status=201;
      }
      else if(url.pathname==='/api/v1/video/jobs'){
        const body=JSON.parse(options.body),id=`video-${++jobNo}`,assetId=`asset-${jobNo}`,project=path.join(serviceDir,'data','projects','unit_fake.sceneworks');
        await mkdir(project,{recursive:true});const file=`${assetId}.mp4`;await writeFile(path.join(project,file),body.sourceAssetId??body.prompt??'unit_fake_video');
        const asset={id:assetId,projectId:body.projectId,type:'video',file:{path:file},recipe:{rawSettings:{proof_kind:'unit_fake'}}};assets.set(assetId,asset);
        const job={id,status:'completed',projectId:body.projectId,payload:{...body,generationSetId:id},result:{assetIds:[assetId]}};jobs.set(id,job);value={...job,status:'queued'};status=201;
        activeWorker.append({event:'h3_import_prepared_load',jobId:id,provider:'unit_fake_native',backend:'unit_fake_gpu',native_backend:f.c.backend,seal_validated:true,cache_layer:'generator_metadata',loaded_spec_offload_policy:'Sequential',loaded_spec_load_shape:'unit_fake_observed_shape',retains_dit_weights:false,cache_state:nativeLoadCount++===0?'Cold':'Warm',identity:{checkpointId:'unit_fake_source',planId:'unit_fake_plan',semanticDigest:`sha256:${semantic}`,assembly:{family:'minimax-h3',partition:'fl2va',sourceEncoding:'unit_fake-convrot',components:{},componentClosure:[{revision:inf,files:[{relativePath:'component',sha256:'sha256:'+f.componentHash,sizeBytes:19}]}]},sourceFiles:[{path:f.input,sha256:f.digest}]},prepared_sources:[{path:f.input,sha256:f.digest},{path:f.component,sha256:f.componentHash}],operation:body.mode,seed:body.seed,steps:body.advanced.steps,scheduler_shift:null});
        const constrained=Boolean(activeWorker.env.SCENEWORKS_MLX_MEMORY_CAP_GB||activeWorker.env.SCENEWORKS_CUDA_VRAM_CAP_GB);activeWorker.append({event:'generation_memory_policy_applied',jobId:id,scope_configured:true,stage_residency:constrained,stream_transformer_blocks:constrained,window_size:constrained?2:null,window_component:constrained?'Dit':'none',strategy:constrained?'unit_fake_btr':'unit_fake_default'});
      } else if(url.pathname.includes('/assets/'))value=assets.get(url.pathname.split('/').at(-1));
      else if(url.pathname.startsWith('/api/v1/projects/'))value={id:'unit_fake_project',path:path.join(serviceDir,'data','projects','unit_fake.sceneworks')};
      else if(url.pathname.endsWith('/duplicate')){const original=jobs.get(url.pathname.split('/').at(-2));assert.ok(original);return deps.fetch(new URL('/api/v1/video/jobs',url),{...options,body:JSON.stringify(original.payload)});}
      else if(options.method==='DELETE'&&url.pathname.startsWith('/api/v1/models/')){
        const id=decodeURIComponent(url.pathname.split('/').at(-1));value={id,removedManifestEntry:true,permanent:new URL(url).searchParams.get('permanent')==='true'};
      }
      else if(url.pathname.endsWith('/cancel')){
        const id=url.pathname.split('/').at(-2),job=jobs.get(id);assert.ok(job,'cancel must target a submitted job');job.cancelRequested=true;
        if(preparationCancel){
          const source=preparationSource(),sourceBytes=(await stat(source)).size;
          activeWorker.append(sealProgress(id,{path:source,acquisition:'ColdContentRead',state:'Canceled',hashed_bytes:SOURCE_PREP_CHUNK_BYTES,source_bytes:sourceBytes}));
          job.status='canceled';job.message='h3-preparation-canceled after joined teardown';value=job;
        } else { job.status='canceled'; value=job; }
      } else if(url.pathname.startsWith('/api/v1/jobs/')){value=jobs.get(url.pathname.split('/').at(-1));if(value?.cancelRequested&&!['completed','failed','canceled'].includes(value.status))value.status='canceled';else if(value?.status==='queued')value.status='completed';}
      assert.ok(value,`no invented fake API route: ${url.pathname}`);return {status,text:async()=>JSON.stringify(value)};
    }};
  return {deps,children,calls,jobs,assets,spawnOwned,get serviceDir(){return serviceDir;}};
}
test('real service/native entry is refused locally before spawn or transport',async t=>{
  const f=await fixture(t);assert.throws(()=>authorized(f.p,f.c));
  await assert.rejects(new OwnedService(f.p,f.c,f.root,f.native,f.dir).initialize(),/unit_fake|Actions-only|equal/);
});
test('task input ownership is checked before opening an out-of-root path',async t=>{
  const f=await fixture(t);await verifyInputs(f.c,[f.root]);
  await assert.rejects(verifyInputs({inputs:[{path:path.join(f.root,'..','unowned-not-present'),sha256:semantic}]},[f.root]),/outside task staging/);
});
test('native adapter consumes actual named executed comparisons without inventing flat arrays',async t=>{
  const f=await fixture(t,'numeric','convrot');const fixturePath=path.join(f.native,'tests','fixtures','h3_convrot_int8.json');await mkdir(path.dirname(fixturePath),{recursive:true});
  const refs=[];for(const key of ['reference_helper','reference_cuda','reference_producer']){const file=path.join(f.root,key);await writeFile(file,`unit_fake pinned ${key}`);refs.push({path:file,sha256:await hashFile(file),role:'reference'});}
  const fx={cases:[{group:64,dtype:'bf16'},{group:256,dtype:'f32'}],...Object.fromEntries(['reference_helper','reference_cuda','reference_producer'].map((key,i)=>[key,{sha256:refs[i].sha256}]))};await writeFile(fixturePath,JSON.stringify(fx));
  f.c.inputs.push({path:fixturePath,sha256:await hashFile(fixturePath),role:'numeric-fixture'},...refs);f.c.referenceRevision=caseBook.numeric.convrot.referenceRevision;
  const name=caseBook.numeric.convrot.selector;f.c.numericProof={kind:'native-pinned-fixture',package:'mlx-gen-minimax-h3',tests:[name]};
  const commands=[];const runProcess=async(argv,options)=>{commands.push(argv);let text;
    if(argv[0]==='cargo'){assert.equal(options.env.CARGO_TARGET_DIR,devHost(f.root).slot('inference'),'the native build uses the inference checkout\'s dev-host slot');const binary=path.join(options.env.CARGO_TARGET_DIR,'integration-unit-fake');await mkdir(path.dirname(binary),{recursive:true});await writeFile(binary,'unit_fake binary NOT executable');text=JSON.stringify({reason:'compiler-artifact',target:{name:'integration'},profile:{test:true},executable:binary});}
    else text=argv.includes('--list')?`${name}: test\nunrelated::case: test\n`:`running 1 test\ntest ${name} ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored;\n`;
    await writeFile(options.logPath,text,{flag:'wx'});
  };
  const result=await executeNativeComparison(f.p,f.c,f.root,f.native,f.dir,{proof_kind:'unit_fake',...devHost(f.root),runProcess,hardware:async()=>({device:'unit_fake',driver:'unit_fake'})});
  assert.equal(result.proof.binary.buildFolder,devHost(f.root).slot('inference'));assert.equal(assertOwnedNativeBinary(await realpath(result.proof.binary.buildFolder),await realpath(result.proof.binary.path)),await realpath(result.proof.binary.path));
  assert.equal(result.proof.proof_kind,'unit_fake');assert.equal(result.proof.fixtureCases.length,fx.cases.length);assert.ok(!result.evidence.numeric);assert.ok(commands.some(a=>a.includes('--no-run')));assert.ok(commands.some(a=>a.includes('--list')));
  assert.throws(()=>validateComparisonProof(f.c,result.proof,result.log),/unit_fake/);
  assert.equal(validateComparisonProof(f.c,result.proof,result.log,{allowUnitFake:true}).passed,1);
  assert.equal(validateComparisonProof(f.c,result.proof,result.log.replace(`test ${name} ... ok`,`test ${name} ... unit_fake backend diagnostic\nok`),{allowUnitFake:true}).passed,1);
  for(const mutate of [p=>p.tests=[],p=>p.runs[0].passed=0,p=>p.referenceBlobs[0].sha256=semantic]){const p=structuredClone(result.proof);mutate(p);assert.throws(()=>validateComparisonProof(f.c,p,result.log,{allowUnitFake:true}));}
  await assert.rejects(validateEvidence(f.p,f.c,f.dir,result.log),/unit_fake/);
});
test('owned API pipeline binds real-shaped jobs/assets/load events, compares media and emits only unit_fake',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f);const r=await executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps);
  assert.equal(r.evidence.proof_kind,'unit_fake');assert.equal(r.comparisons.length,1);assert.equal(r.comparisons[0].repeatedBaselineDelta,0);assert.equal(r.comparisons[0].interventionDelta,0.1);
  assert.equal(r.evidence.runtimeIdentity.checkpointSha256,f.digest);assert.equal(r.evidence.completedJob.output,r.evidence.av);
  assert.ok(r.evidence.files.includes('service-lifecycle.json'));for(const name of r.evidence.files)await readFile(path.join(f.dir,name));
  validatePeakMetrics(r.evidence.metrics,f.c);
  assert.ok(fake.children.every(c=>c.exitCode()===0));assert.equal(fake.calls.filter(c=>c[0]==='free').length,0,'an OS-assigned port has no check-then-bind probe');
  await assert.rejects(verifyAPIBindings(f.p,f.c,f.dir,fake.deps.decode,fake.deps.delta),/unit_fake/);
  assert.equal((await verifyAPIBindings(f.p,f.c,f.dir,fake.deps.decode,fake.deps.delta,{allowUnitFake:true})).comparisons,1);
  await assert.rejects(validateEvidence(f.p,f.c,f.dir,'H3_API_ASSERTIONS_EXECUTED=1'),/unit_fake/);
});
test('owned API completion carries the same explicit physical GPU0 selection into the late receipt',async t=>{
  const f=await fixture(t,'capability','image','cuda'),fake=fakeRuntime(f,{backend:'cuda'});
  const uuid='GPU-00000000-0000-0000-0000-000000000000';
  const other='GPU-11111111-1111-1111-1111-111111111111';
  Object.assign(f.c.runtime,{gpuId:'0',deviceId:uuid,physicalGpuIndex:0,physicalGpuUuid:uuid});
  const env={CUDA_DEVICE_ORDER:'PCI_BUS_ID',CUDA_VISIBLE_DEVICES:uuid,SCENEWORKS_GPU_ID:'0'};
  const csv=`1, ${other}, 00000000:41:00.0, unit_fake_gpu1, unit_fake_driver\n0, ${uuid}, 00000000:01:00.0, unit_fake_gpu0, unit_fake_driver\n`;
  fake.deps.hardware=(backend,deviceId,selection)=>hardware(backend,deviceId,{...selection,env,exec:async()=>({stdout:csv})});
  const result=await executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps);
  assert.equal(result.evidence.completedJob.status,'completed');
  assert.equal(result.evidence.hardware.cuda.selectedPhysicalDevice.nvmlIndex,0);
  assert.equal(result.evidence.hardware.cuda.selectedPhysicalDevice.uuid,uuid);
});
test('every actual render passes the rendered-content gate before its case can pass (sc-26691)',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f),seen=[];
  fake.deps.content=async(file,keyframes)=>{seen.push({file,keyframes});await readFile(file);return {size:32,frames:124,spatialStd:{median:0.19},keyframes:[]};};
  await executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps);
  const recorded=JSON.parse(await readFile(path.join(f.dir,'source-job-output.json'),'utf8'));
  assert.ok(seen.length>0&&seen.length===recorded.media.length,'each bound output is measured');
  for(const media of recorded.media)assert.equal(media.content.spatialStd.median,0.19);
  const g=await fixture(t),degenerate=fakeRuntime(g);degenerate.deps.content=async()=>{throw new Error('rendered video is degenerate: median frame spatial std 0.0065');};
  await assert.rejects(executeAPICase(g.p,g.c,g.root,g.native,g.dir,degenerate.deps),/rendered video is degenerate/);
});
test('rendered keyframes bind first/last conditioning to the conditioned frame, H3 only',()=>{
  const c={declaredSourceBindings:[{family:'minimax-h3',model:{modelId:'imported_h3'}},{family:'ltx',model:{modelId:'imported_ltx'}}]};
  const bindings=[{projectId:'p',assetId:'a',file:'conditioning-0.png'},{projectId:'p',assetId:'b',file:'conditioning-1.png'},{projectId:'p',assetId:'r',file:'conditioning-2.png'}];
  const dir=path.resolve('case-dir');
  assert.deepEqual(renderedKeyframes(c,{payload:{model:'imported_h3',projectId:'p',sourceAssetId:'a',lastFrameAssetId:'b',referenceAssetIds:['r']}},bindings,dir),[{position:'first',assetId:'a',file:path.join(dir,'conditioning-0.png')},{position:'last',assetId:'b',file:path.join(dir,'conditioning-1.png')}]);
  assert.deepEqual(renderedKeyframes(c,{payload:{model:'imported_h3',projectId:'p',lastFrameAssetId:'b'}},bindings,dir).map(k=>k.position),['last']);
  assert.deepEqual(renderedKeyframes(c,{payload:{model:'imported_h3',projectId:'p',referenceAssetIds:['r']}},bindings,dir),[],'reference images are identity cues, not frames');
  assert.deepEqual(renderedKeyframes(c,{payload:{model:'imported_ltx',projectId:'p',sourceAssetId:'a'}},bindings,dir),[]);
  assert.throws(()=>renderedKeyframes(c,{payload:{model:'imported_h3',projectId:'other',sourceAssetId:'a'}},bindings,dir),/sourceAssetId keyframe has no retained conditioning binding/);
});
// sc-26691 (2026-10-30): the readback binds the queued NFE to the case's declared per-backend
// recipe (MLX 8 / CUDA 50 for the compatible-base cases), so a render at another step count fails.
test('readback refuses a job queued at other than its declared per-backend steps',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f);await executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps);
  const declared=f.c.declaredSourceBindings[0].sampling.steps;f.c.declaredSourceBindings[0].sampling.steps=declared===8?50:8;
  await assert.rejects(verifyAPIBindings(f.p,f.c,f.dir,fake.deps.decode,fake.deps.delta,{allowUnitFake:true}),new RegExp(`queued NFE differs from the declared ${f.c.backend} recipe`));
});
test('portable case evidence redecodes all retained outputs without publishing or rereading model/cache bytes',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f);await executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps);
  await assert.rejects(access(path.join(f.dir,'service')));const bundle=JSON.parse(await readFile(path.join(f.dir,'source-job-output.json'),'utf8'));
  const copied=path.join(f.root,'downloaded-case');await cp(f.dir,copied,{recursive:true});await rm(path.join(f.root,'services'),{recursive:true});await rm(bundle.build.binary);await rm(f.input);await rm(f.component);
  const r=await verifyAPIBindings(f.p,f.c,copied,fake.deps.decode,fake.deps.delta,{allowUnitFake:true,contentReadback:true});assert.equal(r.comparisons,1);
  await assert.rejects(verifyAPIBindings(f.p,f.c,copied,fake.deps.decode,fake.deps.delta,{contentReadback:true}),/unit_fake/);
});
test('backend readbacks bind both source identities, canonical cases and input hashes without a fixed population number',async t=>{
  const f=await fixture(t),p={...f.p,version:1,proof_kind:'unit_fake',nextAuthorizedAction:'Unit fake only; never dispatch models',cases:requiredCases().map(c=>({...c,command:['node','unit_fake'],timeoutSeconds:10,evidence:'evidence.json',inputs:[{path:c.backend==='cuda'?'D:\\unit_fake\\source':f.input,sha256:f.digest,role:'checkpoint',artifact:c.artifact}],loadHostBudgetBytes:1000,loadDeviceBudgetBytes:2000,minimumControlDelta:0.01,controlStream:'video',referenceRevision:inf,referenceCommand:['node','unit_fake'],referenceOutput:'reference.json',tolerance:{atol:0.01,rtol:0}}))};
  const r={kind:'backend-content-readback',proof_kind:'unit_fake',backend:'mlx',plan:p,planSha256:executionPlanDigest(p),verificationRunId:'unit_fake',verificationRunAttempt:'1',cases:p.cases.filter(c=>c.backend==='mlx').map(c=>({id:c.id,runId:'unit_fake',runAttempt:'1',planSha256:executionPlanDigest(p),executionSha256:f.digest,sourceInputs:c.inputs,verified:{files:[{path:'unit_fake.json',sha256:f.digest}]}}))};
  assert.throws(()=>validateBackendReadback(p,'mlx',r),/unit_fake/);assert.equal(validateBackendReadback(p,'mlx',r,{allowUnitFake:true}),r);
  for(const mutate of [v=>v.cases.pop(),v=>v.plan.inference=sw,v=>v.cases[0].sourceInputs[0].sha256=semantic]){const changed=structuredClone(r);mutate(changed);assert.throws(()=>validateBackendReadback(p,'mlx',changed,{allowUnitFake:true}));}
});
test('source-bound fixture adapter records actual assertions without fictional load/peak receipts',async t=>{
  const f=await fixture(t,'lifecycle','source-drift');f.c.command=['cargo','test','--manifest-path',path.join(f.root,'Cargo.toml'),'-p','sceneworks-core','--test','minimax_h3_import','--','unit_fake_assertion'];f.c.fixtureProof={kind:'source-bound-assertions'};
  const r=await executeFixture(f.p,f.c,f.root,f.native,f.dir,{proof_kind:'unit_fake',...devHost(f.root),runProcess:async(argv,options)=>{assert.equal(options.env.CARGO_TARGET_DIR,devHost(f.root).slot('sceneworks'),'the fixture runs in the SceneWorks checkout\'s dev-host slot');await writeFile(options.logPath,'test unit_fake_assertion ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored;\n');},hardware:async()=>({device:'unit_fake',driver:'unit_fake'})});
  assert.equal(r.proof.passed,1);assert.equal(r.evidence.proof_kind,'unit_fake');assert.ok(!r.evidence.metrics&&!r.evidence.runtimeIdentity);
});
test('self-contained restart campaign scenario creates baseline, restarts owned state and replays captured job',async t=>{
  const f=await fixture(t,'lifecycle','restart-replay');const s=buildScenario(f.c,f.parameters,[f.execution]);assert.equal(s.lifecycleActions.length,1);
  await writeFile(f.c.runtime.scenario,JSON.stringify(s));f.c.inputs.find(i=>i.role==='scenario').sha256=await hashFile(f.c.runtime.scenario);f.c.declaredSourceBindings=[f.execution];
  const fake=fakeRuntime(f),r=await executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps),bundle=JSON.parse(await readFile(path.join(f.dir,'source-job-output.json'),'utf8'));
  assert.equal(bundle.epochs.length,2);assert.equal(bundle.bindings.length,2);assert.equal(bundle.actions[0].kind,'restart');assert.ok(fake.calls.some(v=>v[0]==='request'&&v[1].endsWith('/duplicate')));assert.ok(fake.children.every(v=>v.exitCode()===0));assert.equal(r.evidence.metrics,undefined,'multi-process restart is not a fictional single-PID peak');
});
test('owned API startup waits through the bootstrap `starting` health state and refuses any other',async t=>{
  // The API binds a bootstrap health surface that reports `starting` until its readiness-critical
  // startup completes. The first real case read health once, caught `starting`, and failed.
  {const f=await fixture(t),fake=fakeRuntime(f,{health:['starting','starting','ok']});const service=await new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize();
   assert.ok(fake.calls.filter(c=>c[0]==='request'&&c[1]==='/api/v1/health').length>=3,'startup must poll health until ready');
   // The in-process utility worker (API process) must not share the GPU worker's registration id.
   const api=fake.children.find(c=>c.kind==='api'),worker=fake.children.find(c=>c.kind==='worker');
   assert.equal(api.env.SCENEWORKS_WORKER_ID,`${worker.env.SCENEWORKS_WORKER_ID}-utility`);await service.stop();}
  {const f=await fixture(t),fake=fakeRuntime(f,{health:['degraded']});await assert.rejects(new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize(),/starting or ok/);}
});
test('the owned service builds in the SceneWorks checkout\'s dev-host slot and a failed build keeps its log as evidence',async t=>{
  // A failed build's log must land in the uploaded case directory, so a failed build leaves evidence.
  const f=await fixture(t),fake=fakeRuntime(f);let target;
  const deps={...fake.deps,platform:'win32',runProcess:async(argv,options)=>{target=options.env.CARGO_TARGET_DIR;await writeFile(options.logPath,'error: nvcc failed\n',{flag:'wx'});throw new Error('case process failed');}};
  await assert.rejects(new OwnedService(f.p,f.c,f.root,f.native,f.dir,deps).build(),/case process failed/);
  assert.equal(target,devHost(f.root).slot('sceneworks'),'SW-F366 E4: the build folder is the checkout\'s dev-host slot, never a run-private folder');
  assert.equal(await readFile(path.join(f.dir,'service-build.log'),'utf8'),'error: nvcc failed\n');
});
test('a campaign cargo launch takes the dev-host slot of the workspace it builds, else cargo\'s default, never a caller\'s folder',()=>{
  const root=path.join(os.tmpdir(),'unit_fake-campaign-cargo'),slots=devHost(root),base={CARGO_TARGET_DIR:path.join(root,'private-target'),KEEP:'1'}; // dev-host: allow-path test fixture: a caller's folder the launch must drop
  assert.deepEqual(campaignCargoEnv(base,path.join(root,'inference'),'inference',slots),{KEEP:'1',CARGO_TARGET_DIR:slots.slot('inference')}); // dev-host: allow-path test fixture
  assert.deepEqual(campaignCargoEnv(base,path.join(root,'sw'),'sceneworks',slots),{KEEP:'1',CARGO_TARGET_DIR:slots.slot('sceneworks')}); // dev-host: allow-path test fixture
  assert.deepEqual(campaignCargoEnv(base,path.join(root,'sw'),'sceneworks',{env:{},cargoExec:()=>assert.fail('no dev-host call without DEV_HOST_ROOT')}),{KEEP:'1'});
});
test('a native comparison binary is accepted only below the build folder its build recorded',()=>{
  const slot=path.join(os.tmpdir(),'dev-host','build','inference','slot-0');
  assert.equal(assertOwnedNativeBinary(slot,path.join(slot,'debug','deps','integration-x')),path.join(slot,'debug','deps','integration-x'));
  for(const foreign of [path.join(os.tmpdir(),'dev-host','build','inference','slot-1','x'),path.join(slot,'..','x'),path.join(os.tmpdir(),'x')])assert.throws(()=>assertOwnedNativeBinary(slot,foreign),/escapes/);
  for(const unrecorded of [undefined,'relative/slot'])assert.throws(()=>assertOwnedNativeBinary(unrecorded,path.join(slot,'x')),/build folder must be recorded/);
});
test('a crashed owned API still gets its worker and guardian a graceful shutdown request',async t=>{
  // The MLX API aborted on a stack overflow mid-import. drain() could not reach it, stop() threw
  // before any shutdown request, and the live worker/guardian held the lane open for hours.
  const f=await fixture(t),fake=fakeRuntime(f);const service=await new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize();
  service.jobs.add('import-1');fake.children.find(c=>c.kind==='api').close();
  await assert.rejects(service.stop(),/not owned|listener|equal/);
  const worker=fake.children.find(c=>c.kind==='worker'),guardian=fake.children.find(c=>c.kind==='guardian');
  assert.ok(fake.calls.some(c=>c[0]==='signal'&&c[1]==='worker'),'worker must get its graceful SIGTERM');
  assert.ok(fake.calls.some(c=>c[0]==='end'&&c[1]==='guardian'),'guardian must get its stdin end');
  assert.equal(worker.exitCode(),0);assert.equal(guardian.exitCode(),0);
  const exits=JSON.parse(await readFile(path.join(f.dir,`exits-${service.generation}.json`),'utf8'));assert.ok(exits.drainError);
});
// A virtual clock that only advances when the harness sleeps, so hour-scale bounds run instantly.
function virtualClock(start=1_800_000_000_000){const clock={t:start,now:()=>clock.t,sleep:async ms=>{clock.t+=ms;await new Promise(resolve=>setImmediate(resolve));}};return clock;}
// The engine wedges mid-step and never observes the cancel (MLX run 40797515762): the job stays
// `running` and the cancel POST only acknowledges.
function wedgeJob(fake,id){fake.jobs.set(id,{id,status:'running',payload:{modelId:'imported_unit_fake'}});const inner=fake.deps.fetch;fake.deps.fetch=async(url,options)=>{if(url.pathname===`/api/v1/jobs/${id}/cancel`){fake.calls.push(['request',url.pathname,options.method]);return {status:200,text:async()=>JSON.stringify(fake.jobs.get(id))};}return inner(url,options);};}
test('the drain bound is the worker-advertised stall budget for that job, not a fixed guess',()=>{
  const event=(jobId,stallSeconds,preStepStallSeconds)=>({timestamp:'t',level:'INFO',fields:{event:STALL_BUDGET_EVENT,jobId,engine:'minimax_h3',stallSeconds,preStepStallSeconds,basis:'minimax_h3_packed_sequence'}});
  const events=[event('other',14400,28800),{fields:{event:'unrelated',jobId:'job-1'}},event('job-1',2940,5640)];
  assert.deepEqual(advertisedStallBudget(events,'job-1'),{stallSeconds:2940,preStepStallSeconds:5640,basis:'minimax_h3_packed_sequence'});
  assert.equal(advertisedStallBudget(events,'absent'),null);
  assert.equal(advertisedStallBudget([{fields:{event:STALL_BUDGET_EVENT,jobId:'job-1',stallSeconds:'n/a',preStepStallSeconds:1}}],'job-1'),null,'an unreadable budget is not a budget');
  // The widest window the worker can still be inside, plus its own stall grace and headroom.
  assert.equal(cancelDrainBoundMs({stallSeconds:2940,preStepStallSeconds:5640}),(5640+WORKER_VIDEO_STALL_GRACE_SECONDS+60)*1000);
  assert.equal(cancelDrainBoundMs({stallSeconds:600,preStepStallSeconds:600}),(600+WORKER_VIDEO_STALL_GRACE_SECONDS+60)*1000);
  assert.equal(cancelDrainBoundMs(null),DEFAULT_CANCEL_DRAIN_SECONDS*1000,'no advertisement (queued/import job) keeps the prompt default');
  assert.equal(cancelDrainBoundMs({stallSeconds:0,preStepStallSeconds:0}),DEFAULT_CANCEL_DRAIN_SECONDS*1000,'never shorter than the default');
});
test('a cancelled job that turns terminal after 20 min is drained, not abandoned at 120 s',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f),clock=virtualClock();fake.deps.now=clock.now;fake.deps.sleep=clock.sleep;
  const service=await new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize();
  wedgeJob(fake,'slow');service.jobs.add('slow');
  fake.children.find(c=>c.kind==='worker').append({fields:{event:STALL_BUDGET_EVENT,jobId:'slow',stallSeconds:2940,preStepStallSeconds:5640,basis:'minimax_h3_packed_sequence'}});
  const start=clock.now();const inner=fake.deps.fetch;fake.deps.fetch=async(url,options)=>{if(clock.now()-start>=20*60000)fake.jobs.get('slow').status='canceled';return inner(url,options);};
  await service.stop();
  assert.equal(fake.jobs.get('slow').status,'canceled');assert.ok(clock.now()-start>=20*60000);
  const bound=JSON.parse(await readFile(path.join(f.dir,CASE_SHUTDOWN_BOUND_FILE),'utf8'));
  assert.equal(bound.pid,process.pid);assert.equal(bound.jobId,'slow');assert.equal(bound.source,'worker-advertised-stall-budget');
  assert.equal(bound.deadlineMs,Date.parse(bound.cancelRequestedAt)+cancelDrainBoundMs(bound.budget)+postDrainShutdownMs());
  assert.ok(fake.children.every(c=>c.exitCode()===0));
});
test('a job that ignores cancel past the advertised budget still gets the owned graceful shutdown',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f,{signalWhileActive:true}),clock=virtualClock();fake.deps.now=clock.now;fake.deps.sleep=clock.sleep;
  const service=await new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize();
  wedgeJob(fake,'stuck');service.jobs.add('stuck');
  const start=clock.now();
  // The worker advertises its budget once the engine run starts, here after the cancel was posted.
  const inner=fake.deps.fetch;let advertised=false;fake.deps.fetch=async(url,options)=>{if(!advertised&&url.pathname.endsWith('/stuck/cancel')){advertised=true;fake.children.find(c=>c.kind==='worker').append({fields:{event:STALL_BUDGET_EVENT,jobId:'stuck',stallSeconds:600,preStepStallSeconds:2700,basis:'minimax_h3_baseline'}});}return inner(url,options);};
  await assert.rejects(service.stop(),/did not reach a terminal state within 2820 s \(the worker's advertised stall budget: 600 s per step, 2700 s before the first step/);
  const waited=clock.now()-start;assert.ok(waited>=2820000&&waited<2820000+60000,`drain waited ${waited} ms`);
  assert.ok(fake.calls.some(c=>c[0]==='signal'&&c[1]==='worker'),'owned worker gets its graceful SIGTERM');
  assert.ok(fake.calls.some(c=>c[0]==='end'&&c[1]==='guardian'),'owned guardian gets its stdin end');
  assert.ok(fake.children.every(c=>c.exitCode()===0),'no owned child outlives the case process');
  const exits=JSON.parse(await readFile(path.join(f.dir,`exits-${service.generation}.json`),'utf8'));assert.match(exits.drainError,/advertised stall budget/);
  assert.ok(service.stopped);await service.stop();
});
test('the drain is capped so the owned shutdown ends before the case hard deadline',async t=>{
  // Windows: the parent's last-resort kill takes the owned services down with the case process,
  // so the case process must finish its own graceful shutdown before the hard deadline.
  const f=await fixture(t),fake=fakeRuntime(f,{signalWhileActive:true}),clock=virtualClock();fake.deps.now=clock.now;fake.deps.sleep=clock.sleep;
  fake.deps.hardDeadlineMs=clock.now()+postDrainShutdownMs()+600000;
  const service=await new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize();
  wedgeJob(fake,'capped');service.jobs.add('capped');fake.children.find(c=>c.kind==='worker').append({fields:{event:STALL_BUDGET_EVENT,jobId:'capped',stallSeconds:600,preStepStallSeconds:2700,basis:'minimax_h3_baseline'}});
  const start=clock.now();
  await assert.rejects(service.stop(),/within 600 s \(the worker's advertised stall budget[^)]*\), capped so the owned shutdown ends before the case's hard deadline/);
  assert.ok(clock.now()-start<=600000+5000);
  assert.equal(JSON.parse(await readFile(path.join(f.dir,CASE_SHUTDOWN_BOUND_FILE),'utf8')).deadlineMs,fake.deps.hardDeadlineMs,'the recorded bound never exceeds the hard deadline');
  assert.ok(fake.calls.some(c=>c[0]==='signal'&&c[1]==='worker'));assert.ok(fake.children.every(c=>c.exitCode()===0));
});
test('every stuck job is cancelled before any wait, under one drain deadline',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f,{signalWhileActive:true}),clock=virtualClock();fake.deps.now=clock.now;fake.deps.sleep=clock.sleep;
  const service=await new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize();
  wedgeJob(fake,'first');wedgeJob(fake,'second');service.jobs.add('first');service.jobs.add('second');const start=clock.now();
  await assert.rejects(service.stop(),/cooperative cancel of owned job first, second did not reach a terminal state within 120 s/);
  assert.ok(clock.now()-start<130000,'one shared bound, not one per job in sequence');
  const cancels=fake.calls.filter(c=>c[0]==='request'&&c[1].endsWith('/cancel')).map(c=>c[1]);assert.deepEqual(cancels,['/api/v1/jobs/first/cancel','/api/v1/jobs/second/cancel']);
  assert.deepEqual(JSON.parse(await readFile(path.join(f.dir,CASE_SHUTDOWN_BOUND_FILE),'utf8')).jobIds,['first','second']);
});
test('a shutdown-bound write failure is retried and never aborts the drain',async t=>{
  for(const [code,failures,recorded] of [['EBUSY',2,true],['EPERM',99,false]]){
    const f=await fixture(t),fake=fakeRuntime(f),clock=virtualClock();fake.deps.now=clock.now;fake.deps.sleep=clock.sleep;let attempts=0;
    fake.deps.writeBound=async()=>{if(++attempts<=failures)throw Object.assign(new Error(`${code}: rename`),{code});};
    const service=await new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize();
    fake.jobs.set('job',{id:'job',status:'running',payload:{}});service.jobs.add('job');
    await service.stop();assert.equal(fake.jobs.get('job').status,'canceled');assert.equal(attempts,recorded?3:5,code);
  }
});
test('an owned child that never exits is bounded; the others still get their shutdown request',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f);fake.deps.exitBoundMs=50;
  const service=await new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize();
  const worker=fake.children.find(c=>c.kind==='worker');worker.signal=s=>{fake.calls.push(['signal','worker',worker.pid,s]);}; // A wedged Metal job ignores SIGTERM.
  const started=Date.now();await assert.rejects(service.stop(),/owned graceful exit timeout after 50 ms/);assert.ok(Date.now()-started<5000);
  assert.ok(fake.calls.some(c=>c[0]==='end'&&c[1]==='guardian'));assert.equal(fake.children.find(c=>c.kind==='api').exitCode(),0);
  assert.equal(JSON.parse(await readFile(path.join(f.dir,`exits-${service.generation}.json`),'utf8')).workerExit.code,null);
});
test('without an advertised budget the drain keeps the prompt default bound and still shuts down',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f,{signalWhileActive:true}),clock=virtualClock();fake.deps.now=clock.now;fake.deps.sleep=clock.sleep;
  const service=await new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize();
  wedgeJob(fake,'import-stuck');service.jobs.add('import-stuck');const start=clock.now();
  await assert.rejects(service.stop(),/within 120 s \(no advertised stall budget/);assert.ok(clock.now()-start<180000);
  assert.ok(fake.calls.some(c=>c[0]==='signal'&&c[1]==='worker'));assert.equal(JSON.parse(await readFile(path.join(f.dir,CASE_SHUTDOWN_BOUND_FILE),'utf8')).source,'default-cancel-bound');
});
test('a real owned child that dies by signal reports as exited',{skip:process.platform==='win32'},async t=>{
  const dir=await mkdtemp(path.join(os.tmpdir(),'sc26691-signal-'));t.after(()=>rm(dir,{recursive:true,force:true}));
  const child=spawnOwned([process.execPath,'-e',"process.kill(process.pid,'SIGABRT')"],process.env,dir,path.join(dir,'child.log'));
  assert.equal((await child.exit()).signal,'SIGABRT');assert.equal(child.exitCode(),'SIGABRT');
});
test('foreign listener is never contacted or signalled',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f,{wrongListener:true});
  await assert.rejects(new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize(),/not owned/);
  assert.equal(fake.calls.filter(c=>c[0]==='request').length,0);assert.equal(fake.calls.filter(c=>c[0]==='signal').length,0);
  assert.ok(fake.children.every(c=>c.exitCode()===0));
});
test('exact cached HF imports preserve real API lineage and refuse absent private snapshot bytes before transport',async t=>{
  const f=await fixture(t),repo='unit_fake/model',revision=inf,file='model.safetensors';f.c.runtime.seedFiles=[{input:f.input,destination:`hf/hub/models--unit_fake--model/snapshots/${revision}/${file}`,mode:'hardlink'}];
  const fake=fakeRuntime(f),service=await new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize(),step={method:'POST',path:'/api/v1/models/import',body:{modelId:f.execution.model.modelId,licenseAcknowledged:true,source:{kind:'huggingFace',repo,revision,files:[file]},expectedSha256:f.digest}};
  await service.checkStep(step,{});assert.equal(fake.calls.filter(v=>v[0]==='request'&&v[1]==='/api/v1/models/import').length,0);
  await assert.rejects(service.checkStep({...step,body:{...step.body,source:{...step.body.source,files:['absent.safetensors']}}},{}));assert.equal(await hashFile(f.input),f.digest);await service.stop();
});
test('owner tampering and binary replacement refuse further transport',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f);const service=await new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize();
  const original=await readFile(service.ownerPath,'utf8');await writeFile(service.ownerPath,JSON.stringify({token:'foreign',pid:process.pid}));
  await assert.rejects(service.request('GET','/api/v1/health'));await writeFile(service.ownerPath,original);
  await writeFile(service.binary,'replaced');await assert.rejects(service.request('GET','/api/v1/health'));await writeFile(service.binary,'unit_fake binary, never executable');await service.stop();
});
test('restart only closes owned processes after actual cooperative job cancellation',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f);const service=await new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize();
  fake.jobs.set('owned-active',{id:'owned-active',status:'running',payload:{modelId:'imported_unit_fake'}});service.jobs.add('owned-active');
  await service.action({kind:'restart'},{});assert.equal(service.epochs.length,2);assert.equal(fake.jobs.get('owned-active').status,'canceled');
  const cancel=fake.calls.findIndex(v=>v[0]==='request'&&v[1].endsWith('/cancel')),signal=fake.calls.findIndex(v=>v[0]==='signal');assert.ok(cancel>=0&&signal>cancel);await service.stop();
  assert.ok(fake.children.every(c=>c.exitCode()===0));
});
test('filesystem interruption only replaces a hashed seeded private copy, preserving original and backup',async t=>{
  const f=await fixture(t),replacement=path.join(f.root,'replacement');await writeFile(replacement,'unit_fake replacement');const hash=await hashFile(replacement);f.c.inputs.push({path:replacement,sha256:hash,role:'mutation-input'});f.c.runtime.seedFiles=[{input:f.input,destination:'data/private/model.safetensors'}];
  const fake=fakeRuntime(f),service=await new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize();
  const r=await service.action({kind:'replace-owned-source',path:'data/private/model.safetensors',expectedSha256:f.digest,replacement,replacementSha256:hash},{});
  assert.equal(await hashFile(f.input),f.digest);assert.equal(await hashFile(r.backup),f.digest);assert.equal(await hashFile(r.target),hash);
  await assert.rejects(service.action({kind:'replace-owned-source',path:'../outside',expectedSha256:f.digest,replacement,replacementSha256:hash},{}));await service.stop();
});
test('case-specific preload import proof has no invented successful native load or zero peak',async t=>{
  const f=await fixture(t,'lifecycle','cancel'),fake=fakeRuntime(f);
  const r=await executeAPICase(f.p,f.c,f.root,f.native,f.dir,{...fake.deps,sample:async()=>{throw new Error('no native device initialized');}});
  assert.equal(r.evidence.proof_kind,'unit_fake');assert.ok(!r.evidence.runtimeIdentity);assert.equal(r.evidence.metrics,undefined);assert.equal(r.evidence.av,undefined);
});
test('media binding refuses path/symlink escape outside the owned project',async t=>{
  const f=await fixture(t),owned=path.join(f.root,'owned'),project=path.join(owned,'data','project');await mkdir(project,{recursive:true});const outside=path.join(f.root,'outside.mp4');await writeFile(outside,'unit_fake outside');await symlink(outside,path.join(project,'escape.mp4'));
  const service={runDir:owned,request:async(method,route)=>route.includes('/assets/')?{id:'asset',projectId:'project',type:'video',file:{path:'escape.mp4'}}:{id:'project',path:project}};
  await assert.rejects(bindCompletedMedia(service,{id:'job',status:'completed',projectId:'project',payload:{},result:{assetIds:['asset']}},f.dir,'escape',async()=>({proof_kind:'unit_fake'})),/owned/);
});
test('native load normalizer rejects stock checkpoint, wrong job and unverified sources',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f),r=await executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps);
  const event=r.evidence.loadEvent,job={id:r.evidence.completedJob.id,status:'completed'};assert.equal(loadIdentity(event,job,f.c.inputs).checkpointSha256,f.digest);
  const wrong=structuredClone(event);wrong.identity.sourceFiles[0].sha256=semantic;assert.throws(()=>loadIdentity(wrong,job,f.c.inputs));assert.throws(()=>loadIdentity(event,{...job,id:'wrong'},f.c.inputs));
});
test('CUDA observed bound and MLX fresh post-case cumulative counter retain honest attribution',async t=>{
  const f=await fixture(t),service={epochs:[{workerPid:12345}],worker:{pid:12345},c:{backend:'cuda'}};let n=0;
  const observations=new ProcessObservations(service,{intervalMs:1,sleepImpl:pause,sample:async()=>({at:new Date().toISOString(),pid:12345,host:10,device:20+ ++n,method:'sampled-device-used',deviceId:'unit_fake_device'})}).start();await pause();
  const metrics=await observations.finish();validatePeakMetrics(metrics,{backend:'cuda',loadHostBudgetBytes:1000,loadDeviceBudgetBytes:1000});assert.equal(metrics.observations.device.attribution.includesOtherProcesses,true);assert.ok(metrics.observations.loadDevice.bounds.includes('observed-device-global-bound'));
  assert.equal(metrics.loadDevicePeakBytes,metrics.devicePeakBytes);
});
test('missing device initialization preserves real-shaped host loading samples, never substitutes zero',async()=>{
  const service={epochs:[{workerPid:12345}],worker:{pid:12345},jobs:new Set(),c:{backend:'mlx',loadHostBudgetBytes:10000,loadDeviceBudgetBytes:10000}};let n=0;
  const observations=new ProcessObservations(service,{intervalMs:1,sleepImpl:pause,sample:async()=>({at:new Date().toISOString(),pid:12345,host:++n===1?999:10,device:n===1?null:20,deviceUnavailable:n===1?'not initialized':undefined,deviceCounterAt:new Date().toISOString(),method:'mlx-allocator-cumulative-high-water',deviceId:'unit_fake_device'})}).start();await pause();const metrics=await observations.finish();
  assert.equal(metrics.hostPeakBytes,999);assert.equal(metrics.devicePeakBytes,20);assert.ok(metrics.observations.device.samples.every(s=>s.bytes===20));assert.ok(observations.gaps.length>0);
});
test('explicit campaign RSS bound requests cooperative cancellation, never a native process kill',async()=>{
  const calls=[];let status='running';const service={epochs:[{workerPid:12345}],worker:{pid:12345},jobs:new Set(['owned']),c:{backend:'cuda',loadHostBudgetBytes:5,loadDeviceBudgetBytes:1000},request:async(method,route)=>{calls.push([method,route]);if(method==='POST')status='canceled';return {id:'owned',status};}};
  const observations=new ProcessObservations(service,{intervalMs:1,sleepImpl:pause,sample:async()=>({at:new Date().toISOString(),pid:12345,host:10,device:20,method:'sampled-device-used',deviceId:'unit_fake_device'})}).start();await pause();await assert.rejects(observations.finish(),/bound exceeded/);
  assert.equal(status,'canceled');assert.deepEqual(calls,[['GET','/api/v1/jobs/owned'],['POST','/api/v1/jobs/owned/cancel']]);assert.ok(observations.budgetExceeded);
});
test('contrasts hold complete creative configuration and bind only the adapters actually requested',()=>{
  const base={model:'imported_unit_fake',seed:42,width:576,height:320,advanced:{steps:4,schedulerShift:12},loras:[{id:'turbo'},{id:'lokr'}]};
  const changed={...structuredClone(base),loras:[{id:'turbo'}]};assertControlledConfiguration(base,changed,['loras']);
  changed.advanced.steps=1;assert.throws(()=>assertControlledConfiguration(base,changed,['loras']));assert.throws(()=>assertControlledConfiguration(base,changed,['advanced']));
  assert.deepEqual(requestedAdapterBindings([{id:'turbo',sha256:'t'},{id:'lokr',sha256:'l'}],[{id:'turbo'}]),[{id:'turbo',sha256:'t'}]);
});
test('private environment isolates cache/config/credentials while preserving device restrictions',()=>{
  const env=privateEnvironment('/unit_fake_owned',{port:43210,gpuId:'unit_fake',backend:'mlx'},'task-generated-token');
  assert.equal(env.HF_HOME,path.join('/unit_fake_owned','hf'));assert.equal(env.SCENEWORKS_RUN_UTILITY_INPROCESS,'1','the API utility pool is the only worker that claims imports');assert.equal(env.SCENEWORKS_MLX_REQUIRED,'1');assert.equal(env.SCENEWORKS_CANDLE_REQUIRED,undefined);assert.ok(!Object.hasOwn(env,'HF_TOKEN'));assert.equal(env.HF_HUB_OFFLINE,'1');assert.equal(env.SCENEWORKS_ACCESS_TOKEN,'task-generated-token');
});
test('the service binary is owned by the build folder its build recorded, not the output root (sc-26691)',()=>{
  // CUDA run 40855384972: the release build landed outside the deep output root, and a readback that
  // confined it to that root refused its own binary. The readback confines it to the recorded folder.
  const w=path.win32,slot=w.join('D:\\','dev-host','hosts','unit_fake','build','sceneworks','k','slot-0'); // dev-host: allow-path test fixture
  const p={output:w.join('D:\\','sc26691-campaign','sc26691-private','40855384972-1-bootstrap-ae69ef7b2928922370528f832c062c628f1a76b4'),sceneworks:sw,inference:inf},c={backend:'cuda'}; // dev-host: allow-path test fixture
  const layout=serviceBuildLayout(p,c,'win32',slot);
  assert.equal(layout.target,slot);
  assert.equal(layout.binary,w.join(slot,'release','sceneworks-rust-api.exe'));
  assert.ok(w.relative(p.output,layout.binary).startsWith('..'),'the binary is NOT below the output root, so that root cannot own it');
  assert.equal(assertOwnedServiceBinary(p,c,layout.binary,'win32',slot).target,slot);
  for(const foreign of [
    w.join(slot,'debug','sceneworks-rust-api.exe'),
    w.join(slot,'..','slot-1','release','sceneworks-rust-api.exe'),
    `${slot}\\..\\elsewhere\\sceneworks-rust-api.exe`,
    w.join(p.output,'sceneworks-rust-api.exe'),
  ])assert.throws(()=>assertOwnedServiceBinary(p,c,foreign,'win32',slot),/owned build binary|below owned directory/,foreign);
  // A receipt from before SW-7132 records no folder: only its legacy <buildRoot>\target binary is owned.
  assert.throws(()=>assertOwnedServiceBinary(p,c,layout.binary,'win32',undefined),/owned build binary/,'a legacy receipt does not own a slot binary');
  const legacy=serviceBuildLayout(p,c,'win32',undefined);
  assert.equal(legacy.target,w.join(legacy.buildRoot,'target')); // dev-host: allow-path test fixture: legacy receipt layout
  assert.equal(assertOwnedServiceBinary(p,c,legacy.binary,'win32',undefined).target,legacy.target);
  assert.throws(()=>serviceBuildLayout(p,c,'win32','relative\\target'),/absolute service build folder required/); // dev-host: allow-path test fixture: legacy receipt layout
  // POSIX (MLX lane / unit_fake): the same derivation, from the recorded folder.
  const posix=serviceBuildLayout({...p,output:'/runs/out'},{backend:'mlx'},'darwin','/slots/sceneworks/slot-0');
  assert.equal(posix.binary,path.join('/slots/sceneworks/slot-0','release','sceneworks-rust-api'));
  assert.equal(posix.buildRoot,path.join('/runs/out',`service-build-${sw}-${inf}-mlx`));
});
test('the owned-exit bound strictly exceeds the service shutdown grace it hands the service (sc-26691)',()=>{
  // The API may spend its connection drain plus the whole utility-pool grace before exiting, and the
  // GPU worker the whole grace winding a job down: a bound equal to the grace timed out on a
  // shutdown the service was still entitled to (runs 40643143319, 40779212245).
  const env=privateEnvironment('/unit_fake_owned',{port:43210,gpuId:'1',backend:'cuda'},'unit_fake_token');
  const grace=Number(env.SCENEWORKS_WORKER_SHUTDOWN_TIMEOUT_SECONDS);
  assert.equal(grace,SERVICE_SHUTDOWN_GRACE_SECONDS,'the env grace and the bound derive from one constant');
  assert.ok(ownedExitBoundMs()>(grace+API_CONNECTION_DRAIN_SECONDS)*1000,'bound must exceed drain + grace');
  assert.ok(ownedExitBoundMs(10)>(10+API_CONNECTION_DRAIN_SECONDS)*1000,'derived for any grace');
  assert.ok(ownedExitBoundMs(10)<ownedExitBoundMs(300));
  assert.throws(()=>ownedExitBoundMs(0));
});
test('root-selected compiler reaches private child environments without inheriting credentials',()=>{
  const previous=process.env.RUSTUP_TOOLCHAIN;process.env.RUSTUP_TOOLCHAIN='9.8.7';
  try{const env=privateEnvironment('/unit_fake_owned',{port:43210,gpuId:'1',backend:'cuda'},'unit_fake_token');assert.equal(env.RUSTUP_TOOLCHAIN,'9.8.7');assert.equal(env.SCENEWORKS_CANDLE_REQUIRED,'1');assert.equal(env.SCENEWORKS_CANDLE_UNSUPPORTED_MODE,'enforce');assert.equal(env.SCENEWORKS_MLX_REQUIRED,undefined);assert.ok(!Object.hasOwn(env,'HF_TOKEN'));}
  finally{if(previous===undefined)delete process.env.RUSTUP_TOOLCHAIN;else process.env.RUSTUP_TOOLCHAIN=previous;}
});
test('CUDA receipt binds PCI-ordered physical device 1 rather than NVML index 1 using only fake inventory',async()=>{
  const csv='0, GPU-unit_fake-high, 00000000:41:00.0, unit_fake_high, unit_fake_driver\n1, GPU-unit_fake-low, 00000000:01:00.0, unit_fake_low, unit_fake_driver\n';
  const env={CUDA_DEVICE_ORDER:'PCI_BUS_ID',CUDA_VISIBLE_DEVICES:'1',SCENEWORKS_GPU_ID:'1'},calls=[];
  const exec=async(command,args)=>{calls.push([command,args]);return{stdout:csv};};
  const value=await hardware('cuda','GPU-unit_fake-high',{env,exec});assert.equal(value.cuda.selectedPhysicalDevice.nvmlIndex,0);assert.equal(value.cuda.selectedPhysicalDevice.uuid,'GPU-unit_fake-high');assert.equal(calls[0][0],'nvidia-smi');assert.ok(calls[0][1].includes('--query-gpu=index,uuid,pci.bus_id,name,driver_version'));
  await assert.rejects(hardware('cuda','GPU-unit_fake-low',{env,exec}),/manual physical device 1/);
  for(const bad of [{...env,CUDA_VISIBLE_DEVICES:'0'},{...env,CUDA_DEVICE_ORDER:'FASTEST_FIRST'},{...env,SCENEWORKS_GPU_ID:'0'}])await assert.rejects(hardware('cuda','GPU-unit_fake-high',{env:bad,exec}),/manual CUDA proof/);
});
test('assembled CUDA hardware accepts exact GPU1 UUID visibility and rejects mismatched request or inventory',async()=>{
  const low='GPU-00000000-0000-0000-0000-000000000000',high='GPU-11111111-1111-1111-1111-111111111111';
  const env={CUDA_DEVICE_ORDER:'PCI_BUS_ID',CUDA_VISIBLE_DEVICES:high,SCENEWORKS_GPU_ID:'1'};
  const rows=[`0, ${high}, 00000000:41:00.0, unit_fake_high, unit_fake_driver`,`1, ${low}, 00000000:01:00.0, unit_fake_low, unit_fake_driver`];
  for(const csv of [rows.join('\n'),[...rows].reverse().join('\n')]){
    const exec=async()=>({stdout:csv});
    const observed=await hardware('cuda',high,{env,exec});assert.equal(observed.cuda.cudaVisibleDevices,high);assert.equal(observed.cuda.selectedPhysicalDevice.nvmlIndex,0);
    await assert.rejects(hardware('cuda',low,{env,exec}),/manual physical device 1/);
    await assert.rejects(hardware('cuda',high,{env:{...env,CUDA_VISIBLE_DEVICES:low},exec}),/PCI-ordered physical device 1/);
    await assert.rejects(hardware('cuda',high,{env,exec:async()=>({stdout:rows[1]})}),/missing physical CUDA device 1/);
  }
});
test('native unknown source size stays unknown while a real zero-byte size stays zero',()=>{assert.equal(observedSourceBytes(undefined),null);assert.equal(observedSourceBytes(null),null);assert.equal(observedSourceBytes('None'),null);assert.equal(observedSourceBytes(0),0);assert.equal(observedSourceBytes('0'),0);assert.equal(observedSourceBytes(1024),1024);});
async function coldCancelFake(t){
  const f=await fixture(t,'lifecycle','generation-source-prep-cancel');
  // An actual source larger than one cold checkpoint: the partial reading must be meaningful.
  const bytes=Buffer.alloc(3*SOURCE_PREP_CHUNK_BYTES+4093);for(let i=0;i<bytes.length;i++)bytes[i]=(i*31+7)&0xff;
  await writeFile(f.input,bytes);
  const digest=await hashFile(f.input);f.digest=digest;f.execution.model.sha256=digest;
  for(const subject of f.execution.licenseAuthority.subjects)if(subject.role==='source')subject.sha256=digest;
  f.c.inputs.find(input=>input.role==='checkpoint').sha256=digest;
  await replaceScenario(f,f.c,[f.execution]);
  const fake=fakeRuntime(f),result=await executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps);
  return {f,fake,result,receiptName:result.evidence.sourceCancelReceipt,dir:f.dir};
}
async function copyCase(dir,name){
  const target=`${dir}-${name}`;await cp(dir,target,{recursive:true});return target;
}
async function editReceipt(dir,mutate){
  const name=(await readdirNames(dir)).find(v=>v.startsWith('source-cancel-')&&v.endsWith('.json')&&v!=='source-cancel-actions.json');
  const file=path.join(dir,name),receipt=JSON.parse(await readFile(file,'utf8'));mutate(receipt);await writeFile(file,JSON.stringify(receipt,null,2)+'\n');return {receipt,name};
}
async function readdirNames(dir){const {readdir}=await import('node:fs/promises');return readdir(dir);}
async function editRetained(dir,predicate,mutate){
  const lifecycle=JSON.parse(await readFile(path.join(dir,'service-lifecycle.json'),'utf8'));
  for(const epoch of lifecycle.epochs){const file=path.join(dir,`worker-${epoch.epoch}.log`);const lines=(await readFile(file,'utf8')).split('\n').map(line=>{try{const value=JSON.parse(line);if(predicate(value)){mutate(value);return JSON.stringify(value);}return line;}catch{return line;}});await writeFile(file,lines.join('\n'));}
}
async function appendRetained(dir,event){
  const lifecycle=JSON.parse(await readFile(path.join(dir,'service-lifecycle.json'),'utf8'));
  const file=path.join(dir,`worker-${lifecycle.epochs.at(-1).epoch}.log`);await writeFile(file,(await readFile(file,'utf8'))+JSON.stringify(event)+'\n');
}
test('cold generation source-preparation cancellation binds retained partial bytes, joined teardown and lease release',async t=>{
  const {f,fake,result,receiptName,dir}=await coldCancelFake(t);
  assert.equal(result.evidence.proof_kind,'unit_fake');
  assert.ok(receiptName&&receiptName.startsWith('source-cancel-'));
  assert.equal(result.evidence.av,undefined);assert.equal(result.evidence.runtimeIdentity,undefined);assert.equal(result.evidence.metrics,undefined);
  const verified=await verifyGenerationSourcePrepCancel(f.p,f.c,dir,{allowUnitFake:true,receiptName});
  assert.equal(verified.checkpointSha256,f.digest);assert.equal(verified.sourceBytes,3*SOURCE_PREP_CHUNK_BYTES+4093);
  assert.equal(verified.partialBytes,SOURCE_PREP_CHUNK_BYTES);assert.ok(verified.elapsedMs<30000);
  assert.equal(result.evidence.runtimeBindings,'source-job-output.json');const sourceVerification=await verifyAPIBindings(f.p,f.c,dir,fake.deps.decode,fake.deps.delta,{allowUnitFake:true});assert.equal(sourceVerification.nativeClosures,0);assert.deepEqual(sourceVerification.jobs,[]);
  const actualReceipt=JSON.parse(await readFile(path.join(dir,receiptName),'utf8'));assert.ok(Date.parse(actualReceipt.sourceAudit.auditedAt)>=Date.parse(actualReceipt.terminal.acknowledgedAt));assert.ok(actualReceipt.generationJob.payload.generationSetId,'actual queued canonical enrichment must not be mistaken for raw request bytes');
  const wrongRole=structuredClone(f.c);for(const input of wrongRole.inputs)if(input.role==='checkpoint')input.role='component';await assert.rejects(verifyGenerationSourcePrepCancel(f.p,wrongRole,dir,{allowUnitFake:true,receiptName}),/checkpoint-role input/);
  await assert.rejects(verifyGenerationSourcePrepCancel(f.p,f.c,dir,{receiptName}),/unit_fake/);
  await assert.rejects(verifyGenerationSourcePrepCancel(f.p,f.c,dir,{allowUnitFake:true}),/receipt is required/);
  // Free label/receipt dictionaries never certify the case.
  const wrong=structuredClone(await JSON.parse(await readFile(path.join(dir,receiptName),'utf8')));wrong.observation={state:'passed'};
  await writeFile(path.join(f.root,'free-receipt.json'),JSON.stringify(wrong));
  await assert.rejects(verifyGenerationSourcePrepCancel(f.p,f.c,f.root,{allowUnitFake:true,receiptName:'free-receipt.json'}),/actual native artifact observer/);
});
test('cold generation source-preparation cancellation fails loudly on every substituted or missed field',async t=>{
  const {f,receiptName,dir}=await coldCancelFake(t);
  const reading=value=>value.event==='artifact_seal_hash_progress'&&value.state==='Reading';
  const cases=[
    ['missing observation',async d=>{await editReceipt(d,r=>delete r.observation);},/actual partial ColdContentRead observation required/],
    ['zero bytes',async d=>{await editReceipt(d,r=>{r.observation.hashed_bytes=0;});await editRetained(d,reading,v=>{v.hashed_bytes=0;});},/zero|partial/],
    ['memo acquisition',async d=>{await editReceipt(d,r=>{r.observation.acquisition='MemoryMemo';});await editRetained(d,reading,v=>{v.acquisition='MemoryMemo';});},/only a cold content read/],
    ['full source bytes',async d=>{await editReceipt(d,r=>{r.observation.hashed_bytes=4*SOURCE_PREP_CHUNK_BYTES;r.observation.source_bytes=4*SOURCE_PREP_CHUNK_BYTES;});await editRetained(d,reading,v=>{v.hashed_bytes=4*SOURCE_PREP_CHUNK_BYTES;v.source_bytes=4*SOURCE_PREP_CHUNK_BYTES;});},/partial, not the full source/],
    ['wrong job',async d=>{await editReceipt(d,r=>{r.jobId='other-job';});},/actual .*generation job/],
    ['wrong path',async d=>{await editReceipt(d,r=>{r.observation.path=path.join(f.root,'not-owned');});},/actual observed source path|same observed owned source path/],
    ['wrong source size',async d=>{await editReceipt(d,r=>{r.observation.source_bytes+=1;});},/source audit size|stat size/],
    ['wrong planned source role',async d=>{await editReceipt(d,r=>{r.sourceAudit.sha256=semantic;});},/declared checkpoint source|verified checkpoint input/],
    ['acquired source',async d=>{await appendRetained(d,{message:'Actual native artifact-seal acquisition work',span:{name:'h3_import_preparation',jobId:(await JSON.parse(await readFile(path.join(d,receiptName),'utf8'))).jobId,checkpointId:'c',phase:'source-and-normalization'},event:'artifact_seal_hash_progress',path:(await JSON.parse(await readFile(path.join(d,receiptName),'utf8'))).observation.path,acquisition:'ColdContentRead',state:'Acquired',hashed_bytes:SOURCE_PREP_CHUNK_BYTES,source_bytes:3*SOURCE_PREP_CHUNK_BYTES+4093});},/fully Acquired/],
    ['native load present',async d=>{const r=JSON.parse(await readFile(path.join(d,receiptName),'utf8'));await appendRetained(d,{event:'h3_import_prepared_load',jobId:r.jobId,seal_validated:true,cache_state:'Cold'});},/native load/],
    ['copy started before cancel',async d=>{const r=JSON.parse(await readFile(path.join(d,receiptName),'utf8'));await appendRetained(d,{jobId:r.jobId,span:{jobId:r.jobId,checkpointId:'unit_fake_source',phase:'source-and-normalization'},event:'h3_normalization_copy_progress',state:'Writing',copied_payload_bytes:SOURCE_PREP_CHUNK_BYTES,total_payload_bytes:3*SOURCE_PREP_CHUNK_BYTES+4093});},/hashing window was missed|normalization copy began/],
    ['missing joined marker',async d=>{await editReceipt(d,r=>{r.terminal.job.message='canceled';});},/joined-teardown/],
    ['hard abandon',async d=>{await editReceipt(d,r=>{r.terminal.hardAbandoned=true;});},/hard-abandoned/],
    ['over grace',async d=>{await editReceipt(d,r=>{r.terminal.elapsedMs=30000;});},/under the 30000ms/],
    ['busy teardown',async d=>{await editReceipt(d,r=>{r.teardown.idle.worker.status='busy';});},/fresh owned worker Idle/],
    ['refused removal',async d=>{await editReceipt(d,r=>{r.removal.response.removedManifestEntry=false;});},/refused model removal/],
    ['removal before idle',async d=>{await editReceipt(d,r=>{r.removal.at='2000-01-01T00:00:00.000Z';});},/removal must follow/],
  ];
  for(const [name,mutate,pattern]of cases){
    const copy=await copyCase(dir,name.replace(/[^a-z0-9]+/gi,'-'));
    try{
      await mutate(copy);
      await assert.rejects(verifyGenerationSourcePrepCancel(f.p,f.c,copy,{allowUnitFake:true,contentReadback:true,receiptName}),pattern,name);
      // A failed/missed cancellation still retains its actual receipt for forensic readback.
      assert.ok((await readdirNames(copy)).some(v=>v.startsWith('source-cancel-')&&v!=='source-cancel-actions.json'),name);
    }finally{await rm(copy,{recursive:true,force:true});}
  }
});
test('cold generation-preparation cancellation cannot be classified passed while blocked or unexecuted',async()=>{
  const pending=requiredCases().filter(c=>c.id.endsWith('.generation-source-prep-cancel'));
  assert.deepEqual(pending.map(c=>c.backend),['mlx','cuda']);
  for(const c of pending){
    await assert.rejects(validateEvidence({},c,'/unit_fake_unread','test result: ok. 1 passed; 0 failed; 0 ignored;'));
    await assert.rejects(validateEvidence({output:'/unit_fake_unread'},c,'/unit_fake_unread','test result: ok. 1 passed; 0 failed; 0 ignored;'));
  }
});
test('review repair linked runtime accepts omitted ownership and refuses fictional enum before transport',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f),service=await new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize();
  const body={modelId:f.execution.model.modelId,linkedRootId:'unit_fake_root',linkedRelativePath:path.basename(f.input),licenseAcknowledged:true};
  try{await service.checkStep({method:'POST',path:'/api/v1/models/import',body},{});await assert.rejects(service.checkStep({method:'POST',path:'/api/v1/models/import',body:{...body,ownershipMode:'linked'}},{}),/omitted/);}finally{await service.stop();}
});
test('review repair all successful generalization and replay executions require actual load events',async t=>{
  for(const check of ['generalization.native-single','lifecycle.restart-replay']){
    const f=await fixture(t);f.execution.model.sourceFormat='native-single';await replaceScenario(f,requiredCases().find(v=>v.id===`mlx.${check}`),[f.execution]);
    const fake=fakeRuntime(f),launch=fake.deps.spawnOwned;fake.deps.spawnOwned=(...args)=>{const child=launch(...args),append=child.append;child.append=value=>{if(value.event!=='h3_import_prepared_load')append(value);};return child;};
    await assert.rejects(executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps),/EVERY successful imported generation/);
  }
});
test('review repair readback rejects empty or fabricated native history even with completed AV',async t=>{
  const f=await fixture(t);f.execution.model.sourceFormat='native-single';await replaceScenario(f,requiredCases().find(v=>v.id==='mlx.generalization.native-single'),[f.execution]);const fake=fakeRuntime(f);await executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps);
  const file=path.join(f.dir,'source-job-output.json'),bundle=JSON.parse(await readFile(file,'utf8'));bundle.bindings=[];await writeFile(file,JSON.stringify(bundle));
  await assert.rejects(verifyAPIBindings(f.p,f.c,f.dir,fake.deps.decode,fake.deps.delta,{allowUnitFake:true}),/missing an actual native closure/);
});
test('review repair copied closure metadata cannot replace authentic retained worker trace',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f);await executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps);await writeFile(path.join(f.dir,'worker-1.log'),'');
  await assert.rejects(verifyAPIBindings(f.p,f.c,f.dir,fake.deps.decode,fake.deps.delta,{allowUnitFake:true}),/authentic worker/);
});
test('dense precision witnesses inspect actual body tensor headers rather than source-format labels',async t=>{
  const f=await fixture(t);Object.assign(f.c,requiredCases().find(c=>c.id==='mlx.generalization.dense-f32'));f.execution.model.sourceFormat='f32';
  const header={__metadata__:{format:'pt'},'transformer_blocks.0.attn.to_q.weight':{dtype:'BF16',shape:[1,1],data_offsets:[0,2]},'transformer_blocks.0.adaln_proj.weight':{dtype:'F32',shape:[1,1],data_offsets:[2,6]}};const bytes=Buffer.from(JSON.stringify(header)),prefix=Buffer.alloc(8);prefix.writeBigUInt64LE(BigInt(bytes.length));await writeFile(f.input,Buffer.concat([prefix,bytes,Buffer.alloc(6)]));const digest=await hashFile(f.input);f.execution.model.sha256=digest;f.c.inputs.find(input=>input.role==='checkpoint').sha256=digest;
  await assert.rejects(verifyDenseSourceDtypes(f.c,f.root),/actual source body precision differs/);
  f.c.id='mlx.generalization.dense-bf16';f.execution.model.sourceFormat='bf16';const facts=await verifyDenseSourceDtypes(f.c,f.root);assert.equal(facts.expectedBodyDtype,'BF16');assert.equal(facts.bodyMatrices,1);assert.equal(facts.files[0].histogram.F32,1,'source-required non-body F32 AdaLN buffers must remain honestly recorded');
});
test('review repair request-bound AV validator runs on the real output-binding path',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f),decode=fake.deps.decode;fake.deps.decode=async file=>{const decoded=await decode(file);decoded.streams[0].nb_read_frames='1';return decoded;};
  await assert.rejects(executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps),/frames but the request resolved/);
});
test('review repair managed linked equivalence compares actual semantic assembly and both output streams',async t=>{
  const f=await fixture(t),linked=structuredClone(f.execution);linked.label='linked';linked.model.modelId='imported_linked';Object.assign(linked,{ownershipMode:'linked',linkedRootId:'unit_fake_root',linkedRelativePath:path.basename(f.input)});
  const scenario=await replaceScenario(f,requiredCases().find(v=>v.id==='mlx.lifecycle.managed-linked-equivalence'),[f.execution,linked],{...f.parameters,equivalence:{maximumBaselineDelta:0.001,maximumVideoDelta:0.001,maximumAudioDelta:0.001}});
  const fake=fakeRuntime(f);await executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps);const bundle=JSON.parse(await readFile(path.join(f.dir,'source-job-output.json'),'utf8')),byJob=new Map(bundle.bindings.map(v=>[v.job.id,v]));
  assert.equal((await verifyAPIBindings(f.p,f.c,f.dir,fake.deps.decode,fake.deps.delta,{allowUnitFake:true})).ownershipEquivalence.length,2);
  const changed=byJob.get(bundle.captures.linked_av0_done.id),original=structuredClone(changed.runtimeIdentity.quantization.observedAssembly);changed.runtimeIdentity.quantization.observedAssembly.components={different:'bytes'};
  await assert.rejects(verifyOwnershipEquivalence(bundle,scenario,byJob,f.dir,fake.deps.decode,fake.deps.delta),/semantic component/);changed.runtimeIdentity.quantization.observedAssembly=original;
  await writeFile(path.join(f.dir,changed.media.av),'different linked output');await assert.rejects(verifyOwnershipEquivalence(bundle,scenario,byJob,f.dir,fake.deps.decode,async(a,b)=>a.includes('output-0')&&b.includes('output-2')?0.1:0),/not equivalent/);
  await assert.rejects(verifyOwnershipEquivalence(bundle,scenario,byJob,f.dir,fake.deps.decode,async(a,b)=>a.includes('output-0')&&b.includes('output-1')||a.includes('output-2')&&b.includes('output-3')?0.1:0),/baseline noise/);
});
test('content identity uses real copied bytes under a different layout and actual API checksum refusal for different bytes',async t=>{
  const f=await fixture(t),layout=path.join(f.root,'unrelated-layout');await mkdir(layout);const renamed=path.join(layout,'opaque.safetensors'),different=path.join(layout,'different.safetensors');await cp(f.input,renamed);const bytes=await readFile(f.input);bytes[bytes.length-1]^=1;await writeFile(different,bytes);const differentSHA=await hashFile(different);
  const positive=structuredClone(f.execution);positive.model.sourcePath=renamed;positive.model.originalPath=f.input;positive.model.originalSha256=f.digest;
  const negative=structuredClone(positive);negative.label='different_bytes';negative.model.modelId='imported_different_bytes';negative.model.sourcePath=different;negative.model.sha256=differentSHA;negative.identityControl={kind:'different-bytes-negative',expectedSourceSha256:f.digest};for(const subject of negative.licenseAuthority.subjects)if(subject.role==='source')subject.sha256=differentSHA;
  const receipt=path.join(f.root,'identity-controls.json');await writeFile(receipt,JSON.stringify({kind:'h3-finetune-stage-identity-controls',status:'prepared-not-modelproof',proof_kind:'unit_fake',sourcePath:f.input,sourceExpectedSHA:f.digest,sourceActualSHA:f.digest,renamed:{path:renamed,size:bytes.length,actualSHA:f.digest},differentBytes:{path:different,size:bytes.length,actualSHA:differentSHA,expectedOriginalSHA:f.digest}}));
  f.c.inputs.push({path:renamed,sha256:f.digest,role:'checkpoint'},{path:different,sha256:differentSHA,role:'checkpoint'},{path:receipt,sha256:await hashFile(receipt),role:'identity-control-fixture'});
  await replaceScenario(f,requiredCases().find(c=>c.id==='mlx.generalization.renamed'),[positive,negative],{...f.parameters,identificationControlReceipt:receipt});const fake=fakeRuntime(f);await executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps);const verified=await verifyAPIBindings(f.p,f.c,f.dir,fake.deps.decode,fake.deps.delta,{allowUnitFake:true});
  assert.equal(verified.identification.sameContentRecognized.sha256,f.digest);assert.equal(verified.identification.differentContentRefused.observedSha256,differentSHA);assert.equal(await hashFile(f.input),f.digest);
  const source=JSON.parse(await readFile(path.join(f.dir,'source-job-output.json'),'utf8'));source.captures.different_bytes_refused.status='completed';await writeFile(path.join(f.dir,'source-job-output.json'),JSON.stringify(source));await assert.rejects(verifyAPIBindings(f.p,f.c,f.dir,fake.deps.decode,fake.deps.delta,{allowUnitFake:true}),/different bytes must not be accepted/);
});
// sc-26691 run 41190104126 (cuda.reduced.artifact-3-opaque-renamed-linked-source): the bootstrap
// hardlinks the managed different-bytes negative into <runDir>/data/models/sc26691-different_bytes/
// (the API refuses a local-copy import from the staging root), so the scenario submits that seed's
// path, not the staged fixture's. The refusal binds when the submitted path is exactly the runtime
// seed of the different-bytes fixture in this case's own service dir; any other seed/file/case fails.
test('different-bytes refusal binds the runtime seed of the staged fixture, never another file',async t=>{
  const f=await fixture(t),layout=path.join(f.root,'independent-layout');await mkdir(layout);const renamed=path.join(layout,'unrelated-name.safetensors'),different=path.join(layout,'different-bytes.safetensors');await cp(f.input,renamed);const bytes=await readFile(f.input);bytes[bytes.length-1]^=1;await writeFile(different,bytes);const differentSHA=await hashFile(different);
  const runDir=path.join(f.p.output,'services','mlx.generalization.renamed'),destination='data/models/sc26691-different_bytes/different-bytes.safetensors',seeded=path.join(runDir,...destination.split('/'));
  const positive=structuredClone(f.execution);positive.model.sourcePath=renamed;positive.model.originalPath=f.input;positive.model.originalSha256=f.digest;
  const negative=structuredClone(positive);negative.label='different_bytes';negative.model.modelId='imported_sc26691_identity_negative';negative.model.sourcePath=seeded;negative.model.sha256=differentSHA;negative.identityControl={kind:'different-bytes-negative',expectedSourceSha256:f.digest};for(const subject of negative.licenseAuthority.subjects)if(subject.role==='source')subject.sha256=differentSHA;
  const receipt=path.join(f.root,'identity-controls.json');await writeFile(receipt,JSON.stringify({kind:'h3-finetune-stage-identity-controls',status:'prepared-not-modelproof',proof_kind:'unit_fake',sourcePath:f.input,sourceExpectedSHA:f.digest,sourceActualSHA:f.digest,renamed:{path:renamed,size:bytes.length,actualSHA:f.digest},differentBytes:{path:different,size:bytes.length,actualSHA:differentSHA,expectedOriginalSHA:f.digest}}));
  f.c.inputs.push({path:renamed,sha256:f.digest,role:'checkpoint'},{path:different,sha256:differentSHA,role:'checkpoint'},{path:receipt,sha256:await hashFile(receipt),role:'identity-control-fixture'})
  const scenario=await replaceScenario(f,requiredCases().find(c=>c.id==='mlx.generalization.renamed'),[positive,negative],{...f.parameters,identificationControlReceipt:receipt});assert.equal(path.join(f.p.output,'services',f.c.id),runDir);f.c.runtime.seedFiles=[{input:different,destination,mode:'hardlink'}];const fake=fakeRuntime(f);await executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps);
  const verified=await verifyAPIBindings(f.p,f.c,f.dir,fake.deps.decode,fake.deps.delta,{allowUnitFake:true});assert.equal(verified.identification.differentContentRefused.observedSha256,differentSHA);
  const bundle=JSON.parse(await readFile(path.join(f.dir,'source-job-output.json'),'utf8')),byJob=new Map(bundle.bindings.map(v=>[v.job.id,v])),request=bundle.requests.find(r=>r.route==='/api/v1/models/import'&&r.result?.id===bundle.captures.different_bytes_refused.id);
  assert.equal(request.request.sourcePath,seeded,'the real transcript shape: the seed path, not the staged fixture path, is submitted');assert.notEqual(request.request.sourcePath,different);
  const verify=(mutate=()=>{},dir=runDir)=>{const b=structuredClone(bundle),c=structuredClone(f.c);mutate(b,c);const by=new Map(b.bindings.map(v=>[v.job.id,v]));return verifyIdentificationCoverage(c,f.dir,b,scenario,by,{allowUnitFake:true,runDir:dir});};
  const refusalOf=b=>b.requests.find(r=>r.route==='/api/v1/models/import'&&r.result?.id===b.captures.different_bytes_refused.id);
  assert.equal((await verify()).differentContentRefused.jobId,bundle.captures.different_bytes_refused.id);
  const unbound=/negative refusal must bind the actually submitted different-byte fixture/;
  await assert.rejects(verify(()=>{},null),unbound,'a seed path cannot bind without the owning case service dir');
  await assert.rejects(verify(()=>{},path.join(f.p.output,'services','another-case')),unbound,'a seed in another case dir binds nothing');
  await assert.rejects(verify((b,c)=>{c.runtime.seedFiles[0].input=renamed;}),unbound,'a seed of the same-bytes renamed copy is not the different-bytes fixture');
  await assert.rejects(verify((b,c)=>{c.runtime.seedFiles[0].destination='config/different-bytes.safetensors';}),unbound,'only a <data>/models seed is a local-copy import source');
  await assert.rejects(verify(b=>{const r=refusalOf(b);r.request.sourcePath=r.request.sourcePath.replace('different-bytes','other');}),unbound,'a different submitted file');
  await assert.rejects(verify(b=>{b.captures.different_bytes_refused.payload.sourcePath=different;}),unbound,'the refused job must carry the submitted path');
  await assert.rejects(verify((b,c)=>{c.declaredSourceBindings.find(v=>v.identityControl).model.sha256=f.digest;}),unbound,'the declared negative must be the different bytes');
  await assert.rejects(verify(b=>{b.captures.different_bytes_refused.id=b.requests.find(r=>r.route==='/api/v1/models/import'&&r.request.modelId!=='imported_sc26691_identity_negative').result.id;}),/different bytes must not be accepted|integrity check|negative refusal/,'the refusal must be the negative import job');
  assert.equal(byJob.size,bundle.bindings.length);
});
// The cross-backend readback verifies the macOS (MLX) plan on Windows and the CUDA plan anywhere: the
// seed path is rebuilt with the plan host's path flavour, so neither backend's binding depends on
// the verifying host's separator.
test('staged-fixture seed binding is platform-flavoured by the plan, not the verifying host',()=>{
  const destination='data/models/sc26691-different_bytes/different-bytes.safetensors';
  const mac={fixture:'/Volumes/H3Weights/sc26691-private/41190085284-1/fixtures/independent-layout/different-bytes.safetensors',runDir:'/Volumes/H3Weights/sc26691-private/41190085284-1-bootstrap-4a7de44/services/mlx.reduced.artifact-3-opaque-renamed-linked-source'};
  const win={fixture:'E:\\huggingface\\sc26691-private\\41190104126-1\\fixtures\\independent-layout\\different-bytes.safetensors',runDir:'E:\\huggingface\\sc26691-private\\41190104126-1-bootstrap-4a7de44\\services\\cuda.reduced.artifact-3-opaque-renamed-linked-source'};
  for(const [plan,submitted] of [[mac,`${mac.runDir}/data/models/sc26691-different_bytes/different-bytes.safetensors`],[win,`${win.runDir}\\data\\models\\sc26691-different_bytes\\different-bytes.safetensors`]]){
    const c={runtime:{seedFiles:[{input:plan.fixture,destination,mode:'hardlink'}]}};
    assert.equal(bindsStagedFixture(c,plan.runDir,submitted,plan.fixture),true);assert.equal(bindsStagedFixture(c,plan.runDir,plan.fixture,plan.fixture),true,'the unseeded fixture path itself still binds');
    assert.equal(bindsStagedFixture(c,plan.runDir,submitted.replace('different-bytes.safetensors','unrelated-name.safetensors'),plan.fixture),false);
    assert.equal(bindsStagedFixture(c,plan.runDir,submitted,plan.fixture.replace('different-bytes','unrelated-name')),false,'a seed of another input binds nothing');
    assert.equal(bindsStagedFixture({runtime:{seedFiles:[{input:plan.fixture,destination:'data/models/../../escape.safetensors',mode:'hardlink'}]}},plan.runDir,submitted,plan.fixture),false);
    assert.equal(bindsStagedFixture(c,null,submitted,plan.fixture),false);
  }
});
test('review repair cache coverage rejects three cold runs and unchanged staged policy',async t=>{
  const f=await fixture(t),executions=['cold','warm','staged'].map(label=>({...structuredClone(f.execution),label,reuseInstalled:label!=='cold',...(label==='staged'?{memoryCap:{kind:'mlx-memory-gb',value:1}}:{})}));
  const scenario=await replaceScenario(f,requiredCases().find(v=>v.id==='mlx.lifecycle.cold-warm-staged'),executions),fake=fakeRuntime(f);const result=await executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps);validatePeakMetrics(result.evidence.metrics,f.c);assert.equal(result.evidence.metrics.kind,'owned-worker-epochs');const wrongEpoch=structuredClone(result.evidence.metrics);wrongEpoch.epochs[1].pid=wrongEpoch.epochs[0].pid;assert.throws(()=>validatePeakMetrics(wrongEpoch,f.c));
  const bundle=JSON.parse(await readFile(path.join(f.dir,'source-job-output.json'),'utf8')),byJob=new Map(bundle.bindings.map(v=>[v.job.id,v])),events=[];for(const epoch of bundle.epochs)for(const line of(await readFile(path.join(f.dir,`worker-${epoch.epoch}.log`),'utf8')).split('\n')){try{events.push(JSON.parse(line));}catch{}}
  const verified=await verifyAPIBindings(f.p,f.c,f.dir,fake.deps.decode,fake.deps.delta,{allowUnitFake:true});assert.equal(verified.cacheCoverage.cacheLayer,'generator-metadata-not-DiT-residency');
  const warm=byJob.get(bundle.captures.warm_av0_done.id);warm.event.cache_state='Cold';assert.throws(()=>verifyCacheCoverage(bundle,scenario,byJob,events),/actually hit/);warm.event.cache_state='Warm';
  const applied=events.find(e=>e.event==='generation_memory_policy_applied'&&e.jobId===bundle.captures.staged_av0_done.id);applied.stream_transformer_blocks=false;assert.throws(()=>verifyCacheCoverage(bundle,scenario,byJob,events),/bounded transformer/);applied.stream_transformer_blocks=true;
  const before=events.find(e=>e.event==='generation_memory_policy_applied'&&e.jobId===warm.job.id);Object.assign(before,{stream_transformer_blocks:true,window_size:2});assert.throws(()=>verifyCacheCoverage(bundle,scenario,byJob,events),/not a staged transition/);
});
test('locator normalization compares retained bytes not fresh UUIDs and preserves reference order',async()=>{
  const {normalizedControlRequest:normalize}=await import('./h3-finetune-terminal-runtime.mjs');
  const request={projectId:'project-A',model:'model-A',prompt:'literal prompt',seed:42,referenceAssetIds:['image-A','image-B'],referenceAudioAssetIds:[]};
  const identity={checkpointSha256:semantic,topology:'full',quantization:'int8',components:[]},metadata={type:'image',mimeType:'image/png',width:32,height:32};
  const context={runtimeIdentity:identity,declaredSourceBindings:[{model:{modelId:'model-A'},adapters:[]}],conditioningBindings:[{projectId:'project-A',assetId:'image-A',sha256:'a'.repeat(64),metadata},{projectId:'project-A',assetId:'image-B',sha256:'b'.repeat(64),metadata}]};
  const original=normalize(request,context),otherRequest={...request,projectId:'fresh-project',model:'fresh-model',referenceAssetIds:['fresh-image-1','fresh-image-2']},other={...context,declaredSourceBindings:[{model:{modelId:'fresh-model'},adapters:[]}],conditioningBindings:context.conditioningBindings.map((v,i)=>({...v,projectId:'fresh-project',assetId:otherRequest.referenceAssetIds[i]}))};
  assert.deepEqual(normalize(otherRequest,other),original,'same bytes with different UUIDs must compare equal');
  const changed=structuredClone(context);changed.conditioningBindings[0].sha256='c'.repeat(64);assert.notDeepEqual(normalize(request,changed),original,'different bytes with the same UUID must not compare equal');
  assert.notDeepEqual(normalize({...request,referenceAssetIds:[...request.referenceAssetIds].reverse()},context),original,'reference order is creative control, not a locator');
  assert.notDeepEqual(normalize({...request,prompt:'different literal prompt'},context),original);assert.equal(original.prompt,'literal prompt');
});
test('reduced cross-case controls consume three distinct actual jobs and reject source or seed drift',async t=>{
  const f=await fixture(t),{verifyReducedControls}=await import('./h3-finetune-terminal-runtime.mjs');
  const cases=[1,5,8].map(index=>({id:`mlx.reduced.unit-${index}`,backend:'mlx',index,kind:'full-av',sensitivity:{minimumControlDelta:0.01,maximumBaselineDelta:0.001}}));
  const base={projectId:'unit_fake',model:'imported_unit_fake',seed:1,advanced:{steps:4},width:576,height:320,referenceAudioAssetIds:['unit_a','unit_b']};
  const bundles=new Map();for(const c of cases){const dir=path.join(f.root,c.id);await mkdir(dir);const request={...base,...(c.index===8?{referenceAudioAssetIds:[]}:{}),advanced:{...base.advanced}},job={id:`unit-job-${c.index}`,status:'completed',payload:request},bundle={bindings:[{job,runtimeIdentity:{checkpointSha256:f.digest,samplingPolicy:{steps:4}},media:{av:'unit_fake.mp4'}}],requests:[{route:'/api/v1/video/jobs',request,result:{id:job.id}}]};bundles.set(c.index,bundle);await writeFile(path.join(dir,'source-job-output.json'),JSON.stringify(bundle));}
  const plan={...f.p,cases},decode=async()=>({unit_fake:true}),delta=async(_a,b)=>b.includes('unit-8')?0.1:0;
  const result=await verifyReducedControls(plan,'mlx',{decode,delta});assert.equal(result.length,1);assert.equal(result[0].baselineJobId,'unit-job-1');assert.equal(result[0].repeatedJobId,'unit-job-5');assert.equal(result[0].interventionJobId,'unit-job-8');
  const changed=bundles.get(8);changed.requests[0].request.seed=2;await writeFile(path.join(f.root,cases[2].id,'source-job-output.json'),JSON.stringify(changed));await assert.rejects(verifyReducedControls(plan,'mlx',{decode,delta}),/non-intervened creative control/);
  changed.requests[0].request.seed=1;changed.bindings[0].job.id='unit-job-1';await writeFile(path.join(f.root,cases[2].id,'source-job-output.json'),JSON.stringify(changed));await assert.rejects(verifyReducedControls(plan,'mlx',{decode,delta}),/reuse the baseline job ID/);
});
test('single author-declared hybrid does not require a fictional companion checkpoint',()=>{
  const c=requiredCases().find(v=>v.id==='mlx.capability.hybrid');
  const model={modelId:'imported_single_hybrid',sourcePath:'/unit_fake/model',sha256:semantic,baseModel:'minimax_h3',partition:'hybrid',topology:'pruned',hybridBinding:{kind:'single-checkpoint',declarationSource:'unit_fake author declaration'},componentTier:'q4',components:[{sha256:semantic,source:'unit_fake',revision:inf,licenseAcknowledged:true}],supportedModes:['text_to_video','image_to_video','reference_to_video']};
  const executions=model.supportedModes.map((mode,i)=>({licenseAuthority:{kind:'unit_fake',acknowledged:true,approvedBy:'unit fake',reference:'synthetic only',approvedAt:'2026-10-25T00:00:00Z',subjects:['source','component'].map(role=>({role,sha256:semantic}))},label:`hybrid${i}`,model,mode,sampling:{contractSource:'unit_fake',steps:50,width:576,height:320,duration:5.1667,fps:24}}));
  const scenario=buildScenario(c,{proof_kind:'unit_fake',baseUrl:'http://127.0.0.1:43210',projectId:'unit_fake',seed:1,requestedGpu:'unit_fake',timeoutSeconds:30,assets:{imageA:'red',imageB:'blue',voiceA:'speech',voiceB:'reversed'},sensitivity:{minimumControlDelta:0.01,maximumBaselineDelta:0.001}},executions);
  assert.ok(scenario.steps.length);assert.ok(!model.companion);
});
// sc-26691 audit batch: fixtures below are cut from CUDA run 40855384972 (case 0 source-job-output.json,
// worker-1.log) and the MiniMaxAI/MiniMax-H3@939557dc FL2VA/audio_vae snapshot listing; no guessed shapes.
const REAL_RUN_ROOT='\\\\?\\E:\\huggingface\\sc26691-private\\40855384972-1';
const REAL_PREPARED_LORA=`\\\\?\\E:\\huggingface\\sc26691-private\\40855384972-1-bootstrap-ae69ef7b2928922370528f832c062c628f1a76b4\\services\\cuda.reduced.artifact-0-ordered-mixed-baseline-ref-turbo\\data\\projects\\h3-reduced-terminal-proof.sceneworks\\loras\\imports\\sc26691_ref2v_turbo_4step_36bbcdc78d8d\\minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors`;
test('verbatim Windows paths from the API normalize to their drive or UNC spelling',async t=>{
  assert.equal(stripVerbatim(REAL_RUN_ROOT),'E:\\huggingface\\sc26691-private\\40855384972-1');
  assert.equal(stripVerbatim(REAL_PREPARED_LORA).startsWith('E:\\huggingface\\sc26691-private\\40855384972-1-bootstrap-'),true);
  assert.equal(stripVerbatim('\\\\?\\UNC\\server\\share\\x.safetensors'),'\\\\server\\share\\x.safetensors');
  assert.equal(stripVerbatim('E:\\plain'),'E:\\plain');assert.equal(stripVerbatim(undefined),undefined);
  const dir=await mkdtemp(path.join(os.tmpdir(),'sc26691-verbatim-'));t.after(()=>rm(dir,{recursive:true,force:true}));
  assert.equal(await canonicalWindowsPath(dir),dir,'non-verbatim paths are untouched');
  if(process.platform==='win32'){
    const real=await canonicalWindowsPath(`\\\\?\\${dir}`);assert.equal(real.toLowerCase(),(await realpath(dir)).toLowerCase(),'an existing verbatim path is realpath-resolved');
    assert.equal(await canonicalWindowsPath(`\\\\?\\${dir}\\missing\\file`),`${dir}\\missing\\file`,'a missing verbatim path is prefix-stripped');
  }
});
test('the product component closure, not the catalog glob, is the declared component set',()=>{
  // Real case-0 closure entry for FL2VA/audio_vae: the product loads four members of a directory
  // whose catalog glob also matches nine Python modules that are never loaded.
  const closure=[{revision:'939557dc319dd91227e30195a763f272ba7f8765',download:{componentId:'fl2va_audio_vae_config',files:['FL2VA/audio_vae/*'],subdir:'FL2VA/audio_vae'},files:[
    {relativePath:'FL2VA/audio_vae/config.json',sha256:'sha256:d8f3bcc62e23c7e9806970fa63cca6139c06faa3797cf9c94034f60db8512771',sizeBytes:1973},
    {relativePath:'FL2VA/audio_vae/config.yaml',sha256:'sha256:259f675c9f71eedc24ca4f23965cd32a1b3878fc894f56664c40328d99831a5e',sizeBytes:91}]}];
  const event={message:'Actual native load',event:'h3_import_prepared_load',jobId:'job_1',provider:'candle',backend:'cuda',native_backend:'cuda',seal_validated:true,cache_state:'Cold',identity:{checkpointId:'managed/x',planId:'p',semanticDigest:`sha256:${'a'.repeat(64)}`,assembly:{family:'minimax-h3',partition:'fl2va',components:{},componentClosure:closure},sourceFiles:[]},prepared_sources:[],operation:'reference_to_video',seed:1,steps:4,scheduler_shift:null,level:'info',reportedAt:'2026-10-28T00:00:00Z'};
  assert.deepEqual(productComponentClosureDigests(event),['d8f3bcc62e23c7e9806970fa63cca6139c06faa3797cf9c94034f60db8512771','259f675c9f71eedc24ca4f23965cd32a1b3878fc894f56664c40328d99831a5e']);
  const untyped=structuredClone(event);untyped.identity.assembly.componentClosure[0].files[0].sha256='d8f3bcc62e23c7e9806970fa63cca6139c06faa3797cf9c94034f60db8512771';
  assert.throws(()=>productComponentClosureDigests(untyped),/typed SHA256/);
  const empty=structuredClone(event);empty.identity.assembly.componentClosure=[];assert.throws(()=>productComponentClosureDigests(empty),/component closure is required/);
});
test('declared components the product never loads are not demanded; its actual closure is',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f);await executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps);
  // A catalog-glob member (a .py module) and a resident companion the worker never acquires
  // (hybrid q4/transformer_ref) are declared but absent from the prepared closure: not a defect.
  const selected=f.c.declaredSourceBindings[0];selected.model.components=[...(selected.model.components??[]),{relativePath:'FL2VA/audio_vae/dac_utils.py',sha256:'1'.repeat(64),source:'unit_fake',revision:inf,licenseAcknowledged:true},{relativePath:'q4/transformer_ref/config.json',sha256:'2'.repeat(64),source:'unit_fake',revision:inf,licenseAcknowledged:true}];selected.licenseAuthority.subjects.push({role:'component',sha256:'1'.repeat(64)},{role:'component',sha256:'2'.repeat(64)});
  assert.equal((await verifyAPIBindings(f.p,f.c,f.dir,fake.deps.decode,fake.deps.delta,{allowUnitFake:true})).comparisons,1);
  // A file the product's own closure names but the run never prepared is a defect.
  const unprepare=event=>{const fields=event?.fields??event;if(fields?.event==='h3_import_prepared_load')fields.prepared_sources=fields.prepared_sources.filter(s=>s.sha256!==f.componentHash);return event;};
  const bundleFile=path.join(f.dir,'source-job-output.json'),bundle=JSON.parse(await readFile(bundleFile,'utf8'));for(const binding of bundle.bindings)unprepare(binding.event);await writeFile(bundleFile,JSON.stringify(bundle));
  const logFile=path.join(f.dir,'worker-1.log');await writeFile(logFile,(await readFile(logFile,'utf8')).split('\n').map(line=>{try{return JSON.stringify(unprepare(JSON.parse(line)));}catch{return line;}}).join('\n'));
  await assert.rejects(verifyAPIBindings(f.p,f.c,f.dir,fake.deps.decode,fake.deps.delta,{allowUnitFake:true}),/product component closure file missing/);
});
test('seal progress is attributed only through the product span scope, never a flat line',()=>{
  // Real flat worker-1.log line (run 40855384972): no jobId and, before sc-26691, no span.
  const flat={message:'Actual native artifact-seal acquisition work',event:'artifact_seal_hash_progress',path:REAL_PREPARED_LORA,acquisition:'ColdContentRead',state:'Reading',hashed_bytes:8388608,source_bytes:34004507622,level:'info',reportedAt:'2026-10-28T03:12:44.101Z'};
  assert.equal(tracedJobId(flat),undefined,'a flat seal line cannot be attributed to any job');
  const span={name:'h3_import_preparation',jobId:'job_81cbc014f0cc7171e185068d2e5888e3',checkpointId:'managed/imported_sc26691_artifact_0_ref2va_v2_int8',phase:'source-and-normalization'};
  const scoped={...flat,span,spans:[{name:'job',jobId:'job_outer'},span]};
  assert.equal(tracedJobId(scoped),'job_81cbc014f0cc7171e185068d2e5888e3','the leaf span names the job');
  assert.equal(tracedJobId({...flat,spans:[span]}),'job_81cbc014f0cc7171e185068d2e5888e3');
});

// ---- sc-26691: OS-assigned per-case ports, bind-conflict holders, leftover owned processes ----
test('each case service binds an OS-assigned port, threads it to the worker and records it in the evidence',async t=>{
  const ports=[];
  for(let i=0;i<2;i++){
    const f=await fixture(t),fake=fakeRuntime(f);const r=await executeAPICase(f.p,f.c,f.root,f.native,f.dir,fake.deps);
    const api=fake.children.find(c=>c.kind==='api'),worker=fake.children.find(c=>c.kind==='worker'),bound=boundApiPort(api.log());
    assert.equal(f.scenario.baseUrl,'http://127.0.0.1:0');assert.equal(api.env.SCENEWORKS_API_PORT,'0');assert.ok(!('SCENEWORKS_API_URL' in api.env),'the API derives its self URL from the bound listener');
    assert.equal(worker.env.SCENEWORKS_API_PORT,String(bound));assert.equal(worker.env.SCENEWORKS_API_URL,`http://127.0.0.1:${bound}`);
    assert.ok(fake.calls.filter(c=>c[0]==='request').every(c=>c[1].startsWith('/api/v1/')));
    const ownership=JSON.parse(await readFile(path.join(f.dir,'ownership-1.json'),'utf8'));assert.equal(ownership.requestedPort,0);assert.equal(ownership.port,bound);
    assert.deepEqual(ownership.processes.map(p=>p.role),['guardian','api','worker']);for(const p of ownership.processes)assert.ok(p.pid>1&&p.executable&&Date.parse(p.spawnedFrom)<=Date.parse(p.spawnedTo));
    assert.deepEqual(r.evidence.servicePorts,[{epoch:1,requestedPort:0,port:bound}]);assert.notEqual(bound,43210);
    ports.push(bound);
  }
  assert.equal(new Set(ports).size,2,'two cases get their own ports');
});
test('a restart may bind a new port and the scenario follows the live owned origin',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f);const service=await new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize();const first=service.baseUrl;
  await service.action({kind:'restart'},{});assert.notEqual(service.baseUrl,first);assert.deepEqual(service.epochs.map(e=>e.port),[first,service.baseUrl].map(u=>Number(new URL(u).port)));
  const urls=[];await runScenario({baseUrl:'http://127.0.0.1:0',caseId:'x',timeoutSeconds:5,steps:[{id:'h',method:'GET',path:'/api/v1/health',expectedStatus:200,assert:[{pointer:'/service',equals:'sceneworks-api'}]}]},{baseUrl:()=>service.baseUrl,fetchImpl:async(url,o)=>{urls.push(url.origin);return service.fetch(url,o);}});
  assert.deepEqual(urls,[service.baseUrl]);
  await assert.rejects(runScenario({baseUrl:'http://127.0.0.1:0',caseId:'x',timeoutSeconds:5,steps:[{id:'h',method:'GET',path:'/api/v1/health',expectedStatus:200}]},{fetchImpl:async()=>assert.fail('never contacted')}),/OS-assigned port/);
  await service.stop();
});
test('validators accept OS-assigned and archived fixed ports, never require 43210',()=>{
  for(const port of [0,43210,1025,65535])assert.ok(isServicePort(port),String(port));
  for(const port of [80,1024,65536,-1,'0',null,1.5])assert.ok(!isServicePort(port),String(port));
});
test('a legacy fixed-port bind conflict names the listener in startup-failure.json',async t=>{
  const f=await fixture(t);f.c.runtime.port=43210;f.scenario.baseUrl='http://127.0.0.1:43210';await writeFile(f.c.runtime.scenario,JSON.stringify(f.scenario));f.c.inputs.find(v=>v.role==='scenario').sha256=await hashFile(f.c.runtime.scenario);
  const fake=fakeRuntime(f);fake.deps.requireFreePort=async()=>{const e=new Error('listen EADDRINUSE: address already in use 127.0.0.1:43210');e.code='EADDRINUSE';throw e;};
  fake.deps.portHolder=async(port,{platform})=>portHolder(port,{platform,exec:async()=>({code:0,stdout:'COMMAND   PID    USER   FD   TYPE DEVICE SIZE/OFF NODE NAME\nsceneworks 4242 michael 9u IPv4 0x1 0t0 TCP 127.0.0.1:43210 (LISTEN)\n',stderr:''}),info:async pid=>({pid,command:'/Users/michael/run/target/release/sceneworks-rust-api',startedAt:Date.parse('2026-10-29T22:10:00Z')})}); // dev-host: allow-path test fixture
  await assert.rejects(new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize(),/EADDRINUSE.*held by pid 4242 \(\/Users\/michael\/run\/target\/release\/sceneworks-rust-api\)/); // dev-host: allow-path test fixture
  const failure=JSON.parse(await readFile(path.join(f.dir,'startup-failure.json'),'utf8'));
  assert.equal(failure.requestedPort,43210);assert.equal(failure.portHolder.tool,'lsof -nP -iTCP:43210 -sTCP:LISTEN');assert.deepEqual(failure.portHolder.holders,[{pid:4242,command:'/Users/michael/run/target/release/sceneworks-rust-api',startedAt:'2026-10-29T22:10:00.000Z'}]); // dev-host: allow-path test fixture
  assert.match(failure.portHolder.output,/4242/);assert.equal(fake.children.length,0,'nothing spawned against a held port');
});
test('a foreign listener on the bound port is named, never contacted',async t=>{
  const f=await fixture(t),fake=fakeRuntime(f,{wrongListener:true});fake.deps.portHolder=async port=>({port,tool:'unit_fake',exitCode:0,output:'',holders:[{pid:99999,command:'foreign'}]});
  await assert.rejects(new OwnedService(f.p,f.c,f.root,f.native,f.dir,fake.deps).initialize(),/not owned by this child.*held by pid 99999 \(foreign\)/);
  const failure=JSON.parse(await readFile(path.join(f.dir,'startup-failure.json'),'utf8'));assert.equal(failure.portHolder.holders[0].pid,99999);assert.equal(fake.calls.filter(c=>c[0]==='request').length,0);
});
test('holder diagnostics parse lsof and netstat and format the holder',async()=>{
  assert.deepEqual(parseLsofListen('COMMAND   PID    USER   FD   TYPE DEVICE SIZE/OFF NODE NAME\nnode    501 michael   23u  IPv4 0xabc      0t0  TCP 127.0.0.1:43210 (LISTEN)\n'),[{command:'node',pid:501,user:'michael',name:'127.0.0.1:43210 (LISTEN)'}]);
  const netstat='\r\nActive Connections\r\n\r\n  Proto  Local Address          Foreign Address        State           PID\r\n  TCP    127.0.0.1:43210        0.0.0.0:0              LISTENING       8812\r\n  TCP    127.0.0.1:432100       0.0.0.0:0              LISTENING       1\r\n  TCP    127.0.0.1:43210        127.0.0.1:5000         ESTABLISHED     8812\r\n';
  assert.deepEqual(parseNetstatListen(netstat,43210),[{pid:8812,local:'127.0.0.1:43210'}]);
  const win=await portHolder(43210,{platform:'win32',exec:async(file,args)=>{assert.equal(file,'netstat');assert.deepEqual(args,['-ano','-p','TCP']);return {code:0,stdout:netstat,stderr:''};},info:async()=>null});
  assert.deepEqual(win.holders,[{pid:8812,command:null}]);assert.equal(formatPortHolder(win),'port 43210 is held by pid 8812 (command unknown)');assert.doesNotMatch(win.output,/432100|Active/);
  const none=await portHolder(5,{platform:'darwin',exec:async()=>({code:1,stdout:'',stderr:''})});assert.equal(formatPortHolder(none),'no listener on port 5 reported by lsof -nP -iTCP:5 -sTCP:LISTEN');
  const missing=await portHolder(5,{platform:'darwin',exec:async()=>({code:-1,stdout:'',stderr:'',error:'spawn lsof ENOENT'})});assert.match(formatPortHolder(missing),/holder unknown .*ENOENT/);
  assert.ok(isBindFailure({code:'EADDRINUSE'}));assert.ok(isBindFailure({message:'Error: Address already in use (os error 48)'}));assert.ok(!isBindFailure(new Error('owned API listener timeout')));
  assert.equal(boundApiPort('{"fields":{"event":"api_listening","address":"[::1]:6001"}}'),6001);assert.equal(boundApiPort('{"event":"api_ready"}\nnot json api_listening'),undefined);
});
test('process identity reads ps/CIM start time and command',async()=>{
  assert.equal(parseEtimeSeconds('05:07'),307);assert.equal(parseEtimeSeconds('2-03:04:05'),183845);assert.equal(parseEtimeSeconds('bogus'),null);
  const now=()=>Date.parse('2026-10-30T12:00:00Z');
  const ps=await processInfo(321,{platform:'darwin',now,exec:async(file,args)=>{assert.equal(file,'ps');assert.deepEqual(args,['-ww','-o','etime=','-o','command=','-p','321']);return {code:0,stdout:'   01:00:00 /x/target/release/sceneworks-rust-api\n',stderr:''};}}); // dev-host: allow-path test fixture
  assert.deepEqual(ps,{pid:321,command:'/x/target/release/sceneworks-rust-api',startedAt:Date.parse('2026-10-30T11:00:00Z')}); // dev-host: allow-path test fixture
  assert.equal(await processInfo(321,{platform:'darwin',exec:async()=>({code:1,stdout:'',stderr:''})}),null);
  const cim=await processInfo(77,{platform:'win32',exec:async file=>{assert.equal(file,'powershell.exe');return {code:0,stdout:'2026-10-30T10:00:00.0000000Z\r\n"C:\\r\\sceneworks-rust-api.exe"\r\n',stderr:''};}});
  assert.equal(cim.startedAt,Date.parse('2026-10-30T10:00:00Z'));assert.match(cim.command,/sceneworks-rust-api\.exe/);
});
async function campaignParent(t){
  const temp=await mkdtemp(path.join(os.tmpdir(),'sc26691-leftover-unit-fake-'));t.after(()=>rm(temp,{recursive:true,force:true}));
  const parent=path.join(temp,'sc26691-private');await mkdir(parent);return parent;
}
async function writeOwnership(root,caseId,record,epoch=1){const dir=path.join(root,caseId);await mkdir(dir,{recursive:true});await writeFile(path.join(dir,`ownership-${epoch}.json`),JSON.stringify(record));return dir;}
test('a live owned process from an older run root refuses the case with run, case, PID and command, untouched',async t=>{
  const parent=await campaignParent(t),old=path.join(parent,'40903116430-1-bootstrap-'+'a'.repeat(40)),current=path.join(parent,'41044021373-1-bootstrap-'+'b'.repeat(40));
  // Legacy record shape (no processes[]): the cancelled run's API is still alive as itself.
  const started='2026-10-29T22:50:00.000Z';await writeOwnership(old,'mlx.reduced.artifact-0-ordered-mixed-baseline-ref-turbo',{epoch:1,started,apiPid:5101,workerPid:5102,guardianPid:5100,listenerPid:5101,runDirectory:'/x'});
  await writeFile(path.join(old,'not-a-case.json'),'{}');await mkdir(path.join(parent,'40903116430-1'));await mkdir(path.join(parent,'stray-dir'));
  const live=new Map([[5101,{pid:5101,command:'/Users/michael/actions-runner-sceneworks/_work/target/release/sceneworks-rust-api',startedAt:Date.parse(started)-200}],[5100,{pid:5100,command:'/opt/node/bin/node -e process.stdin.resume();',startedAt:Date.parse('2026-10-30T09:00:00Z')}]]); // dev-host: allow-path test fixture
  const info=async pid=>live.get(pid)??null;
  assert.deepEqual((await campaignRunRoots(current)).map(v=>path.basename(v)).sort(),[path.basename(old),path.basename(current)].sort());
  const found=await liveOwnedProcesses({roots:await campaignRunRoots(current),info});
  assert.deepEqual(found.map(v=>[v.runId,v.runAttempt,v.caseId,v.role,v.pid]),[['40903116430','1','mlx.reduced.artifact-0-ordered-mixed-baseline-ref-turbo','api',5101]],'the guardian PID was reused by a later node process: not attributed');
  // The case refuses before any build/spawn and writes the finding beside its evidence.
  const f=await fixture(t);f.p.output=current;const dir=path.join(current,f.c.id);await mkdir(dir,{recursive:true});const fake=fakeRuntime(f);fake.deps.processInfo=info;
  await assert.rejects(new OwnedService(f.p,f.c,f.root,f.native,dir,fake.deps).initialize(),/H3_LEFTOVER_OWNED_PROCESSES: refusing .*run 40903116430-1 case mlx\.reduced\.artifact-0-ordered-mixed-baseline-ref-turbo epoch 1 api pid 5101 \(\/Users\/michael\/actions-runner-sceneworks\/_work\/target\/release\/sceneworks-rust-api/); // dev-host: allow-path test fixture
  const record=JSON.parse(await readFile(path.join(dir,'leftover-processes.json'),'utf8'));assert.equal(record.found[0].pid,5101);assert.match(record.meaning,/nothing was signalled/);
  assert.equal(fake.children.length,0);assert.equal(fake.calls.filter(c=>c[0]==='build'||c[0]==='signal').length,0);
});
test('legacy weights-volume run roots are scanned read-only: a live service there refuses, and nothing is written there',async t=>{
  // The legacy parents by platform; the scan itself runs on a temp stand-in, never the real E:.
  assert.deepEqual(legacyWeightsRunParents({platform:'win32',env:{}}),['E:\\huggingface\\sc26691-private']);
  assert.deepEqual(legacyWeightsRunParents({platform:'darwin',env:{HF_HOME:'/Volumes/Models/huggingface'}}),[path.join('/Volumes/Models/huggingface','sc26691-private')]);
  assert.deepEqual(legacyWeightsRunParents({platform:'linux',env:{HF_HOME:'/hf'}}),[]);
  const temp=await mkdtemp(path.join(os.tmpdir(),'sc26691-legacy-weights-'));t.after(()=>rm(temp,{recursive:true,force:true}));
  const legacyParent=path.join(temp,'weights','sc26691-private'),legacy=path.join(legacyParent,'40000000001-1-bootstrap-'+'e'.repeat(40));
  const started='2026-10-20T10:00:00.000Z';await writeOwnership(legacy,'cuda.reduced.real-drop-audio',{epoch:1,started,apiPid:8101});
  await mkdir(path.join(legacyParent,'40000000001-1-target'));
  assert.deepEqual(await legacyWeightsRunRoots({parents:[path.join(temp,'absent'),legacyParent]}),[legacy],'a missing parent is none; only bootstrap run roots are inspected');
  const snapshot=async()=>{const out=[];const walk=async dir=>{for(const name of (await (await import('node:fs/promises')).readdir(dir)).sort()){const p=path.join(dir,name),st=await stat(p);out.push([path.relative(temp,p),st.isDirectory()?'d':(await readFile(p,'utf8')),st.mtimeMs]);if(st.isDirectory())await walk(p);}};await walk(path.join(temp,'weights'));return out;};
  const before=await snapshot();
  const live=new Map([[8101,{pid:8101,command:'D:\\actions-runner-2\\_work\\target\\release\\sceneworks-rust-api.exe',startedAt:Date.parse(started)+100}]]),info=async pid=>live.get(pid)??null; // dev-host: allow-path test fixture
  const found=await liveOwnedProcesses({roots:await legacyWeightsRunRoots({parents:[legacyParent]}),info});
  assert.deepEqual(found.map(v=>[v.runId,v.caseId,v.role,v.pid]),[['40000000001','cuda.reduced.real-drop-audio','api',8101]]);
  // The per-case check reads the legacy parents too, refuses, and writes its finding only beside its own case.
  const parent=await campaignParent(t),current=path.join(parent,'41300000000-1-bootstrap-'+'f'.repeat(40));
  const fx=await fixture(t);fx.p.output=current;const dir=path.join(current,fx.c.id);await mkdir(dir,{recursive:true});const fake=fakeRuntime(fx);fake.deps.processInfo=info;fake.deps.legacyRunParents=[legacyParent];
  await assert.rejects(new OwnedService(fx.p,fx.c,fx.root,fx.native,dir,fake.deps).initialize(),/H3_LEFTOVER_OWNED_PROCESSES: refusing .*run 40000000001-1 case cuda\.reduced\.real-drop-audio epoch 1 api pid 8101/);
  assert.equal(JSON.parse(await readFile(path.join(dir,'leftover-processes.json'),'utf8')).found[0].pid,8101);
  assert.deepEqual(await snapshot(),before,'the legacy parent is listed and read, never written');
  // The workflow's pre-staging check scans them read-only and never feeds them to its removal loop.
  const workflow=await readFile(new URL('../.github/workflows/h3-finetune-terminal.yml',import.meta.url),'utf8');
  assert.match(workflow,/const legacyRoots = await legacyWeightsRunRoots\(\);/);
  assert.match(workflow,/const leftovers = await liveOwnedProcesses\(\{roots: \[\.\.\.outputRoots, \.\.\.legacyRoots\]\}\);/);
  assert.match(workflow,/await rm\(path\.join\(parent, entry\.name\), \{recursive: true, force: false\}\);/,'removal stays under the work-root parent');
});
test('dead PIDs, reused PIDs and this case\'s own records never refuse',async t=>{
  const parent=await campaignParent(t),old=path.join(parent,'40797515762-1-bootstrap-'+'c'.repeat(40)),current=path.join(parent,'41044021373-2-bootstrap-'+'d'.repeat(40));
  const from='2026-10-29T10:00:00.000Z',to='2026-10-29T10:00:00.050Z';
  await writeOwnership(old,'mlx.reduced.case-a',{epoch:1,started:to,requestedPort:0,port:50111,apiPid:6001,workerPid:6002,guardianPid:6000,processes:[{role:'guardian',pid:6000,executable:'/usr/bin/node',spawnedFrom:from,spawnedTo:to},{role:'api',pid:6001,executable:'/w/target/release/sceneworks-rust-api',spawnedFrom:from,spawnedTo:to},{role:'worker',pid:6002,executable:'/w/target/release/sceneworks-rust-api',spawnedFrom:'2026-10-29T10:00:20.000Z',spawnedTo:'2026-10-29T10:00:20.010Z'}]}); // dev-host: allow-path test fixture
  const ownDir=await writeOwnership(current,'mlx.reduced.case-b',{epoch:1,started:new Date().toISOString(),apiPid:7001});
  const live=new Map([
    [6001,{pid:6001,command:'/w/target/release/sceneworks-rust-api',startedAt:Date.parse('2026-10-30T08:00:00Z')}], // same command, started a day later: PID reused // dev-host: allow-path test fixture
    [6002,{pid:6002,command:'/usr/sbin/mDNSResponder',startedAt:Date.parse('2026-10-29T10:00:20Z')}],               // same start window, different command
    [7001,{pid:7001,command:'/w/target/release/sceneworks-rust-api',startedAt:Date.now()}]]);                         // this case's own record is excluded // dev-host: allow-path test fixture
  const found=await liveOwnedProcesses({roots:await campaignRunRoots(current),exclude:[ownDir],info:async pid=>live.get(pid)??null});
  assert.deepEqual(found,[]);
  // The new record shape matches its own live process within the spawn window.
  const [api]=recordedProcesses({processes:[{role:'api',pid:6001,executable:'/w/target/release/sceneworks-rust-api',spawnedFrom:from,spawnedTo:to}]}); // dev-host: allow-path test fixture
  assert.ok(sameProcess(api,{pid:6001,command:'/w/target/release/sceneworks-rust-api',startedAt:Date.parse(from)+1000})); // dev-host: allow-path test fixture
  assert.ok(!sameProcess(api,{pid:6001,command:'/elsewhere/sceneworks-rust-api-other',startedAt:Date.parse(from)}));
  // A unit_fake output outside sc26691-private never scans its OS-temp siblings.
  assert.deepEqual(await campaignRunRoots(path.join(os.tmpdir(),'some-unit-fake-root')),[path.resolve(path.join(os.tmpdir(),'some-unit-fake-root'))]);
});
