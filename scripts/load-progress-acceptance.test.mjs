import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile, writeFile, mkdtemp, rm, mkdir, realpath, symlink, stat } from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import { removeQwen4Hubs, QWEN4_CASES, GEMMA4_CASES, TIERED_DESCRIBER_CASES, QWEN4_RUNNERS, QWEN4_CUDA_BUDGET_MINUTES, qwen4InstallPlan, tieredDescriberInstallPlan, qwen4Dispatch, tieredDescriberDispatch, pinnedModelDispatch, globMatches, resolveInstallFiles, admission, NATIVE_TEST_STACK_BYTES, nativeTestEnvironment, freshOutput, outsideCheckout, workflowEnvironment, childEnvironment, dispatchOptions, cacheInventory, needsPublicProvision, ortSmokeRequired, ortRuntimePath, validateOrtReceipt, ignoredTestRegistration, API_TEST_TARGET, ORT_FILTER, runCudaAll, CUDA_CASES, NATIVE_CASES, CASES, VIDEO_MOTION_CASE } from './load-progress-acceptance.mjs';
import { LTX_CATALOG_CASE, ltxCatalogAssetPlan, ltxProvisionPlans, authorizedLtxHub, validateLtxCatalogReceipt } from './load-progress-acceptance.mjs';
const env = {LOAD_PROGRESS_CASE:'image_mlx',LOAD_PROGRESS_SOURCE_SHA:'a'.repeat(40),LOAD_PROGRESS_INFERENCE_SHA:'b'.repeat(40),LOAD_PROGRESS_OUTPUT:'/tmp/load-progress-case',LOAD_PROGRESS_MAC_GO:'true'};
test('manual selector freezes one exact ignored test and rejects platform mismatch',()=>{
  assert.equal(admission(env,'darwin'),'tests::load_progress_acceptance::image_mlx');
  assert.throws(()=>admission({...env,LOAD_PROGRESS_CASE:'image_cuda'},'darwin'),/Windows/);
  assert.throws(()=>admission({...env,LOAD_PROGRESS_CASE:'all'},'darwin'),/one known/);
  assert.throws(()=>admission({...env,LOAD_PROGRESS_SOURCE_SHA:'main'},'darwin'),/exact source/);
  assert.throws(()=>admission({...env,LOAD_PROGRESS_INFERENCE_SHA:'main'},'darwin'),/exact inference/);
});
test('Mac compute requires explicit go; compilation and metadata checks do not',()=>{
  const noGo={...env,LOAD_PROGRESS_MAC_GO:'false'};
  assert.throws(()=>admission(noGo,'darwin'),/explicit.*go/);
  assert.doesNotThrow(()=>admission(noGo,'darwin',{execute:false}));
});
test('all CUDA cases require physical GPU1 consistently and reject GPU0 or mixed visibility',()=>{
  const keys=['SCENEWORKS_GPU_ID','CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES'];
  for(const selectedCase of [...CUDA_CASES,'cuda_all']) {
    const cuda={...env,LOAD_PROGRESS_CASE:selectedCase,SCENEWORKS_GPU_ID:'1',CUDA_VISIBLE_DEVICES:'1',NVIDIA_VISIBLE_DEVICES:'1',CUDA_DEVICE_ORDER:'PCI_BUS_ID'};
    assert.equal(admission(cuda,'win32'),`tests::load_progress_acceptance::${selectedCase}`);
    for(const key of keys) for(const invalid of ['0','2','','0,1']) assert.throws(()=>admission({...cuda,[key]:invalid},'win32'),/required/);
    assert.throws(()=>admission({...cuda,SCENEWORKS_GPU_ID:'0',CUDA_VISIBLE_DEVICES:'0',NVIDIA_VISIBLE_DEVICES:'0'},'win32'),/required/);
    const child=childEnvironment(cuda,'/owned/state','/owned/evidence','win32');
    const native=nativeTestEnvironment(child);
    for(const key of keys) { assert.equal(child[key],'1'); assert.equal(native[key],'1'); }
    const input={profile:'load-progress-acceptance',ref:env.LOAD_PROGRESS_SOURCE_SHA,inference_sha:env.LOAD_PROGRESS_INFERENCE_SHA,backend:'candle',moss_options_json:JSON.stringify({case:selectedCase,hf_hub_cache:'E:/hub',build_only:false})};
    assert.equal(dispatchOptions(input,input.ref).case,selectedCase);
    assert.equal(dispatchOptions(input,input.ref).backend,'cuda');
  }
});
test('workflow preflight normalizes Windows artifact paths and preserves resource/source refusal', async()=>{
  const selected={...env,LOAD_PROGRESS_BACKEND:'cuda',LOAD_PROGRESS_CASE:'cuda_all',DISPATCH_SHA:env.LOAD_PROGRESS_SOURCE_SHA,LOAD_PROGRESS_OUTPUT:'D:\\runner\\_work\\SceneWorks\\SceneWorks/../load-progress-123-1',SCENEWORKS_GPU_ID:'1',CUDA_VISIBLE_DEVICES:'1',NVIDIA_VISIBLE_DEVICES:'1',CUDA_DEVICE_ORDER:'PCI_BUS_ID'}; // dev-host: allow-path test fixture
  const actual=workflowEnvironment(selected,'win32');
  assert.equal(actual.output,'directory=D:/runner/_work/SceneWorks/load-progress-123-1\n');
  // Only the output folder is exported: cargo builds into the checkout's dev-host slot, never a job folder.
  assert.equal(actual.environment,'LOAD_PROGRESS_OUTPUT=D:\\runner\\_work\\SceneWorks\\load-progress-123-1\n'); // dev-host: allow-path test fixture
  assert.throws(()=>workflowEnvironment({...selected,DISPATCH_SHA:'c'.repeat(40)},'win32'),/dispatch/);
  assert.throws(()=>workflowEnvironment({...selected,CUDA_VISIBLE_DEVICES:'0'},'win32'),/required/);
  assert.throws(()=>workflowEnvironment({...selected,LOAD_PROGRESS_OUTPUT:'D:/output\ninjected=yes'},'win32'),/absolute/);
  const mac={...env,LOAD_PROGRESS_BACKEND:'mlx',DISPATCH_SHA:env.LOAD_PROGRESS_SOURCE_SHA,LOAD_PROGRESS_MAC_GO:'false'};
  assert.throws(()=>workflowEnvironment(mac,'darwin'),/explicit.*go/);
  assert.equal(workflowEnvironment({...mac,BUILD_ONLY:'true'},'darwin').output,'directory=/tmp/load-progress-case\n');
  const workflow=await readFile(new URL('../.github/workflows/load-progress-acceptance.yml',import.meta.url),'utf8');
  assert.match(workflow,/id: preflight-cuda\n        if: \$\{\{ inputs.backend == 'cuda' \|\| inputs.backend == 'cpu' \}\}\n        shell: powershell/);
  assert.match(workflow,/id: preflight-mlx\n        if: \$\{\{ inputs.backend == 'mlx' \}\}\n        shell: bash/);
  assert.match(workflow,/node scripts\/load-progress-acceptance.mjs --workflow-preflight/);
  assert.match(workflow,/steps.preflight-cuda.outputs.directory \|\| steps.preflight-mlx.outputs.directory/);
  assert.doesNotMatch(workflow,/path: \|[\s\S]*github.workspace.*\/\.\.\//);
});
test('actual CUDA acceptance owns the shared UUID lease while build-only stays outside it',async()=>{
  const workflow=await readFile(new URL('../.github/workflows/load-progress-acceptance.yml',import.meta.url),'utf8');
  assert.match(workflow,/if "%BUILD_ONLY%"=="true" \(node scripts\/load-progress-acceptance.mjs --build-only\) else \(python -I scripts\/ci\/windows_cuda_execution.py --actor load-progress-acceptance --budget-minutes %LOAD_PROGRESS_CUDA_BUDGET_MINUTES% --cuda-ordinals 0 --probe-visible 1 --require-physical-index 1 -- node scripts\/load-progress-acceptance.mjs\)/);
  // The existing cases keep their 170-minute budget; Qwen4, Gemma 4 and LTX catalog training get longer.
  assert(workflow.includes(`LOAD_PROGRESS_CUDA_BUDGET_MINUTES: \${{ (startsWith(inputs.case, 'qwen4_') || startsWith(inputs.case, 'gemma4_') || inputs.case == '${LTX_CATALOG_CASE}') && '400' || '170' }}`));
  for(const key of ['SCENEWORKS_GPU_ID','CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES']) {
    const assignment=workflow.split('\n').find(line=>line.trimStart().startsWith(`${key}:`));
    assert(assignment.includes("inputs.backend == 'cuda' && '1'"),`${key} must select physical1`);
    assert(!assignment.includes("'0'"),`${key} must leave physical0 alone`);
  }
  const controller=await readFile(new URL('./load-progress-acceptance.mjs',import.meta.url),'utf8');
  assert.match(controller,/nvidia-smi',\['-i','1','--query-gpu/);
  assert.match(controller,/device = \{gpuId:'1',cudaVisibleDevices:'1',nvidiaVisibleDevices:'1'/);
  assert.match(workflow,/sceneworks-cuda-execution-\$\{\{ github.run_id \}\}-\$\{\{ github.run_attempt \}\}-load-progress-acceptance\//);
});
test('child setup keeps frozen cache and device but removes credentials and mutable app state',()=>{
  const child=childEnvironment({...env,HF_TOKEN:'private',GH_TOKEN:'private',SCENEWORKS_DATA_DIR:'/production',SCENEWORKS_GPU_ID:'1',HF_HUB_CACHE:'/frozen/hub',SCENEWORKS_METAL_EXECUTION_LOCK_FD:'5',SW_CI_CUDA_EXECUTION_ACTIVE:'load-progress-acceptance'},'/owned/state','/owned/evidence');
  assert.equal(child.HF_TOKEN,undefined);assert.equal(child.GH_TOKEN,undefined);assert.equal(child.SCENEWORKS_DATA_DIR,undefined);
  assert.equal(child.HF_HUB_CACHE,'/frozen/hub');assert.equal(child.SCENEWORKS_GPU_ID,'1');assert.equal(child.SCENEWORKS_METAL_EXECUTION_LOCK_FD,'5');
  assert.equal(child.HF_HUB_OFFLINE,'1');assert.equal(child.TRANSFORMERS_OFFLINE,'1');assert.equal(child.CARGO_BUILD_JOBS,'2');
  assert.equal(child.SW_CI_CUDA_EXECUTION_ACTIVE,'load-progress-acceptance');
});
test('Windows child retains toolchain search path once before adding the ORT DLL directory',()=>{
  const child=childEnvironment({...env,Path:'C:\\Rust\\bin;C:\\MSVC\\bin'},'/owned/state','/owned/evidence','win32');
  assert.equal(child.PATH,'C:\\Rust\\bin;C:\\MSVC\\bin');
  assert.deepEqual(Object.keys(child).filter(key=>key.toLowerCase()==='path'),['PATH']);
  child.PATH='C:\\ORT;'+child.PATH;
  assert.equal(child.PATH,'C:\\ORT;C:\\Rust\\bin;C:\\MSVC\\bin');
});
test('all four real cases are ignored and the existing eight-cell campaign remains separate',async()=>{
  const source=await readFile(new URL('../apps/rust-api/src/tests/load_progress_acceptance.rs',import.meta.url),'utf8');
  for(const selected of NATIVE_CASES) assert.match(source,new RegExp('#\\[ignore = "sc27984[^\\n]+\\nasync fn '+selected+'\\('));
  const controller=await readFile(new URL('./load-progress-acceptance.mjs',import.meta.url),'utf8');
  assert.match(controller,/--no-run/);assert.match(controller,/--ignored/);assert.match(controller,/--exact/);
  assert.doesNotMatch(controller,/moss-training-acceptance\.mjs|memory-catalog-campaign/);
});

test('registered dispatcher selects only bounded profile cases and rejects wrong source/options before native setup',()=>{
  const base={profile:'load-progress-acceptance',ref:'a'.repeat(40),inference_sha:'b'.repeat(40),backend:'candle',moss_options_json:JSON.stringify({case:'image_cuda',hf_hub_cache:'E:/huggingface/hub'})};
  assert.deepEqual(dispatchOptions(base,base.ref),{case:'image_cuda',backend:'cuda',hf_hub_cache:'E:/huggingface/hub',build_only:true,mac_go:false});
  assert.throws(()=>dispatchOptions({...base,profile:'catalog'},base.ref));
  assert.throws(()=>dispatchOptions(base,'c'.repeat(40)),/exact dispatched/);
  for(const options of [{case:'all',hf_hub_cache:'E:/hub'},{case:'image_mlx',hf_hub_cache:'E:/hub'},{case:'image_cuda',hf_hub_cache:'relative'},{case:'image_cuda',hf_hub_cache:'E:/hub',unknown:true},{case:'image_cuda',hf_hub_cache:'E:/hub',build_only:'false'}]) assert.throws(()=>dispatchOptions({...base,moss_options_json:JSON.stringify(options)},base.ref));
  const mlx={...base,backend:'mlx',moss_options_json:JSON.stringify({case:'image_mlx',hf_hub_cache:'/frozen/hub',build_only:false})};
  assert.throws(()=>dispatchOptions(mlx,mlx.ref),/explicit.*go/);
  assert.equal(dispatchOptions({...mlx,moss_options_json:JSON.stringify({case:'image_mlx',hf_hub_cache:'/frozen/hub',build_only:false,mac_go:true})},mlx.ref).build_only,false);
});
test('manual profile calls only dedicated acceptance and keeps catalog and MOSS campaign conditions separate',async()=>{
  const dispatcher=await readFile(new URL('../.github/workflows/memory-catalog-campaign.yml',import.meta.url),'utf8');
  assert.match(dispatcher,/if \(i.profile === 'load-progress-acceptance'\) \{ emit\('enabled','false'\)/);
  assert.match(dispatcher,/uses: \.\/\.github\/workflows\/load-progress-acceptance.yml/);
  assert.match(dispatcher,/inputs.profile == '' \|\| inputs.profile == 'catalog'/);
  const workflow=await readFile(new URL('../.github/workflows/load-progress-acceptance.yml',import.meta.url),'utf8');
  assert.match(workflow,/workflow_dispatch:/);assert.match(workflow,/workflow_call:/);assert.doesNotMatch(workflow,/^  (push|pull_request|schedule):/m);
});

test('cache preflight stats only exact frozen files and retains all missing component names',async()=>{
  const manifest=[{id:'chatterbox_tts',downloads:[{repo:'Example/Audio',revision:'a'.repeat(40),files:['model.safetensors']},{repo:'Example/Codec',revision:'b'.repeat(40),componentId:'codec',files:['weights.safetensors']}]}];
  const result=await cacheInventory('/nonexistent-sc27980-hub','audio',manifest);
  assert.equal(result.requiredFiles,2);assert.equal(result.presentFiles,0);assert.equal(result.missing.length,2);assert.equal(result.missing[1].component,'codec');
  assert.equal(result.totalPresentBytes,0);
});

test('ORT session construction is a separate CPU case, never part of any GPU case',()=>{
  assert.equal(ORT_FILTER,'model_io::tests::external_initializer_session_creation_acceptance');
  assert.equal(ortSmokeRequired('ort_cpu','win32'),true);
  for(const selected of [...NATIVE_CASES,'cuda_all']) assert.equal(ortSmokeRequired(selected,'win32'),false);
  for(const selected of CASES) assert.equal(ortSmokeRequired(selected,'darwin'),false);
});

test('ORT smoke uses only the CI-staged runtime, never the SceneWorks app data',async()=>{
  const appData={APPDATA:'C:\\Users\\runner\\AppData\\Roaming',LOCALAPPDATA:'C:\\Users\\runner\\AppData\\Local'}; // dev-host: allow-path test fixture
  const staged='C:\\actions\\_temp\\load-progress-ort-1-1\\runtime\\ort\\onnxruntime.dll'; // dev-host: allow-path test fixture
  assert.equal(ortRuntimePath({...appData,ORT_DYLIB_PATH:staged}),staged);
  assert.throws(()=>ortRuntimePath(appData),/ORT_DYLIB_PATH/);
  for(const bad of ['onnxruntime.dll','C:\\ort\\other.dll']) assert.throws(()=>ortRuntimePath({...appData,ORT_DYLIB_PATH:bad}),/ORT_DYLIB_PATH/); // dev-host: allow-path test fixture
  for(const root of [appData.APPDATA,appData.LOCALAPPDATA]) assert.throws(()=>ortRuntimePath({...appData,ORT_DYLIB_PATH:`${root}\\SceneWorks\\gpu-runtime\\onnxruntime\\onnxruntime.dll`}),/app data/);
  const controller=await readFile(new URL('./load-progress-acceptance.mjs',import.meta.url),'utf8');
  assert.doesNotMatch(controller,/APPDATA,'SceneWorks'/);
  const workflow=await readFile(new URL('../.github/workflows/load-progress-acceptance.yml',import.meta.url),'utf8');
  assert.match(workflow,/scripts\/provision-ort-runtime\.py --output \$output/);
});

test('ORT receipt binds actual session result to bounded byte ranges and refusal coverage',()=>{
  const receipt={kind:'sc27980-ort-session-acceptance',passed:true,executionProvider:'CPUExecutionProvider',tensorValuesVerified:true,outputs:4,externalFileBytes:16777216,selectedExternalBytes:40,nestedExternalData:true,omittedLength:true,aliasesAndOverlaps:true,decimalOffsetPadding:true,sourceModelUnchanged:true,missingTruncatedOverflowRefusals:true};
  assert.doesNotThrow(()=>validateOrtReceipt(receipt));
  for(const [key,value] of [['executionProvider','CUDAExecutionProvider'],['tensorValuesVerified',false],['selectedExternalBytes',16777216],['outputs',0],['sourceModelUnchanged',false],['missingTruncatedOverflowRefusals',false]]) assert.throws(()=>validateOrtReceipt({...receipt,[key]:value}));
});

test('CUDA aggregate selector is explicit and rejected on MLX',()=>{
  const base={profile:'load-progress-acceptance',ref:'a'.repeat(40),inference_sha:'b'.repeat(40),backend:'candle',moss_options_json:JSON.stringify({case:'cuda_all',hf_hub_cache:'E:/huggingface/hub',build_only:false})};
  assert.equal(dispatchOptions(base,base.ref).case,'cuda_all');
  assert.throws(()=>dispatchOptions({...base,backend:'mlx',moss_options_json:JSON.stringify({case:'cuda_all',hf_hub_cache:'/frozen/hub',mac_go:true})},base.ref),/Windows/);
});

// No dev-host in these fixtures: cargo metadata (faked) names the checkout's default build folder.
const cargoDefault=path.resolve('/fixture/cargo-default-build');
const cargoMetadata=(command,args)=>{ assert.deepEqual([command,args[0]],['cargo','metadata']); return JSON.stringify({target_directory:cargoDefault}); };
test('CUDA aggregate runs the existing cases sequentially with one target and independent fresh outputs',async()=>{
  const temp=await mkdtemp(path.join(os.tmpdir(),'sc27980-aggregate-test-'));
  try {
    const selected={...env,LOAD_PROGRESS_CASE:'cuda_all',LOAD_PROGRESS_OUTPUT:path.join(temp,'attempt')};
    const calls=[];
    const result=await runCudaAll(selected,{},async (child,options)=>{
      calls.push(child);
      assert.deepEqual(options,{});
      return {case:child.LOAD_PROGRESS_CASE,status:'passed',sourceSha:child.LOAD_PROGRESS_SOURCE_SHA,inferenceSha:child.LOAD_PROGRESS_INFERENCE_SHA};
    },{exec:cargoMetadata});
    assert.equal(result.status,'passed');
    assert.deepEqual(calls.map(child=>child.LOAD_PROGRESS_CASE),CUDA_CASES);
    // All three build in the checkout's one build folder (no dev-host here: cargo's default), named in the receipt.
    assert.ok(calls.every(child=>!('LOAD_PROGRESS_TARGET_DIR' in child)));
    assert.equal(new Set(calls.map(child=>child.LOAD_PROGRESS_OUTPUT)).size,3);
    assert.deepEqual(calls.filter(child=>ortSmokeRequired(child.LOAD_PROGRESS_CASE,'win32')).map(child=>child.LOAD_PROGRESS_CASE),[]);
    const saved=JSON.parse(await readFile(path.join(selected.LOAD_PROGRESS_OUTPUT,'evidence/controller.json'),'utf8'));
    assert.deepEqual(saved.cases.map(item=>item.case),CUDA_CASES);
    assert.equal(saved.status,'passed');
    assert.equal(saved.target,cargoDefault);
  } finally { await rm(temp,{recursive:true,force:true}); }
});

for(const options of [{buildOnly:true},{checkOnly:true}]) {
  test(`CUDA aggregate ${options.buildOnly?'build-only':'check-only'} prepares once and cannot claim acceptance`,async()=>{
    const temp=await mkdtemp(path.join(os.tmpdir(),'sc27980-aggregate-mode-test-'));
    try {
      const calls=[];
      const expected=options.buildOnly?'compiled-no-model-execution':'checked-no-model-execution';
      const result=await runCudaAll({...env,LOAD_PROGRESS_CASE:'cuda_all',LOAD_PROGRESS_OUTPUT:path.join(temp,'attempt')},options,async (child,mode)=>{
        calls.push(child.LOAD_PROGRESS_CASE); assert.deepEqual(mode,options);
        return {case:child.LOAD_PROGRESS_CASE,status:expected,sourceSha:child.LOAD_PROGRESS_SOURCE_SHA,inferenceSha:child.LOAD_PROGRESS_INFERENCE_SHA};
      },{exec:cargoMetadata});
      assert.deepEqual(calls,['image_cuda']); assert.equal(result.status,expected);assert.notEqual(result.status,'passed');
    } finally { await rm(temp,{recursive:true,force:true}); }
  });
}

test('CUDA aggregate fails closed without running later cases or losing prior receipts',async()=>{
  const temp=await mkdtemp(path.join(os.tmpdir(),'sc27980-aggregate-fail-test-'));
  try {
    const calls=[],output=path.join(temp,'attempt');
    await assert.rejects(runCudaAll({...env,LOAD_PROGRESS_CASE:'cuda_all',LOAD_PROGRESS_OUTPUT:output},{},async child=>{
      calls.push(child.LOAD_PROGRESS_CASE);
      if(child.LOAD_PROGRESS_CASE==='audio') throw new Error('owned audio failed');
      return {case:child.LOAD_PROGRESS_CASE,status:'passed',sourceSha:child.LOAD_PROGRESS_SOURCE_SHA,inferenceSha:child.LOAD_PROGRESS_INFERENCE_SHA};
    },{exec:cargoMetadata}),/owned audio failed/);
    assert.deepEqual(calls,['image_cuda','audio']);
    const saved=JSON.parse(await readFile(path.join(output,'evidence/controller.json'),'utf8'));
    assert.equal(saved.status,'failed'); assert.deepEqual(saved.cases.map(item=>item.case),['image_cuda']);
    assert.deepEqual(saved.requiredCases,CUDA_CASES);
  } finally { await rm(temp,{recursive:true,force:true}); }
});

test('acceptance concurrency preserves distinct pending dispatches on both backends',async()=>{
  const workflow=await readFile(new URL('../.github/workflows/load-progress-acceptance.yml',import.meta.url),'utf8');
  assert.match(workflow,/group: \$\{\{ format\('load-progress-\{0\}-\{1\}-\{2\}', inputs.backend, github.run_id, github.run_attempt\) \}\}/);
  assert.doesNotMatch(workflow,/windows-candle-gpu-real-weights/);
  assert.match(workflow,/cancel-in-progress: false/);
  for(const selected of CUDA_CASES) assert(workflow.includes('/'+selected+'/evidence/'),'aggregate child evidence must be uploaded');
});

test('API test target owns the actual registered acceptance module rather than the CLI binary',async()=>{
  const manifest=await readFile(new URL('../apps/rust-api/Cargo.toml',import.meta.url),'utf8');
  const packageName=/^name = "([^"]+)"/m.exec(manifest)[1];
  assert.deepEqual(API_TEST_TARGET.args,['--lib']);
  assert.equal(API_TEST_TARGET.name,packageName.replaceAll('-','_'));
  const library=await readFile(new URL('../'+API_TEST_TARGET.source,import.meta.url),'utf8');
  assert.match(library,/#\[cfg\(test\)\]\s*mod tests;/);
  const modules=await readFile(new URL('../apps/rust-api/src/tests/mod.rs',import.meta.url),'utf8');
  assert.match(modules,/mod load_progress_acceptance;/);
  const cases=await readFile(new URL('../apps/rust-api/src/tests/load_progress_acceptance.rs',import.meta.url),'utf8');
  for(const selected of NATIVE_CASES) assert(cases.includes(`async fn ${selected}()`));
});

test('zero-match and unrelated libtest listings cannot reach acceptance execution',()=>{
  const selected='tests::load_progress_acceptance::image_cuda';
  assert.deepEqual(ignoredTestRegistration(`${selected}: test\r\n\r\n1 test, 0 benchmarks\r\n`,selected),{filter:selected,registered:true});
  for(const listing of ['0 tests, 0 benchmarks\n','tests::other: test\n1 test, 0 benchmarks\n',`${selected}: test\ntests::other: test\n2 tests, 0 benchmarks\n`]) assert.throws(()=>ignoredTestRegistration(listing,selected),/exact ignored test is not registered/);
});

const cpuEnv={...env,LOAD_PROGRESS_CASE:'ort_cpu',LOAD_PROGRESS_BACKEND:'cpu',SCENEWORKS_GPU_ID:'cpu',CUDA_VISIBLE_DEVICES:'',NVIDIA_VISIBLE_DEVICES:''};
test('CPU selector is independent of model cache and Mac go, with exact source and worker filter',()=>{
  const inputs={profile:'load-progress-acceptance',ref:env.LOAD_PROGRESS_SOURCE_SHA,inference_sha:env.LOAD_PROGRESS_INFERENCE_SHA,backend:'candle',moss_options_json:JSON.stringify({case:'ort_cpu',build_only:false})};
  assert.deepEqual(dispatchOptions(inputs,inputs.ref),{case:'ort_cpu',backend:'cpu',hf_hub_cache:'',build_only:false,mac_go:false});
  assert.throws(()=>dispatchOptions({...inputs,backend:'mlx'},inputs.ref),/Windows candle/);
  assert.throws(()=>dispatchOptions(inputs,'c'.repeat(40)),/exact dispatched/);
  assert.equal(admission(cpuEnv,'win32'),ORT_FILTER);
  assert.throws(()=>admission(cpuEnv,'darwin'),/Windows/);
  for(const key of ['CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES']) assert.throws(()=>admission({...cpuEnv,[key]:'0'},'win32'),/empty/);
  assert.throws(()=>admission({...cpuEnv,SCENEWORKS_GPU_ID:'0'},'win32'),/CPU device/);
  for(const selectedCase of [...NATIVE_CASES,'cuda_all']) assert.throws(()=>admission({...cpuEnv,LOAD_PROGRESS_CASE:selectedCase},'win32'),/case\/backend mismatch/);
  for(const backend of ['cuda','mlx']) assert.throws(()=>admission({...cpuEnv,LOAD_PROGRESS_BACKEND:backend},'win32'),/case\/backend mismatch/);
  const preflight={...cpuEnv,DISPATCH_SHA:env.LOAD_PROGRESS_SOURCE_SHA,LOAD_PROGRESS_OUTPUT:'C:/acceptance/ort'}; // dev-host: allow-path test fixture
  assert.doesNotThrow(()=>workflowEnvironment(preflight,'win32'));
  assert.throws(()=>workflowEnvironment({...preflight,LOAD_PROGRESS_BACKEND:undefined},'win32'),/explicit workflow backend/);
  const child=childEnvironment({...cpuEnv,CUDA_VISIBLE_DEVICES:'0',NVIDIA_VISIBLE_DEVICES:'0'},'state','evidence','win32');
  assert.equal(child.SCENEWORKS_GPU_ID,'cpu'); assert.equal(child.CUDA_VISIBLE_DEVICES,''); assert.equal(child.NVIDIA_VISIBLE_DEVICES,'');
});
test('dedicated CPU route preserves GPU guards and bypasses model compilation, inventory and device probes',async()=>{
  const controller=await readFile(new URL('./load-progress-acceptance.mjs',import.meta.url),'utf8');
  const workflow=await readFile(new URL('../.github/workflows/load-progress-acceptance.yml',import.meta.url),'utf8');
  const fixture=await readFile(new URL('../crates/sceneworks-worker/src/model_io.rs',import.meta.url),'utf8');
  assert.match(controller,/if\(!cpu\) receipt.binary=await compileTest\('sceneworks-rust-api'/);
  assert.match(controller,/if \(!buildOnly && !cpu\)/);
  assert.match(controller,/if\(cpu\) \{\s+receipt.device=\{executionProvider:'CPUExecutionProvider'/);
  assert.match(controller,/process.env.LOAD_PROGRESS_CASE!=='ort_cpu' && await enterMacMetalExecution/);
  assert.match(workflow,/inputs.backend == 'cpu' && fromJSON\('\["self-hosted","Windows","X64","cuda"\]'/);
  const gpuStep=workflow.split('      - name: Compile then execute the selected bounded CUDA jobs')[1].split('      - name:')[0];
  assert.match(gpuStep,/if: \$\{\{ inputs.backend == 'cuda' \}\}/);
  assert.match(gpuStep,/windows_cuda_execution.py/);
  const cpuStep=workflow.split('      - name: Compile then execute only the explicit CPU ORT fixture')[1].split('      - name:')[0];
  assert.match(cpuStep,/if: \$\{\{ inputs.backend == 'cpu' \}\}/);
  assert.doesNotMatch(cpuStep,/windows_cuda_execution|nvidia-smi|metal/);
  assert.doesNotMatch(cpuStep,/functional-coexistence/);
  const mlxStep=workflow.split('      - name: Compile then execute the one selected MLX case')[1].split('      - name:')[0];
  assert.doesNotMatch(mlxStep,/functional-coexistence|windows_cuda_execution/);
  assert.doesNotMatch(workflow,/--admission-policy/);
  assert.match(gpuStep,/--actor load-progress-acceptance --budget-minutes %LOAD_PROGRESS_CUDA_BUDGET_MINUTES% --cuda-ordinals 0 --probe-visible 1 --require-physical-index 1 /);
  assert.match(fixture,/with_no_environment_execution_providers\(\)/);
  assert.match(fixture,/with_execution_providers\(\[ort::ep::CPU::default\(\).build\(\).error_on_failure\(\)\]\)/);
  assert.match(fixture,/"executionProvider":"CPUExecutionProvider"/);
});


test('outside-checkout boundary accepts the exact parent while retaining same-volume and containment refusals',()=>{
  const checkout='D:\\actions-runner-3\\_work\\SceneWorks\\SceneWorks';
  const parent=path.win32.dirname(checkout);
  assert.equal(path.win32.relative(checkout,parent),'..');
  assert.equal(outsideCheckout(checkout,parent,path.win32),true);
  assert.equal(outsideCheckout(checkout,path.win32.join(parent,'load-progress-41175299803-1'),path.win32),true);
  assert.equal(outsideCheckout(checkout,'E:\\outside',path.win32),false);
  assert.equal(outsideCheckout(checkout,checkout,path.win32),false);
  assert.equal(outsideCheckout(checkout,path.win32.join(checkout,'nested'),path.win32),false);
  assert.equal(outsideCheckout('/runner/SceneWorks/SceneWorks','/runner/SceneWorks',path.posix),true);
  assert.equal(outsideCheckout('/runner/SceneWorks/SceneWorks','/runner/SceneWorks/SceneWorks/nested',path.posix),false);
});
test('fresh sibling creates evidence while checkout, inside, symlink-inside and reused attempts are refused',async()=>{
  const temp=await realpath(await mkdtemp(path.join(os.tmpdir(),'sc27980-output-boundary-')));
  try {
    const checkout=path.join(temp,'SceneWorks'); await mkdir(checkout);
    const output=path.join(temp,'load-progress-attempt');
    const created=await freshOutput(output,checkout);
    assert.equal(created.output,output); assert((await stat(created.evidence)).isDirectory());
    await assert.rejects(freshOutput(output,checkout),{code:'EEXIST'});
    await assert.rejects(freshOutput(checkout,checkout),/output must be outside checkout/);
    await assert.rejects(freshOutput(path.join(checkout,'nested'),checkout),/output must be outside checkout/);
    const link=path.join(temp,'linked-checkout'); await symlink(checkout,link,'junction');
    await assert.rejects(freshOutput(path.join(link,'attempt'),checkout),/output parent must physically be outside checkout/);
  } finally { await rm(temp,{recursive:true,force:true}); }
});


test('native libtest matches the production worker stack despite ambient overrides, without changing preparation',async()=>{
  assert.equal(NATIVE_TEST_STACK_BYTES,8*1024*1024);
  const worker=await readFile(new URL('../crates/sceneworks-worker/src/lib.rs',import.meta.url),'utf8');
  assert.match(worker,/pub const WORKER_ENTRY_STACK_BYTES: usize = 8 \* 1024 \* 1024;/);
  const established=await readFile(new URL('./moss-training-acceptance.mjs',import.meta.url),'utf8');
  assert.match(established,/export const NATIVE_TEST_STACK_BYTES = 8 \* 1024 \* 1024;/);
  for(const selectedCase of CASES) {
    for(const ambient of [undefined,'65536','33554432']) {
      const original={...cpuEnv,LOAD_PROGRESS_CASE:selectedCase,RUST_MIN_STACK:ambient};
      const preparation=childEnvironment(original,'state','evidence','win32');
      const native=nativeTestEnvironment(preparation);
      assert.equal(native.RUST_MIN_STACK,String(NATIVE_TEST_STACK_BYTES));
      assert.equal(preparation.RUST_MIN_STACK,ambient);
      assert.equal(original.RUST_MIN_STACK,ambient);
      assert.equal(native.SCENEWORKS_GPU_ID,preparation.SCENEWORKS_GPU_ID);
      assert.equal(native.CUDA_VISIBLE_DEVICES,preparation.CUDA_VISIBLE_DEVICES);
    }
  }
  const controller=await readFile(new URL('./load-progress-acceptance.mjs',import.meta.url),'utf8');
  assert.match(controller,/\['native','ort-native'\].includes\(name\)\?nativeTestEnvironment\(childEnv\):childEnv/);
  assert.match(controller,/libtestStackBytes:NATIVE_TEST_STACK_BYTES/);
});

test('SenseNova execution uses the selected self-hosted Actions Mac or the guarded GPU1 lane', async () => {
  const mac = {...env, LOAD_PROGRESS_CASE:'sensenova_q4', LOAD_PROGRESS_MAC_GO:'false', GITHUB_ACTIONS:'true', RUNNER_ENVIRONMENT:'self-hosted', RUNNER_NAME:'nax-macos-2'};
  assert.equal(admission(mac, 'darwin'), 'tests::load_progress_acceptance::sensenova');
  const primary = {...mac, RUNNER_NAME:'nax-macos', LOAD_PROGRESS_MAC_GO:'true'};
  assert.equal(admission(primary, 'darwin'), 'tests::load_progress_acceptance::sensenova');
  for (const runner of [mac, primary]) {
    assert.throws(() => admission({...runner, RUNNER_ENVIRONMENT:'github-hosted'}, 'darwin'), /self-hosted/);
    assert.throws(() => admission({...runner, GITHUB_ACTIONS:'false'}, 'darwin'), /self-hosted/);
  }
  for (const change of [{RUNNER_NAME:'nax-macos'}, {LOAD_PROGRESS_MAC_GO:'true'}]) {
    assert.throws(() => admission({...mac, ...change}, 'darwin'), /selected self-hosted/);
  }
  assert.throws(() => admission({...mac, LOAD_PROGRESS_CASE:'image_mlx'}, 'darwin'), /explicit.*go/);
  const input = {profile:'load-progress-acceptance',ref:env.LOAD_PROGRESS_SOURCE_SHA,inference_sha:env.LOAD_PROGRESS_INFERENCE_SHA,backend:'mlx',moss_options_json:JSON.stringify({case:'sensenova_q4',hf_hub_cache:'/frozen/hub',build_only:false})};
  assert.equal(dispatchOptions(input,input.ref).build_only,false);
  const cuda = {...env,LOAD_PROGRESS_CASE:'sensenova_bf16',CUDA_DEVICE_ORDER:'PCI_BUS_ID',SCENEWORKS_GPU_ID:'1',CUDA_VISIBLE_DEVICES:'1',NVIDIA_VISIBLE_DEVICES:'1'};
  assert.equal(admission(cuda,'win32'),'tests::load_progress_acceptance::sensenova');
  assert.throws(() => admission({...cuda,CUDA_VISIBLE_DEVICES:'0'},'win32'),/required/);
  const workflow = await readFile(new URL('../.github/workflows/load-progress-acceptance.yml',import.meta.url),'utf8');
  assert.match(workflow,/startsWith\(inputs.case, 'sensenova_'\) && !inputs.mac_go && fromJSON\('\["self-hosted","macOS","ARM64","rw-llm"\]'/);
  const rust = await readFile(new URL('../apps/rust-api/src/tests/load_progress_acceptance.rs',import.meta.url),'utf8');
  assert.match(rust,/#\[ignore = "SW-7189 [^"]+"\]\s*async fn sensenova\(\)/);
});

test('SenseNova cache preflight inventories only the selected backend and immutable tier', async () => {
  const hub = await mkdtemp(path.join(os.tmpdir(), 'sw-7189-cache-'));
  const files = ['q4/config.json','q4/model.safetensors'];
  const mac = {repo:'SceneWorks/fixture-mlx',revision:'a'.repeat(40),variant:'q4',platforms:['macos'],files};
  const cuda = {...mac,repo:'SceneWorks/fixture-candle',revision:'b'.repeat(40),platforms:['windows','linux']};
  const models = (rows) => [{id:'vision_sensenova_loop_9b',downloads:rows}];
  try {
    const directory = path.join(hub,'models--SceneWorks--fixture-mlx','snapshots',mac.revision,'q4');
    await mkdir(directory,{recursive:true});
    const {writeFile} = await import('node:fs/promises');
    await writeFile(path.join(directory,'config.json'),'{}');
    const inventory = await cacheInventory(hub,'sensenova_q4',models([mac,cuda]),'darwin');
    assert.equal(inventory.tier,'q4');
    assert.equal(inventory.requiredFiles,2);
    assert.equal(inventory.presentFiles,1);
    assert.deepEqual(inventory.missing.map(row => [row.repo,row.revision,row.file]),[[mac.repo,mac.revision,files[1]]]);
    const candle = await cacheInventory(hub,'sensenova_q4',models([mac,cuda]),'win32');
    assert(candle.files.every(row => row.repo === cuda.repo));
    await assert.rejects(cacheInventory(hub,'sensenova_q8',models([mac,cuda]),'darwin'), /one published row/);
    await assert.rejects(cacheInventory(hub,'sensenova_q4',models([mac,mac]),'darwin'), /one published row/);
    await assert.rejects(cacheInventory(hub,'sensenova_q4',models([{...mac,revision:'main'}]),'darwin'), /immutable/);
    await assert.rejects(cacheInventory(hub,'sensenova_q4',models([{...mac,platforms:['macos','windows']}]),'darwin'), /backend-specific/);
    await assert.rejects(cacheInventory(hub,'sensenova_q4',models([{...mac,revision:'0'.repeat(40)}]),'darwin'), /not published/);
    const upstream = {repo:'sensenova/SenseNova-Loop-9B',revision:'3e1ba6e8ac98090f9f7c03a55f26269eb3850fb6',variant:'bf16',files:['config.json','generation_config.json','tokenizer.json','tokenizer_config.json','chat_template.jinja','preprocessor_config.json','processor_config.json','video_preprocessor_config.json','model.safetensors.index.json',...Array.from({length:11},(_,i)=>'model-'+String(i+1).padStart(5,'0')+'.safetensors')]};
    await assert.rejects(cacheInventory(hub,'sensenova_bf16',models([{...upstream,revision:'b'.repeat(40)}]),'win32'));
    await assert.rejects(cacheInventory(hub,'sensenova_bf16',models([{...upstream,files:upstream.files.slice(0,-1)}]),'win32'), /official shard/);
    const bf16 = await cacheInventory(hub,'sensenova_bf16',models([mac,cuda,upstream]),'win32');
    assert.equal(bf16.requiredFiles,20);
    assert.equal(bf16.presentFiles,0);
  } finally {
    await rm(hub,{recursive:true,force:true});
  }
});

test('only missing public tiers in an execution can enter Hub provisioning', () => {
  for (const name of ['sensenova_q4', 'sensenova_q8']) {
    assert.equal(needsPublicProvision(name, {missing:['weights']}, {}), true);
    assert.equal(needsPublicProvision(name, {missing:[]}, {}), false);
    assert.equal(needsPublicProvision(name, {missing:['weights']}, {buildOnly:true}), false);
    assert.equal(needsPublicProvision(name, {missing:['weights']}, {checkOnly:true}), false);
    assert.equal(needsPublicProvision(name, {missing:[{repo:'sensenova/SenseNova-Loop-9B',file:'mtp.safetensors'}]}, {}), false);
  }
  for (const name of ['sensenova_bf16', 'sensenova_bf16_product', 'image_cuda']) {
    assert.equal(needsPublicProvision(name, {missing:['weights']}, {}), false);
  }
});

test('shipped SenseNova inventory includes the exact companion for every tier without duplicating BF16 config', async () => {
  const hub = await mkdtemp(path.join(os.tmpdir(),'sensenova-companion-'));
  try {
    for (const platform of ['darwin','win32']) {
      for (const tier of ['q4','q8','bf16']) {
        const inventory = await cacheInventory(hub,`sensenova_${tier}`,null,platform);
        const heads = inventory.files.filter(row => row.file === 'mtp.safetensors');
        assert.equal(heads.length,1);
        assert.equal(heads[0].component,'mtp_head');
        assert.equal(heads[0].repo,'sensenova/SenseNova-Loop-9B');
        assert.equal(heads[0].revision,'3e1ba6e8ac98090f9f7c03a55f26269eb3850fb6');
        assert.equal(inventory.files.filter(row => row.repo === heads[0].repo && row.file === 'config.json').length,1);
        if (tier === 'bf16') assert.equal(inventory.requiredFiles,21);
      }
    }
  } finally { await rm(hub,{recursive:true,force:true}); }
});

test('Qwen4 MLX runs only on the self-hosted cv-validation runner and CUDA on the guarded GPU1 lane', async () => {
  for (const selectedCase of QWEN4_CASES) {
    const mac = {...env, LOAD_PROGRESS_CASE:selectedCase, LOAD_PROGRESS_MAC_GO:'false', GITHUB_ACTIONS:'true', RUNNER_ENVIRONMENT:'self-hosted', RUNNER_NAME:'nax-macos-2'};
    assert.equal(admission(mac, 'darwin'), 'tests::load_progress_acceptance::qwen4');
    assert.equal(admission({...mac, LOAD_PROGRESS_MAC_RUNNER:'nax-macos-2'}, 'darwin'), 'tests::load_progress_acceptance::qwen4');
    for (const change of [{RUNNER_NAME:'nax-macos'}, {RUNNER_NAME:'nax-macos', LOAD_PROGRESS_MAC_GO:'true'}, {RUNNER_ENVIRONMENT:'github-hosted'}, {GITHUB_ACTIONS:'false'}, {RUNNER_NAME:undefined}]) {
      assert.throws(() => admission({...mac, ...change}, 'darwin'), /cv-validation/);
    }
    assert.throws(() => admission({...mac, LOAD_PROGRESS_MAC_RUNNER:'nax-macos'}, 'darwin', {execute:false}), /mac_runner/);
    assert.doesNotThrow(() => admission({...mac, RUNNER_NAME:'nax-macos'}, 'darwin', {execute:false}));
    const cuda = {...env, LOAD_PROGRESS_CASE:selectedCase, CUDA_DEVICE_ORDER:'PCI_BUS_ID', SCENEWORKS_GPU_ID:'1', CUDA_VISIBLE_DEVICES:'1', NVIDIA_VISIBLE_DEVICES:'1'};
    assert.equal(admission(cuda, 'win32'), 'tests::load_progress_acceptance::qwen4');
    assert.throws(() => admission({...cuda, CUDA_VISIBLE_DEVICES:'0'}, 'win32'), /required/);
    // The registered dispatcher needs no frozen hub for Qwen4: the run installs its own tier.
    for (const backend of ['mlx', 'candle']) {
      const input = {profile:'load-progress-acceptance',ref:env.LOAD_PROGRESS_SOURCE_SHA,inference_sha:env.LOAD_PROGRESS_INFERENCE_SHA,backend,moss_options_json:JSON.stringify({case:selectedCase,build_only:false})};
      assert.equal(dispatchOptions(input, input.ref).case, selectedCase);
    }
  }
  const workflow = await readFile(new URL('../.github/workflows/load-progress-acceptance.yml',import.meta.url),'utf8');
  assert(workflow.includes(`inputs.backend == 'mlx' && (startsWith(inputs.case, 'qwen4_') || startsWith(inputs.case, 'gemma4_') || inputs.case == '${LTX_CATALOG_CASE}') && fromJSON('${JSON.stringify(QWEN4_RUNNERS.mlx)}')`));
  assert(workflow.includes(`fromJSON('${JSON.stringify(QWEN4_RUNNERS.cuda)}') }}`), 'CUDA cases keep the real-weights Windows labels');
  assert.match(workflow, /options: \[[^\]]*qwen4_q4, qwen4_q8, qwen4_bf16, gemma4_31b_q4, gemma4_31b_q8, gemma4_31b_bf16, gemma4_26b_a4b_q4, gemma4_26b_a4b_q8, gemma4_26b_a4b_bf16\]/);
  assert.match(workflow, /options: \[cv-validation, nax-macos-2\]/);
  assert(workflow.includes(`timeout-minutes: \${{ (startsWith(inputs.case, 'qwen4_') || startsWith(inputs.case, 'gemma4_') || inputs.case == '${LTX_CATALOG_CASE}') && 420 || 180 }}`));
  assert(workflow.includes(`(startsWith(inputs.case, 'qwen4_') || startsWith(inputs.case, 'gemma4_') || inputs.case == '${LTX_CATALOG_CASE}') && '${QWEN4_CUDA_BUDGET_MINUTES}'`));
  assert.doesNotMatch(workflow, /^  (push|pull_request|schedule):/m);
  const rust = await readFile(new URL('../apps/rust-api/src/tests/load_progress_acceptance.rs',import.meta.url),'utf8');
  assert.match(rust, /#\[ignore = "SW-F394 AT5 [^"]+"\]\s*async fn qwen4\(\)/);
  assert.match(rust, /#\[ignore = "SW-F397 AT5 [^"]+"\]\s*async fn gemma4_31b\(\)/);
  assert.match(rust, /#\[ignore = "SW-F397 AT5 [^"]+"\]\s*async fn gemma4_26b_a4b\(\)/);
  const mlx = pinnedModelDispatch('qwen4_q4', 'mlx');
  assert.deepEqual(mlx, {runsOn:QWEN4_RUNNERS.mlx, command:'node scripts/load-progress-acceptance.mjs'});
  const command = pinnedModelDispatch('qwen4_bf16', 'cuda').command;
  assert(workflow.includes(command.replace(String(QWEN4_CUDA_BUDGET_MINUTES), '%LOAD_PROGRESS_CUDA_BUDGET_MINUTES%')), 'the dry run names the workflow command');
});

test('Gemma 4 MLX runs only on the self-hosted cv-validation runner and CUDA on GPU1 with single-tier install plans', async () => {
  assert.deepEqual(GEMMA4_CASES, [
    'gemma4_31b_q4', 'gemma4_31b_q8', 'gemma4_31b_bf16',
    'gemma4_26b_a4b_q4', 'gemma4_26b_a4b_q8', 'gemma4_26b_a4b_bf16',
  ]);
  assert.deepEqual(TIERED_DESCRIBER_CASES, [...QWEN4_CASES, ...GEMMA4_CASES]);
  for (const selectedCase of GEMMA4_CASES) {
    const expectedFamily = selectedCase.startsWith('gemma4_31b_') ? 'gemma4_31b' : 'gemma4_26b_a4b';
    const expectedFilter = `tests::load_progress_acceptance::${expectedFamily}`;
    const mac = {...env, LOAD_PROGRESS_CASE:selectedCase, LOAD_PROGRESS_MAC_GO:'false', GITHUB_ACTIONS:'true', RUNNER_ENVIRONMENT:'self-hosted', RUNNER_NAME:'nax-macos-2'};
    assert.equal(admission(mac, 'darwin'), expectedFilter);
    assert.equal(admission({...mac, LOAD_PROGRESS_MAC_RUNNER:'nax-macos-2'}, 'darwin'), expectedFilter);
    for (const change of [{RUNNER_NAME:'nax-macos'}, {RUNNER_NAME:'nax-macos', LOAD_PROGRESS_MAC_GO:'true'}, {RUNNER_ENVIRONMENT:'github-hosted'}, {GITHUB_ACTIONS:'false'}, {RUNNER_NAME:undefined}]) {
      assert.throws(() => admission({...mac, ...change}, 'darwin'), /cv-validation/);
    }
    assert.throws(() => admission({...mac, LOAD_PROGRESS_MAC_RUNNER:'nax-macos'}, 'darwin', {execute:false}), /mac_runner/);
    const cuda = {...env, LOAD_PROGRESS_CASE:selectedCase, CUDA_DEVICE_ORDER:'PCI_BUS_ID', SCENEWORKS_GPU_ID:'1', CUDA_VISIBLE_DEVICES:'1', NVIDIA_VISIBLE_DEVICES:'1'};
    assert.equal(admission(cuda, 'win32'), expectedFilter);
    assert.throws(() => admission({...cuda, CUDA_VISIBLE_DEVICES:'0'}, 'win32'), /required/);
    for (const backend of ['mlx', 'candle']) {
      const input = {profile:'load-progress-acceptance',ref:env.LOAD_PROGRESS_SOURCE_SHA,inference_sha:env.LOAD_PROGRESS_INFERENCE_SHA,backend,moss_options_json:JSON.stringify({case:selectedCase,build_only:false})};
      assert.equal(dispatchOptions(input, input.ref).case, selectedCase);
    }
    assert.deepEqual(tieredDescriberDispatch(selectedCase, 'mlx'), {runsOn:QWEN4_RUNNERS.mlx, command:'node scripts/load-progress-acceptance.mjs'});
    assert.equal(qwen4Dispatch(selectedCase, 'cuda').runsOn, QWEN4_RUNNERS.cuda);
    for (const platform of ['darwin', 'win32']) {
      const plan = await tieredDescriberInstallPlan(selectedCase, platform);
      const [tierRow, ...companions] = plan.install;
      assert.equal(plan.model, selectedCase.startsWith('gemma4_31b_') ? 'vision_describe_gemma4_31b' : 'vision_describe_gemma4_26b_a4b');
      assert.equal(tierRow.variant, plan.tier);
      assert(tierRow.files.every(file => file.startsWith(`${plan.tier}/`)));
      assert(tierRow.repo.endsWith(platform === 'darwin' ? '-mlx' : '-candle'));
      assert.deepEqual(plan.excluded.map(row => row.variant).sort(), ['bf16','q4','q8'].filter(tier => tier !== plan.tier).sort());
      if (selectedCase.startsWith('gemma4_31b_')) {
        assert.deepEqual(companions.map(row => row.repo), ['google/gemma-4-31B-it-assistant']);
        assert(plan.plannedBytes > tierRow.estimatedSizeBytes);
      } else {
        assert.deepEqual(companions, []);
        assert.equal(plan.plannedBytes, tierRow.estimatedSizeBytes);
      }
    }
  }
});

test('a Qwen4 tier install requests only its own folder and the shared block draft', async () => {
  for (const platform of ['darwin', 'win32']) {
    for (const selectedCase of QWEN4_CASES) {
      const plan = await qwen4InstallPlan(selectedCase, platform);
      const [tierRow, ...companions] = plan.install;
      assert.equal(tierRow.variant, plan.tier);
      assert(tierRow.files.every(file => file.startsWith(`${plan.tier}/`)));
      assert(tierRow.repo.endsWith(platform === 'darwin' ? '-mlx' : '-candle'));
      assert.deepEqual(companions.map(row => row.repo), ['SceneWorks/qwen4-35b-a3b-dflash2-domain']);
      assert.deepEqual(plan.excluded.map(row => row.variant).sort(), ['bf16','q4','q8'].filter(tier => tier !== plan.tier).sort());
      assert(plan.plannedBytes > tierRow.estimatedSizeBytes);
    }
  }
  const manifest = [{id:'vision_describe_qwen4_35b_a3b', downloads:[{repo:'A/x', revision:'a'.repeat(40), variant:'q4', files:['q8/model.safetensors']}]}];
  await assert.rejects(qwen4InstallPlan('qwen4_q4', 'darwin', manifest), /lie in q4/);
  await assert.rejects(qwen4InstallPlan('sensenova_q4', 'darwin'), /Qwen4 case/);
});

test('video motion selects only its ignored CUDA test and installs the pinned q4 tier', async () => {
  const input = {profile:'load-progress-acceptance',ref:env.LOAD_PROGRESS_SOURCE_SHA,inference_sha:env.LOAD_PROGRESS_INFERENCE_SHA,backend:'candle',moss_options_json:JSON.stringify({case:VIDEO_MOTION_CASE,build_only:false})};
  assert.equal(dispatchOptions(input, input.ref).case, VIDEO_MOTION_CASE);
  assert.throws(() => dispatchOptions({...input, backend:'mlx'}, input.ref), /CUDA case needs Windows/);
  const windows = {...env, LOAD_PROGRESS_CASE:VIDEO_MOTION_CASE, LOAD_PROGRESS_OUTPUT:'D:/proof', SCENEWORKS_GPU_ID:'1', CUDA_VISIBLE_DEVICES:'1', NVIDIA_VISIBLE_DEVICES:'1', CUDA_DEVICE_ORDER:'PCI_BUS_ID'};
  assert.equal(admission(windows, 'win32'), 'tests::load_progress_acceptance::qwen4_video_motion');
  assert.throws(() => admission({...windows, SCENEWORKS_GPU_ID:'0'}, 'win32'), /GPU_ID=1/);
  assert.deepEqual(pinnedModelDispatch(VIDEO_MOTION_CASE, 'cuda'), pinnedModelDispatch('qwen4_q4', 'cuda'));
  assert.deepEqual(await qwen4InstallPlan(VIDEO_MOTION_CASE, 'win32'), await qwen4InstallPlan('qwen4_q4', 'win32'));
  assert(!CUDA_CASES.includes(VIDEO_MOTION_CASE));
  const workflow = await readFile(new URL('../.github/workflows/load-progress-acceptance.yml',import.meta.url),'utf8');
  assert.match(workflow, /options: \[[^\]]*qwen4_video_motion/);
  assert.doesNotMatch(workflow, /^  (push|pull_request|schedule):/m);
  const rust = await readFile(new URL('../apps/rust-api/src/tests/load_progress_acceptance.rs',import.meta.url),'utf8');
  assert.match(rust, /#\[ignore = "SW-7456 [^"]+"\]\s*async fn qwen4_video_motion\(\)/);
});

test('LTX catalog training selects one ignored test on the secondary Mac or guarded CUDA device', async () => {
  const caseEnv = {...env, LOAD_PROGRESS_CASE:LTX_CATALOG_CASE, LOAD_PROGRESS_MAC_GO:'false', GITHUB_ACTIONS:'true', RUNNER_ENVIRONMENT:'self-hosted', RUNNER_NAME:'nax-macos-2'};
  const filter = 'tests::load_progress_acceptance::ltx25_catalog_training';
  assert.equal(admission(caseEnv, 'darwin'), filter);
  assert.throws(() => admission({...caseEnv, RUNNER_NAME:'nax-macos', LOAD_PROGRESS_MAC_GO:'true'}, 'darwin'), /secondary cv-validation/);
  const windows = {...caseEnv, LOAD_PROGRESS_OUTPUT:'D:/proof', SCENEWORKS_GPU_ID:'1', CUDA_VISIBLE_DEVICES:'1', NVIDIA_VISIBLE_DEVICES:'1', CUDA_DEVICE_ORDER:'PCI_BUS_ID'};
  assert.equal(admission(windows, 'win32'), filter);
  assert.throws(() => admission({...windows, CUDA_VISIBLE_DEVICES:'0'}, 'win32'), /required/);
  const inputs = {profile:'load-progress-acceptance',ref:env.LOAD_PROGRESS_SOURCE_SHA,inference_sha:env.LOAD_PROGRESS_INFERENCE_SHA,backend:'mlx',moss_options_json:JSON.stringify({case:LTX_CATALOG_CASE,build_only:false,hf_hub_cache:'/owned/hub'})};
  assert.equal(dispatchOptions(inputs, inputs.ref).backend, 'mlx');
  assert.throws(() => dispatchOptions({...inputs,moss_options_json:JSON.stringify({case:LTX_CATALOG_CASE})}, inputs.ref), /absolute existing HF hub/);
  assert(!CUDA_CASES.includes(LTX_CATALOG_CASE));
  const workflow = await readFile(new URL('../.github/workflows/load-progress-acceptance.yml', import.meta.url), 'utf8');
  assert.match(workflow, /options: \[[^\]]*ltx25_catalog_training/);
  assert.doesNotMatch(workflow, /^  (push|pull_request|schedule):/m);
  const rust = await readFile(new URL('../apps/rust-api/src/tests/load_progress_acceptance.rs', import.meta.url), 'utf8');
  assert.match(rust, /#\[ignore = "SW-7458 [^"]+"\]\s*async fn ltx25_catalog_training\(\)/);
});

test('LTX acceptance binds training to all selected offline clips and the one reused clip', () => {
  const controller = {
    platform: 'win32',
    sourceSha: env.LOAD_PROGRESS_SOURCE_SHA,
    inferenceSha: env.LOAD_PROGRESS_INFERENCE_SHA,
  };
  const items = ['first', 'second', 'third'].map(id => ({
    id,
    contentHash: `bytes-${id}`,
    caption: {text: `caption-${id}`},
  }));
  const selection = {sourceOffline: true, dataset: {items}};
  const receipt = {
    case: LTX_CATALOG_CASE,
    status: 'passed',
    sourceSha: controller.sourceSha,
    inferenceSha: controller.inferenceSha,
    training: {
      backend: 'cuda',
      stepsCompleted: 200,
      finalLoss: 0.5,
      adapter: {sha256: 'a'.repeat(64), nonzeroB: 1},
      clips: items.map((item, index) => ({
        itemId: item.id,
        mediaSha256: item.contentHash,
        caption: item.caption.text,
        reused: index === 0,
      })),
    },
  };
  validateLtxCatalogReceipt(receipt, controller, selection);
  assert.throws(() => validateLtxCatalogReceipt(receipt, controller, {
    ...selection,
    sourceOffline: false,
  }), /offline Catalog dataset/);
  const missing = structuredClone(receipt);
  missing.training.clips.pop();
  assert.throws(() => validateLtxCatalogReceipt(missing, controller, selection), /saved media and captions/);
  const wrongCaption = structuredClone(receipt);
  wrongCaption.training.clips[1].caption = 'changed';
  assert.throws(() => validateLtxCatalogReceipt(wrongCaption, controller, selection), /saved media and captions/);
  const duplicateReuse = structuredClone(receipt);
  duplicateReuse.training.clips[1].reused = true;
  assert.throws(() => validateLtxCatalogReceipt(duplicateReuse, controller, selection), /only the first durable clip/);
});

test('LTX asset preflight selects the platform q4 base and exact audio encoder only', async () => {
  const video = (platform, repo) => ({repo,variant:'q4',platforms:[platform],revision:'a'.repeat(40),files:['distilled/q4/*','dev/q4/*']});
  const audio = {repo:'SceneWorks/ltx-2.5-mlx',variant:'q4',componentId:'ltx25_clip_audio_encoder',coRequisite:true,required:'soft',platforms:['macos','windows'],revision:'b'.repeat(40),files:['dev/vae/ltx-2.5-audio-vae-bf16.safetensors'],expectedSha256:'c'.repeat(64),expectedSizeBytes:2048};
  const mac = video('macos','SceneWorks/ltx-2.5-mlx');
  const win = video('windows','SceneWorks/ltx-2.5-candle');
  const manifest = [{id:'ltx_2_5',downloads:[mac,win,audio,{...audio,componentId:'enhancer'}]}];
  assert.deepEqual((await ltxCatalogAssetPlan('darwin',manifest)).install.map(row => row.repo), [mac.repo,audio.repo]);
  const plan = await ltxCatalogAssetPlan('win32',manifest);
  assert.deepEqual(plan.install.map(row => [row.repo,row.revision,row.component]), [[win.repo,win.revision,null],[audio.repo,audio.revision,audio.componentId]]);
  const metadata = (audioSha) => async (url) => ({ok:true,headers:{get:()=>null},json:async()=>url.includes(win.repo)
    ? ['dev/q4/transformer.safetensors','distilled/q4/transformer.safetensors'].map(path => ({type:'file',path,size:1024}))
    : [{type:'file',path:audio.files[0],size:audio.expectedSizeBytes,lfs:{oid:audioSha}}]});
  assert.equal((await resolveInstallFiles(plan,metadata(audio.expectedSha256))).install[1].resolvedBytes, audio.expectedSizeBytes);
  await assert.rejects(resolveInstallFiles(plan,metadata('d'.repeat(64))), /audio encoder digest differs/);
  await assert.rejects(ltxCatalogAssetPlan('win32',[{id:'ltx_2_5',downloads:[win]}]), /audio encoder required/);
});

test('LTX provisions only missing files grouped by their exact public pins', async () => {
  const plan = await ltxCatalogAssetPlan('win32');
  const [primary, audio] = plan.install;
  const missing = [{...primary, file:'dev/q4/vae_encoder.safetensors'},
    {...audio, file:audio.files[0]}, {...primary, file:'distilled/q4/config.json'}];
  assert.deepEqual(ltxProvisionPlans({missing, files:[...missing, {...primary, file:'dev/q4/config.json'}]}), [
    {repo:primary.repo, revision:primary.revision, files:['dev/q4/vae_encoder.safetensors','distilled/q4/config.json']},
    {repo:audio.repo, revision:audio.revision, files:[audio.files[0]]},
  ]);
  assert.deepEqual(ltxProvisionPlans({missing:[]}), []);
  assert.throws(() => ltxProvisionPlans({missing:[{...missing[0], repo:'other/unfrozen'}]}), /pinned published/);
  const temporary = await mkdtemp(path.join(os.tmpdir(), 'ltx-provision-'));
  try {
    const [checkout, output, hub] = ['checkout', 'output', 'hub'].map(name => path.join(temporary, name));
    for (const directory of [checkout, output, hub]) await mkdir(directory);
    assert.equal(await authorizedLtxHub(hub, output, checkout), await realpath(hub));
    await assert.rejects(authorizedLtxHub(checkout, output, checkout), /external Hugging Face cache/);
    await assert.rejects(authorizedLtxHub(temporary, output, checkout), /external Hugging Face cache/);
    await assert.rejects(authorizedLtxHub(output, output, checkout), /external Hugging Face cache/);
  } finally { await rm(temporary, {recursive:true, force:true}); }
});

test('the metadata dry run resolves concrete files and proves other tiers are not requested', async () => {
  assert(globMatches('q4/model-*.safetensors', 'q4/model-00001-of-00002.safetensors'));
  assert(!globMatches('q4/model-*.safetensors', 'q8/model-00001-of-00002.safetensors'));
  assert(!globMatches('q4/config.json', 'q4/configXjson'));
  const plan = await qwen4InstallPlan('qwen4_q4', 'darwin');
  const tree = {};
  const tierRepo = plan.install[0];
  tree[tierRepo.repo] = ['q4','q8','bf16'].flatMap(tier => ['config.json','generation_config.json','processor_config.json','tokenizer.json','tokenizer_config.json','model.safetensors.index.json','model-00001-of-00002.safetensors','model-00002-of-00002.safetensors','ngram-table-00001.safetensors'].map(name => ({type:'file', path:`${tier}/${name}`, size:10})));
  tree[plan.install[1].repo] = [{type:'file', path:'config.json', size:1}, {type:'file', path:'model.safetensors', size:2}, {type:'file', path:'LICENSE', size:3}, {type:'file', path:'README.md', size:4}];
  const fetchImpl = async (url) => {
    const repo = Object.keys(tree).find(name => url.includes(`/api/models/${name}/tree/`));
    return {ok:true, status:200, headers:{get:() => null}, json:async () => tree[repo]};
  };
  const resolved = await resolveInstallFiles(plan, fetchImpl);
  assert.equal(resolved.install[0].resolved.length, 9);
  assert(resolved.install[0].resolved.every(file => file.startsWith('q4/')));
  assert.deepEqual(resolved.install[1].resolved, ['config.json', 'model.safetensors', 'LICENSE']);
  assert.deepEqual(resolved.excluded.map(row => [row.variant, row.requested, row.filesInRepository > 0]), [['q8',0,true],['bf16',0,true]]);
  tree[tierRepo.repo] = tree[tierRepo.repo].filter(file => !file.path.includes('ngram'));
  await assert.rejects(resolveInstallFiles(plan, fetchImpl), /nothing matches q4\/ngram-table/);
});

test('qwen4 cleanup removes only the run-owned hub, in the controller and in an always-run workflow step', async () => {
  const output = await mkdtemp(path.join(os.tmpdir(), 'qwen4-hub-'));
  try {
    const app = path.join(output, 'state', '.tmpA', 'data');
    const hub = path.join(app, 'qwen4-fresh-hub', 'models--x', 'blobs');
    await mkdir(hub, {recursive:true});
    await writeFile(path.join(hub, 'weights'), 'w', 'utf8');
    await writeFile(path.join(app, 'keep.json'), '{}', 'utf8');
    await mkdir(path.join(output, 'state', '.tmpB', 'qwen4-fresh-hub'), {recursive:true});
    await mkdir(path.join(output, 'evidence', 'data', 'qwen4-fresh-hub'), {recursive:true});
    assert.deepEqual(await removeQwen4Hubs(output), [path.join(app, 'qwen4-fresh-hub')]);
    await assert.rejects(stat(path.join(app, 'qwen4-fresh-hub')));
    assert((await stat(path.join(app, 'keep.json'))).isFile());
    assert((await stat(path.join(output, 'state', '.tmpB', 'qwen4-fresh-hub'))).isDirectory());
    assert((await stat(path.join(output, 'evidence', 'data', 'qwen4-fresh-hub'))).isDirectory());
    assert.deepEqual(await removeQwen4Hubs(path.join(output, 'missing')), []);
  } finally { await rm(output, {recursive:true, force:true}); }
  const workflow = await readFile(new URL('../.github/workflows/load-progress-acceptance.yml', import.meta.url), 'utf8');
  assert.match(workflow, /if: \$\{\{ always\(\) && \(startsWith\(inputs\.case, 'qwen4_'\) \|\| startsWith\(inputs\.case, 'gemma4_'\)\) && inputs\.backend == 'mlx' \}\}\n\s+shell: bash\n\s+run: \|\n(?:\s+#.*\n)?\s+shopt -s dotglob nullglob\n\s+for hub in "\$LOAD_PROGRESS_OUTPUT"\/state\/\*\/data\/qwen4-fresh-hub; do/);
  assert.match(workflow, /if: \$\{\{ always\(\) && \(startsWith\(inputs\.case, 'qwen4_'\) \|\| startsWith\(inputs\.case, 'gemma4_'\)\) && inputs\.backend == 'cuda' \}\}\n\s+shell: powershell/);
  assert.match(workflow, /Join-Path \(Join-Path \$_\.FullName 'data'\) 'qwen4-fresh-hub'/);
  // The free-disk check runs after the build, right before the native test.
  const controller = await readFile(new URL('./load-progress-acceptance.mjs', import.meta.url), 'utf8');
  const build = controller.indexOf('const executable=receipt.binary.path;');
  const disk = controller.indexOf('const disk = await statfs(output);');
  const native = controller.indexOf("receipt.status='running'; await persist();");
  assert(build > 0 && build < disk && disk < native, 'the tier disk check must sit between the build and the native test');
});
