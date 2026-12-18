const $=q=>document.querySelector(q),view=$('#view'),esc=s=>String(s??'').replace(/[&<>"']/g,x=>'&#'+x.charCodeAt(0)+';'),url=encodeURIComponent,icon=n=>`<i data-lucide="${n}"></i>`
const nav={Monitor:'activity',Datasets:'library',Stems:'split',Analyzer:'scan-line',Training:'sliders-horizontal',Generate:'audio-lines',Library:'folder-open',Settings:'settings-2'}
let ditFiles=[],selectedDit=''
let page='Monitor',state,run='',dataset='',rows=[],idx=0,files=[],toastId,dirty=false,chosen='',draft=null
function toast(s,bad=false){let t=$('#toast');t.hidden=false;t.className=bad?'bad':'';t.textContent=s;clearTimeout(toastId);toastId=setTimeout(()=>t.hidden=true,7000)}
async function api(path,body){
 const res=await fetch('/'+path,body===undefined?{}:{method:'POST',headers:{'X-Studio':'local',...(body instanceof FormData?{}:{'Content-Type':'application/json'})},body:body instanceof FormData?body:JSON.stringify(body)})
 const data=await res.json();if(!res.ok)throw Error(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail));return data
}
window.onunhandledrejection=e=>toast(e.reason.message,true)
function icons(){lucide.createIcons()}
const opt=(a,k)=>a.map(x=>`<option ${x===k?'selected':''}>${esc(x)}</option>`).join('')
const btn=(a,t,i='',cl='')=>`<button type="button" class="${cl}" data-action="${a}">${i?icon(i):''}${t}</button>`
const title=(t,p='',a='')=>`<div class="title"><div><h1>${esc(t)}</h1><p>${esc(p)}</p></div><div class="row">${a}</div></div>`
const line=(a,b)=>`<div class="line between"><span class="muted">${a}</span><span>${esc(b)}</span></div>`
const fieldHelp={
 omit_oversize:'If a lyric sheet exceeds the selected model’s text limit and has no usable timing, train that recording with a vocal placeholder. Other songs keep their lyrics. This never edits your dataset.',
 textFit:'Counts include Flash headings and metadata. LM totals here exclude the run trigger. The training preview checks the exact target and trigger.',
 interval:'How often Studio checks local job status. During generation, progress refreshes every three seconds.',
 vocal_description:'Describe the vocal tone and who sings each part. Leave this empty for an instrumental.',
 dataset:'Pick a local collection of tracks. The training preview shows the selected split.',
 name:'The run name identifies its checkpoints and output files. Use a new name for each run.',
 n:'Give your new dataset a unique local name.',
 copy:'Create a separate editable dataset from the currently selected tracks.',
 start:'Start time in seconds for the selected lyric line.',
 end:'End time in seconds for the selected lyric line.',
 voice:'Assign the voice you hear on this line. The A and B labels have no fixed gender.',
 text:'Correct the sung words for the selected time range.',
 autoFit:'Estimate song length from lyric word count, vocal pace and section breaks. This changes duration as you type. The model may still skip or repeat lines.',
 dit:'The DiT turns music tokens into audio. Original Flash uses the stock renderer. A merged DiT applies your trained sound. LvW Music f4 replaces that renderer with a four-step Euler preview. You can keep your LM LoRA.',
 lm_base:'The language model creates the music tokens for the song. Flash supports an optional ABC score. King Balance and King Diverse are alternate interpretations of the same prompt and require ABC off.',
 adapter:'An LM LoRA changes how the language model interprets your lyrics and style. Select No LM LoRA to hear the chosen base LM. The audio renderer stays selected independently.',
 scale:'How strongly to apply the LM LoRA. Start at 1. Set 0 to bypass it. Higher values can exaggerate the learned style or introduce artifacts.',
 sampler:'The solver used by the DiT. Euler uses one evaluation per step. Midpoint uses more computation. AB3 uses previous steps. LvW requires Euler.',
 steps:'Number of steps used to render audio. More steps take longer and may change the sound. LvW is trained for exactly four.',
 cfg_scale:'Guidance strength for audio rendering. Higher values can emphasize conditioning but may introduce distortion.',
 temperature:'Higher values make token choices more varied. Lower values make the model favor likely choices.',
 top_k:'Limits each draw to the K most likely tokens. Smaller values narrow the choices.',
 top_p:'Keeps likely tokens until their combined probability reaches this fraction. Set 1 to remove this cutoff.',
 penalty:'Reduces the chance of repeating recent tokens. A value of 1 leaves their scores unchanged.',
 window:'Number of recent tokens considered by the repetition penalty.',
 abc:'Generate a written music score before generating the audio tokens. This adds time and is available with the Flash LM only.',
 hissyfilter:'Keep the original WAV and make a filtered copy. Hissyfilter reduces hiss at the chosen strength. Luni SpecRefiner processes high frequencies. Compare them in Library.',
 save_mp3:'Keep the WAV and also encode a 320 kbps MP3 for each version, including a filtered copy if selected.',
 song_title:'Used in the queue, Library and download filenames. You can rename the song later. The title is separate from the prompt.',
 seed:'A starting number for randomness. Keep it fixed to compare settings. Different models may still produce different results.',
 duration:'Target length in seconds. Longer songs take more time to generate.',
 caption:'Describe the genre, instruments, mood and voice. Include the trigger phrase if your LoRA was trained with one.',
 lyrics:'Enter the words to sing. Section names such as [Verse] and [Chorus] help organize the song.',
 instrumental:'Generate without sung lyrics. This does not separate stems from an existing recording.',
 bpm:'Tempo in beats per minute. For example, 120 means two beats per second.',
 timesignature:'The beat grouping in each bar, such as 4/4 for four quarter-note beats.',
 keyscale:'The musical key and scale, such as B minor or C major.',
 language:'Choose the language of the lyrics to guide pronunciation.',
 tokenizer:'Converts training recordings into music tokens. Compare multiple tokenizers to train separate adapters from the same dataset.',
 trigger:'A phrase associated with the learned sound. Use the same phrase in your generation description.',
 profile:'Applies a starting set of LM training values. Higher ranks use more memory and can learn more detail, including unwanted details.',
 rank:'The number of low-rank dimensions in each adapted layer. Higher rank increases capacity, memory use and file size.',
 alpha:'Scales the LoRA update relative to its rank. Matching alpha to rank gives a scaling factor of 1 for standard LoRA.',
 epochs:'Maximum passes through the training dataset. Validation can stop training earlier.',
 lr:'Controls the size of weight updates. Too high can destabilize training, while too low may learn slowly.',
 checkpointing:'Full recomputes more activations to save GPU memory. Adaptive adjusts recomputation to fit available memory and may run faster.',
 margin:'GPU memory reserved as headroom in adaptive mode. Increase it if you run out of memory.',
 dit_encoder:'Turns recordings into latent targets for DiT training. AceSpec is the default, MS2 targets bass correction and Luni uses SpecEncoder 4096. Each uses a separate cache.',
 dit_window:'Seconds of audio per DiT training excerpt. Longer excerpts use more memory.',
 dit_scale:'Strength used when combining the trained DiT LoRA with the base renderer. A value of 1 applies the full update.',
 dit_merge:'Build a renderer you can select in Generate. The original Flash DiT stays available.',
 dit_language:'Language code to use when a recording has no vocal language set.',
 dropout:'Randomly skips a fraction of LoRA inputs during training to reduce overfitting.',
 accum:'Number of microbatches combined before each optimizer update. Higher values increase the effective batch size.',
 limit:'Maximum token length per training example. A smaller limit reduces memory use and can shorten excerpts.',
 patience:'How long to wait for validation to improve before stopping training.',
 schedule:'How the learning rate changes during training after warmup.',
 warmup:'Fraction of training used to raise the learning rate gradually. For example, 0.05 means 5%.',
 decay:'Regularization that discourages large weights during training.',
 clip:'Limits the gradient norm to reduce unusually large updates.',
 save_every:'How often to save training checkpoints, measured in epochs. More frequent saves use more disk space.',
 refit:'After validation picks an epoch count, train again using all songs, including the validation set.',
 lyrics_mode:'Select how often lyrics are included in training examples.',
 shorten:'Chance of using a shortened caption. A value of 0.25 means one in four examples on average.',
 score_share:'Percentage of examples to condition on extracted scores. Zero skips score extraction.',
 samples:'Pause training at selected milestones to generate previews. Each preview takes extra time.',
 sample_base:'Create a reference before training starts using the original DiT and no trained adapter.',
 sample_every:'Generate a preview every N epochs. Zero disables periodic previews but leaves the base and final options independent.',
 sample_end:'Generate a preview with the completed LM adapter.',
 sample_use_dit:'Render previews with the paired trained DiT when available. The base preview always uses the original DiT.',
 role:'Training songs update the adapter. Held-out songs measure validation performance. Excluded songs are skipped.',
 method:'Choose how to separate vocals and backing instruments. Results vary with the recording.',
 overlap:'Process overlapping audio windows to reduce seams. More overlap takes longer.',
 device:'Choose where to run separation. GPU is usually faster but needs available video memory.'
}
function helpLabel(label,key){
 const text=fieldHelp[key]||fieldHelp[key.replace(/^(sample|dit)_/,'')]
 if(!text)return label
 return `<span class="helpLabel" data-help="${esc(text)}"><span>${label}</span><span class="helpDot" role="button" tabindex="0" aria-label="About ${esc(label)}" aria-expanded="false">?</span></span>`
}
const helpBubble=document.createElement('div')
helpBubble.id='fieldTip'
helpBubble.hidden=true
helpBubble.setAttribute('role','tooltip')
document.body.append(helpBubble)
let helpOwner,helpTop,helpPinned=false
function closeHelp(){
 if(!helpOwner)return
 if(helpOwner){
  const button=helpOwner.querySelector('.helpDot')
  button.setAttribute('aria-expanded','false')
  button.removeAttribute('aria-describedby')
 }
 helpOwner=null;helpPinned=false;helpBubble.hidden=true
}
function showHelp(owner,pin=false){
 hideDashboardTip()
 if(!owner||helpPinned&&!pin)return
 closeHelp()
 helpOwner=owner;helpPinned=pin
 const button=owner.querySelector('.helpDot')
 button.setAttribute('aria-expanded','true')
 button.setAttribute('aria-describedby','fieldTip')
 if(helpBubble.parentNode!==document.body)document.body.append(helpBubble)
 helpBubble.textContent=owner.dataset.help
 helpBubble.hidden=false
 const r=owner.getBoundingClientRect(),w=helpBubble.offsetWidth,h=helpBubble.offsetHeight
 helpTop=r.top
 helpBubble.style.left=Math.max(10,Math.min(innerWidth-w-12,r.left))+'px'
 helpBubble.style.top=Math.max(8,r.bottom+h+14>innerHeight?r.top-h-7:r.bottom+7)+'px'
}
document.addEventListener('pointerover',e=>{
 const owner=e.target.closest('.helpLabel')
 if(e.pointerType==='mouse'&&owner&&owner!==helpOwner)showHelp(owner)
})
document.addEventListener('pointerout',e=>{
 if(!helpPinned&&helpOwner?.contains(e.target)&&!helpOwner.contains(e.relatedTarget))closeHelp()
})
document.addEventListener('focusin',e=>{
 if(e.target.matches('.helpDot'))showHelp(e.target.closest('.helpLabel'))
})
document.addEventListener('focusout',e=>{if(helpOwner?.contains(e.target))closeHelp()})
document.addEventListener('click',e=>{
 const dot=e.target.closest('.helpDot')
 if(!dot){if(!helpBubble.contains(e.target))closeHelp();return}
 e.preventDefault();e.stopPropagation()
 const owner=dot.closest('.helpLabel')
 if(helpPinned&&owner===helpOwner)closeHelp()
 else showHelp(owner,true)
},true)
document.addEventListener('keydown',e=>{
 if(e.key==='Escape')closeHelp()
 if(e.target.matches('.helpDot')&&['Enter',' '].includes(e.key)){e.preventDefault();e.target.click()}
})
window.addEventListener('resize',closeHelp)
window.addEventListener('scroll',()=>{
 if(helpOwner&&Math.abs(helpOwner.getBoundingClientRect().top-helpTop)>1)closeHelp()
},true)


const pageTips={
 Monitor:'Track GPU work, watch generation or training progress, and manage waiting songs.',
 Datasets:'Import audio, edit captions and lyrics, and choose training and validation tracks.',
 Stems:'Separate vocals from backing music and save copies for a dataset.',
 Analyzer:'Check vocal segments, language and lyric timing before exporting reviewed tracks.',
 Training:'Choose what to train, benchmark memory, and queue LoRA runs.',
 Generate:'Compose songs with a language model, optional LM LoRA and a DiT renderer.',
 Library:'Play songs, switch filtered versions, reuse settings and download files.',
 Settings:'Install optional models and check which tools are ready locally.'
}
const actionTips={
 queueUp:'Move this waiting song ahead by one position. The active job continues.',
 queueRemove:'Remove this waiting song from the queue. Finished audio stays on disk.',
 hold:'Pause or resume the start of waiting jobs. The current job can finish.',
 pause:'Ask the trainer to pause at a safe checkpoint.',resume:'Continue from the saved training checkpoint.',
 refresh:'Read the latest local files and job state.',reuse:'Copy this song’s prompt, seed and available models into Generate.',
 renameSong:'Change the Library title and future download filenames.',
 filterWav:'Process the original WAV with the selected filter and keep both versions.',
 listenVersion:'Switch recordings at the current playback position.',
 ditUse:'Open Generate with this merged DiT renderer selected.',
 use:'Open Generate with this LM adapter selected.',
 install:'Download the local captioning model.',caption:'Fill blank captions with local audio descriptions.',
 component:'Download and verify this optional component locally. Check available disk space first.',
 settings:pageTips.Settings,saveplan:'Download a JSON training recipe. The dataset and run name stay local.',
 loadplan:'Read a training recipe from JSON. Review the settings before queuing.',
 new:'Create a dataset. You can also copy the selected dataset.',
 addstem:'Add this isolated audio version to the selected dataset for review.',
 song:'Select this track to review its lyrics and voice labels.'
}
const controlTips={
 vocals:'Switch between isolated vocals and the full recording during review.',
 autoFit:fieldHelp.autoFit,
 run:'Choose a training run to inspect its metrics and history.',dataset:'Select the dataset to view or edit.',
 upload:'Import audio files and any matching text files into this dataset.',
 stemsource:'Choose the dataset containing the original mix.',stemtrack:'Choose a recording to split into vocals and backing music.',
 reviewSet:'Choose a dataset for vocal and lyric analysis.',reviewTrack:'Choose a song to review its detected vocal lines.',
 measure:'Run short tests on your GPU to compare memory and speed. No training checkpoints are saved.',
 applyRec:'Copy the measured checkpointing settings into this training plan.',
 backPlan:'Return to editing without starting any jobs.',sendPlan:'Create snapshots of the dataset and queue these runs.',
 analyzeNow:'Analyze local vocal segments and align the supplied lyrics for review.',
 exportLines:'Create a dataset with approved lyric and voice corrections.',saveLines:'Save timing and label edits for this track.',
 shareText:'Include the title, description and lyrics in the JSON file. Leave off to share only settings.',
 trainText:'Include sample lyrics, sample description and the trigger phrase. Your dataset is never included.',
 exportSong:'Download settings as JSON. Model names are included, but audio and model weights stay local.',
 importSong:'Restore a generation JSON file. Missing models are flagged before you apply the preset.',
 randomSeed:'Draw a new seed while keeping your prompt and models unchanged.',
 pace:'Choose the approximate number of words sung per minute. A slower pace gives the lyrics more time.',
 splitSong:'Queue independent performances for long lyrics. Parts can have different melodies and voices.',
 insertTrigger:'Add this adapter’s trigger phrase at the start of the description.',
 stepLoss:'Training error per update. Use the arrow keys to inspect individual steps.',
 epochLoss:'Compare average loss across training epochs and validation tracks.',
 filter:'Filter the track list without changing the dataset.',
 device:'Local GPU memory in use. Leave some room for other applications.',
 connection:'Current Studio connection and active GPU job.',
 promptCount:'Combined length of your description and lyrics. Studio reserves space for Flash’s prompt headings.',
 fitStatus:'Estimated singing time based on the lyric length, pace and section count. Delivery varies by model.'
}
const metricTips={
 'Music loss':'Error when predicting the next music tokens. Compare trends within the same training setup.',
 'DiT flow loss':'Error in the DiT training objective. Compare within the same run and listen to saved samples.',
 Epoch:'One pass through the current training split. Refit has its own epoch count.',
 'Optimizer step':'A weight update after accumulating gradients. This can cover several examples.',
 'Time left in phase':'Estimate from recent step times. Later phases and previews may add time.',
 'Validation loss':'Error on held-out tracks. Use this with listening tests to judge generalization.',
 'Training loss':'Error on training examples. Lower values alone do not guarantee better sound.',
 'Learning rate':'Current update rate, including the schedule and warmup.',
 'GPU memory':'Video memory used on the selected graphics card.'
}
function dashboardTip(el){
 if(!el)return ''
 const [action,value]=(el.dataset.action||'').split(':')
 if(action==='page')return pageTips[value]
 if(actionTips[action])return actionTips[action]
 if(controlTips[el.id])return controlTips[el.id]
 if(el.dataset.section)return 'Insert ['+el.dataset.section+'] at the cursor in your lyrics.'
 if(el.matches('[data-seek]'))return 'Play from the start of this detected vocal line.'
 if(el.matches('.stats>div'))return metricTips[el.firstElementChild?.textContent]||'Current value for the selected run. A dash means no measurement is available yet.'
 if(el.matches('.renderStages span'))return ['Load models and plan the song.','Generate music tokens with the LM.','Render audio latents with the selected DiT.','Turn the rendered latents into a stereo waveform.','Write audio files and finish any selected filtering.'][[...el.parentElement.children].indexOf(el)]
 if(el.matches('progress,.renderPct'))return 'Progress for this task. Time estimates update as measurements arrive.'
 if(el.matches('.queueItem'))return el.classList.contains('waiting')?'Waiting for the GPU. Jobs run in this order.':'Job details and elapsed time. The queue runs one job at a time.'
 if(el.matches('summary'))return 'Expand or collapse '+el.textContent.trim().split(' · ')[0]+'.'
 if(el.matches('a[download],a[href^="/"]'))return 'Download this local file. The original remains in Studio.'
 if(el.matches('a[href^="http"]'))return 'Open the linked documentation in your browser.'
 if(el.matches('button[type=submit]'))return ({render:'Add the current song to the shared GPU queue.',train:'Review the settings and disk estimate before queuing training.',edit:'Save caption, lyric and split edits for this recording.',create:'Create the new dataset locally.',separate:'Generate separate vocal and backing tracks without changing the source.'})[el.form?.id]
 if(el.matches('.pickTok')||el.querySelector('.pickTok'))return 'Include this tokenizer in the comparison. Each selected tokenizer gets a separate run.'
 if(el.closest('.choices'))return 'Choose LM for musical patterns and style, DiT for audio texture, or both for separate adapters.'
 if(el.closest('.versions'))return actionTips.listenVersion
 if(el.matches('select[aria-label="Filter strength"]'))return fieldHelp.hissyfilter
 if(el.matches('label'))el=el.querySelector('input,select,textarea')
 if(!el)return ''
 if(el.id==='genre')return fieldHelp.genre
 if(el.id==='keyText')return fieldHelp.keyscale
 const id=el.name||''
 return controlTips[el.id]||fieldHelp[id]||fieldHelp[id.replace(/^(sample|dit)_/,'')]||({
 dataset:controlTips.dataset,name:'Name the new training run and its output directory.',n:'Give this dataset a unique local name.',
 copy:'Start from a copy of the selected dataset.',target:'Choose which dataset receives the exported audio.',
 voice:'Assign the singer for this line after listening.',start:'Start time of this line in seconds.',end:'End time of this line in seconds.',
 text:'Correct the words sung in this segment.',approved:'Mark this lyric line as reviewed.',i:controlTips.stemtrack
 })[id]||''
}
let dashboardOwner,tipDelay
function hideDashboardTip(){
 clearTimeout(tipDelay)
 if(dashboardOwner&&!helpOwner){
  if(dashboardOwner.getAttribute('aria-describedby')==='fieldTip')dashboardOwner.removeAttribute('aria-describedby')
  helpBubble.hidden=true
 }
 dashboardOwner=null
}
function scheduleTip(e){
 const el=e.target.closest('button,a,summary,label,input,textarea,select,[data-seek],canvas,progress,.stats>div,.renderStages span,.renderPct,.queueItem,#device,#connection,#promptCount,#fitStatus')
 if(el===dashboardOwner)return
 hideDashboardTip()
 if(!el||helpOwner||e.target.closest('.helpLabel'))return
 const text=dashboardTip(el)
 if(!text)return
 dashboardOwner=el
 tipDelay=setTimeout(()=>{
  if(!el.isConnected||helpOwner||dashboardOwner!==el)return
  const r=el.getBoundingClientRect()
  const parent=el.closest('dialog')||document.body
  if(helpBubble.parentNode!==parent)parent.append(helpBubble)
  helpBubble.textContent=text
  helpBubble.hidden=false
  if(!el.hasAttribute('aria-describedby'))el.setAttribute('aria-describedby','fieldTip')
  const w=helpBubble.offsetWidth,h=helpBubble.offsetHeight
  helpBubble.style.left=Math.max(10,Math.min(innerWidth-w-12,r.left))+'px'
  helpBubble.style.top=Math.max(8,r.bottom+h+14>innerHeight?r.top-h-7:r.bottom+7)+'px'
 },450)
}
document.addEventListener('pointerover',e=>{if(e.pointerType==='mouse')scheduleTip(e)})
document.addEventListener('pointerout',e=>{if(dashboardOwner&&!dashboardOwner.contains(e.relatedTarget))hideDashboardTip()})
document.addEventListener('focusin',e=>{if(e.target.matches(':focus-visible'))scheduleTip(e)})
document.addEventListener('focusout',hideDashboardTip)
document.addEventListener('pointerdown',hideDashboardTip,true)
document.addEventListener('keydown',hideDashboardTip,true)
window.addEventListener('scroll',hideDashboardTip,true)
window.addEventListener('resize',hideDashboardTip)


const input=(label,k,v='',attrs='',type='text')=>`<label>${helpLabel(label,k)}<input type="${type}" name="${k}" value="${esc(v)}" ${attrs}></label>`
const num=(l,k,v,min,max,step='1')=>input(l,k,v,`required min="${min}" max="${max}" step="${step}"`,'number')
const area=(l,k,v,n)=>`<label class="wide">${helpLabel(l,k)}<textarea name="${k}" rows="${n}">${esc(v)}</textarea></label>`
const select=(l,k,a,v)=>`<label>${helpLabel(l,k)}<select name="${k}">${opt(a,v)}</select></label>`
const check=(l,k,v)=>`<label class="row"><input type="checkbox" name="${k}" ${v?'checked':''}>${helpLabel(l,k)}</label>`
const submit=(t,i)=>`<button class="primary" type="submit">${icon(i)}${t}</button>`
const time=s=>s>=3600?Math.floor(s/3600)+'h '+Math.floor(s%3600/60)+'m':Math.floor(s/60)+'m '+Math.round(s%60)+'s'
const meter=(t,a,v)=>`<div class="resource"><div class="between"><span class="muted">${t}</span><span>${esc(a)}</span></div><progress value="${v}" max="100"></progress></div>`
const stat=(l,v)=>`<div><span class="muted">${l}</span><div class="stat">${v}</div></div>`
function chart(id,series,unit,empty){
 const c=$(id)
 if(!c||!c.clientWidth)return
 const w=c.clientWidth,h=c.clientHeight,d=devicePixelRatio,ctx=c.getContext('2d')
 c.width=w*d;c.height=h*d;ctx.scale(d,d)
 const all=series.flatMap(x=>x.points),out=c.nextElementSibling
 ctx.font='12px Inter, sans-serif';ctx.fillStyle='#b8bbc2'
 if(!all.length){out.textContent=empty;return}
 const xs=[...new Set(all.map(p=>p[0]))].sort((a,b)=>a-b),ys=all.map(p=>p[1])
 const start=xs[0],end=Math.max(start+1,xs.at(-1)),pad=Math.max(.015,(Math.max(...ys)-Math.min(...ys))*.1)
 const min=Math.min(...ys)-pad,max=Math.max(...ys)+pad
 const X=x=>44+(x-start)*(w-65)/(end-start),Y=y=>11+(max-y)*(h-41)/(max-min)
 function draw(key){
  ctx.clearRect(0,0,w,h);ctx.fillStyle='#acaeb6';ctx.textAlign='left';ctx.lineWidth=1
  for(let i=0;i<5;i++){
   const y=min+(max-min)*i/4
   ctx.fillText(y.toFixed(2),0,Y(y)+4);ctx.strokeStyle='#34363c'
   ctx.beginPath();ctx.moveTo(44,Y(y));ctx.lineTo(w-15,Y(y));ctx.stroke()
  }
  ctx.textAlign='center'
  const gap=Math.ceil(xs.length/Math.max(2,Math.floor(w/55)))
  xs.forEach((x,i)=>{if(i%gap===0)ctx.fillText(x,X(x),h-6)})
  ctx.strokeStyle='#777b84';ctx.setLineDash([3,5]);ctx.beginPath();ctx.moveTo(X(key),8);ctx.lineTo(X(key),h-29);ctx.stroke();ctx.setLineDash([])
  let values=[unit+' '+key]
  for(const {points,color,label} of series){
   ctx.strokeStyle=ctx.fillStyle=color;ctx.lineWidth=2;ctx.lineJoin='round';ctx.beginPath()
   for(const [x,y] of points)ctx.lineTo(X(x),Y(y))
   ctx.stroke()
   for(const [x,y] of points){
    if(x===key)values.push(label+' '+y.toFixed(4))
    if(x!==key&&points.length>25)continue
    ctx.beginPath();ctx.arc(X(x),Y(y),x===key?4:2.6,0,Math.PI*2);ctx.fill()
   }
  }
  out.textContent=values.join('  ·  ')
 }
 const latest=id==='#epochLoss'&&series[2]?.points.length?xs.indexOf(series[2].points.at(-1)[0]):xs.length-1
 let index=latest
 draw(xs[index])
 c.onpointermove=e=>{index=xs.reduce((a,x,i)=>Math.abs(X(x)-e.offsetX)<Math.abs(X(xs[a])-e.offsetX)?i:a,0);draw(xs[index])}
 c.onpointerleave=()=>draw(xs[index=latest])
 c.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();index=Math.max(0,Math.min(xs.length-1,index+(e.key==='ArrowLeft'?-1:1)));draw(xs[index])}}
}
function monitor(){
 const queue=$('#queueDisplay')
 if(queue){
  const html=queueCard(state)
  if(html!==queue._lastHtml){
   const scroll=$('#queueHistory')?.scrollTop||0
   queue.innerHTML=html
   if(scroll&&$('#queueHistory'))$('#queueHistory').scrollTop=scroll
   queue._lastHtml=html
  }
 }
 if(state.render_progress&&(!state.jobs.length||state.job.action==='Generating'||state.job.action==='Filtering')){
  $('#overview').innerHTML=''
  return
 }
 if(!state.jobs.length){
  if($('#log'))$('#log').textContent=state.log
  const activity=state.job.action||state.last?.action
  $('#overview').innerHTML=(activity?title(activity+(state.job.action?' in progress':state.exit?' failed':' finished'),state.log.trim().split('\n').at(-1)?.slice(-160)||'Waiting for progress',btn('page:Training','Training','sliders-horizontal')):title('Start with your music','Create a dataset, add tracks and choose a training target.',btn('page:Datasets','Open datasets','library','primary')))
  return
 }
 const s=state,g=s.gpu,ev=s.events,val=ev.filter(e=>e.held?.length),best=val.at(-1)?.best_epoch
 const refit=!!(s.config.refit&&val.length&&!s.config.dit_only)
 const fin=ev.some(e=>e.phase==='final'||e.completed==='final')||(refit&&ev.some(e=>e.completed==='train'))
 const steps=ev.filter(e=>e.step&&((e.phase==='final')===fin)),last=steps.at(-1)
 const first=ev.filter(e=>Array.isArray(e.held)&&Number.isFinite(e.train)&&e.epoch>0&&(!fin||e.held.length))
 const finalEpochs=fin?ev.filter(e=>e.held?.length===0&&Number.isFinite(e.train)&&e.epoch>0):[]
 let total=last?.total||0,k=last?.step||0,p=total?100*k/total:0,active=['External run','Training'].includes(s.job.action)&&s.job.name===run,done=ev.some(e=>e.completed===(fin?'final':'train')),eta=(total-k)*steps.slice(-8).reduce((a,e)=>a+e.seconds,0)/Math.min(steps.length,8)
 const current=fin?finalEpochs:first
 const partial=!s.config.dit_only&&last&&last.epoch>(current.at(-1)?.epoch||0)?steps.filter(e=>e.epoch===last.epoch&&Number.isFinite(e.loss)):[]
 const mean=a=>a.reduce((x,y)=>x+y,0)/a.length
 const series=[
  {label:'Training',color:'#00e5ff',points:first.map(e=>[e.epoch,e.train])},
  {label:'Held out',color:'#83c0ff',points:val.map(e=>[e.epoch,mean(e.held)])},
  {label:'All songs',color:'#70dfbc',points:finalEpochs.map(e=>[e.epoch,e.train])}
 ]
 if(partial.length)series[fin?2:0].points.push([last.epoch,mean(partial.map(e=>e.loss))])
 const recent=steps.filter(e=>Number.isFinite(e.loss)).slice(-100)
 const pace=recent.slice(-8).map(e=>e.seconds).filter(x=>x>0)
 const target=fin?best||s.config.epochs:s.config.epochs
 const perEpoch=total&&target?Math.ceil(total/target):0
 const within=perEpoch&&k?(k-1)%perEpoch+1:0
 const refitLabel=fin?(done?'Complete':last?'Epoch '+last.epoch+' of '+target:'Preparing'):'Pending'
 const phases=refit||fin?`<div class="stages"><div><strong>1 · Validation</strong><span>${fin||done?first.length+' epochs complete':'Epoch '+(last?.epoch||1)}${best?' · Best epoch '+best:''}</span></div><div class="${fin?'current':''}"><strong>2 · All songs</strong><span>${refitLabel}</span></div></div>`:''

 let rate=last?.lr
 const rendering=active&&s.log.trim().split('\n').at(-1)?.includes(' | ')&&s.log.includes('pipeline |')
 let status=rendering?(k?'Rendering sample':'Rendering baseline'):done?'Completed':s.paused?(active?'Pause requested':'Paused'):active?(k?'Training':'Preparing'):'Idle'
 let controls=s.job.action==='Training'&&active?(s.config.dit_only?(s.paused?btn('resume','Continue DiT','play'):btn('pause','Pause DiT','pause')):btn('pause','Pause after epoch','pause')):!s.job.action&&(!done||s.paused)?btn('resume','Resume','play'):''
 const showJob=!s.render_progress&&(s.job.action&&!['Training','External run'].includes(s.job.action)||s.exit||s.log.includes('pipeline |'))
 const logMessage=s.log.trim().split('\n').at(-1)?.slice(-200)
 $('#overview').innerHTML=`${showJob?`<section class="panel"><div class="between"><h2>${esc(s.exit?'Job failed':s.job.action==='External run'?'Rendering samples':s.job.action||'Last job')}</h2>${btn('page:Library','Open library','folder-open','compact')}</div><p class="file">${esc(logMessage)}</p></section>`:''}<section class="panel"><div class="between"><h2>${esc(run)} · ${esc(state.presets[state.config?.tokenizer||'flash-audiotok-lm'])} <span class="muted">/ ${fin?'All songs':refit||val.length?'Validation run':'Training'}</span></h2><div class="row"><span class="${active||done?'good':'muted'} dot">${status}</span>${controls}</div></div>
 ${phases}<div class="stats">${stat('Epoch',(last?.epoch??'—')+' <span class="muted">/ '+(fin?best||s.config.epochs:s.config.epochs)+'</span>') }${stat('Optimizer step',k+' <span class="muted">/ '+(total||'—')+'</span>')}${stat(s.config.dit_only?'DiT flow loss':'Music loss',last?.loss.toFixed(4)??'—')}${stat('Time left in phase',done?'Finished':active&&total&&k>=total?'Finishing':active&&eta?'~'+time(eta):active?'Estimating…':'—')}</div>
 <progress value="${done?100:p}" max="100"></progress><div class="between muted"><span>${s.tracks} tracks · Rank ${s.config.rank} · ${s.config.dit_only?'FP32':'FP16'}</span><span>${done&&p<100?'Early stop · ':''}${p.toFixed(1)}% of scheduled steps</span></div></section>
 <div class="charts">
 <section class="panel"><div class="between"><h2>Loss by step</h2><span class="muted">${pace.length?mean(pace).toFixed(1)+' s/step':'Waiting for timing'}</span></div>
 <div class="legend row">${fin?'All songs':val.length?'Validation run':'Training'} · ${!s.config.dit_only&&perEpoch?'Step '+within+' of '+perEpoch+' in this epoch':'Latest '+recent.length+' readings'}</div>
 <canvas id="stepLoss" tabindex="0" aria-label="Recent step loss. Use arrow keys to inspect."></canvas><div class="readout">Waiting for the first step</div></section>
 <section class="panel"><div class="between"><h2>Loss by epoch</h2><span class="muted">${partial.length?'Live mean · epoch '+last.epoch:'Completed epochs'}</span></div>
 <div class="legend row">${series.filter(x=>x.points.length).map(x=>`<span><i style="background:${x.color}"></i>${x.label}</span>`).join('')}</div>
 <canvas id="epochLoss" tabindex="0" aria-label="Epoch loss across phases. Use arrow keys to compare."></canvas><div class="readout">Waiting for the first epoch</div></section>
 </div>
 <div class="detailsGrid">
 <section class="panel"><h2>${icon('cpu')}Hardware</h2><p>${esc(g.name||'GPU unavailable')}</p>${g.total?meter('GPU usage',g.util+'%',g.util)+meter('Video memory',(g.used/1024).toFixed(1)+' / '+g.total/1024+' GiB',100*g.used/g.total)+meter('System RAM',s.ram+'%',s.ram)+line('Temperature',g.temp+' °C')+line('Power draw',Math.round(g.power)+' W'):''}${line('Free disk space',s.free+' GiB')}</section>
 <section class="panel"><div class="between"><h2>Recent updates</h2><span class="muted">Newest first</span></div>${steps.slice(-5).reverse().map(e=>line('Step '+e.step+' · '+(e.time?new Date(e.time*1000).toLocaleTimeString():'Epoch '+e.epoch),e.loss.toFixed(4)+' loss · '+(Number.isFinite(e.seconds)&&e.seconds>0?e.seconds.toFixed(1)+'s':'—'))).join('')}</section>
 <section class="panel"><h2>Run settings</h2>${(s.config.dit_only?line('Target','DiT')+line('Latent encoder',s.config.dit_encoder==='ms2'?'MS2':'AceSpec V2'):line('Trigger',s.config.trigger||'—'))+line('Learning rate',rate?.toExponential(3)||s.config.lr)+(s.config.dit_only?line('Excerpt',s.config.dit_window+' s')+line('Merge strength',s.config.dit_scale):line('Accumulation',s.config.accum||2)+line('Sequence limit',s.config.limit)+line('Gradient norm',last?.norm?.toFixed(4)||'—'))+line('Gradient checkpointing',s.config.checkpointing==='auto'?'Adaptive · '+s.config.margin+' GiB margin':'Full')+(last?.kept!=null?line('Layers kept',Array.isArray(last.kept)?last.kept.map(x=>x[1]).join(' / ')||'—':last.kept):'')+line('Peak allocated',last?.peak!=null?last.peak.toFixed(2)+' GiB':'—')}</section></div>`

 chart('#stepLoss',[{label:'Loss',color:fin?'#70dfbc':'#00e5ff',points:recent.map(e=>[e.step,e.loss])}],'Step','Preparing training data…')
 chart('#epochLoss',series,'Epoch','Waiting for loss data…')
 icons()
}


let trackSizes=[],sizeTimer,sizeSerial=0
function tooLong(m){return m&&(m.chars>4096||m.prompt>512||m.lyric>2048)}
function showSize(m){
 const box=$('#textFit')
 if(!box||!m)return
 box.innerHTML=`<div class="between"><strong>${helpLabel('Training text','textFit')}</strong><span class="${tooLong(m)?'key':'muted'}">${tooLong(m)?'Check limits':'Before trigger'}</span></div>
 <div class="sizeGrid">${[['LM characters',m.chars,4096],['DiT prompt tokens',m.prompt,512],['DiT lyric tokens',m.lyric,2048]].map(([label,v,max])=>`<div><span>${label}</span><strong class="${v>max?'key':''}">${v} / ${max}</strong></div>`).join('')}</div>
 ${tooLong(m)?'<p>Review line timings in Analyzer for automatic clips. Shorten descriptions above the DiT prompt limit.</p>':''}`
}
function measureEdit(){
 const form=$('#edit')
 if(!form)return
 const seq=++sizeSerial
 clearTimeout(sizeTimer)
 sizeTimer=setTimeout(async()=>{
  if(!form.isConnected)return
  const d=Object.fromEntries(new FormData(form))
  if(d.instrumental)d.lyrics='[Instrumental]'
  d.bpm=d.bpm?+d.bpm:null
  d.duration=rows[idx].duration
  try{
   const m=await api('text-size',d)
   if(seq===sizeSerial&&form.isConnected)showSize(m)
  }catch(e){if(form.isConnected)$('#textFit').textContent=e.message}
 },350)
}
document.addEventListener('input',e=>{if(e.target.closest('#edit'))measureEdit()})
function editor(){
 const s=rows[idx]
 $('#editor').innerHTML=s?`<form id="edit" class="panel stack"><div class="between"><h2>${esc(s.name)}</h2><span class="muted">${time(s.duration)}</span></div><audio preload="none" controls src="/audio?n=${url(dataset)}&i=${idx}"></audio><div class="fields">
 ${select('Split','role',['train','held','exclude'],s.role)}${input('BPM','bpm',s.bpm??'','min=1 max=500','number')}
 ${input('Key','keyscale',s.keyscale)}${input('Beats per bar','timesignature',s.timesignature)}
 ${input('Language code','language',s.language,'placeholder="e.g. no"') }${check('Instrumental','instrumental',s.lyrics==='[Instrumental]')}
 <div class="wide">${input('Vocal description · optional','vocal_description',s.vocal_description||'','maxlength="220" placeholder="e.g. low male verse, clear female chorus"')}<p>Prepended to the training caption for vocal tracks. Use the same words when generating.</p></div>${area('Description','caption',s.caption,5)}${area('Lyrics · keep section labels','lyrics',s.lyrics==='[Instrumental]'?'':s.lyrics,9)}</div><div id="textFit" aria-live="polite"></div><div class="between"><span class="muted">Original files are preserved</span>${submit('Save track','check')}</div></form>`:'<div class="panel">Import audio to begin editing.</div>'
 syncLyrics();syncKing();icons();showSize(trackSizes[idx])
}
function syncLyrics(){const c=$('[name=instrumental]');if(c){$('[name=lyrics]').disabled=c.checked;if($('[name=vocal_description]'))$('[name=vocal_description]').disabled=c.checked}}
function list(){
 let filter=$('#filter').value.toLowerCase()
 $('#songs').innerHTML=rows.map((s,i)=>s.name.toLowerCase().includes(filter)?btn('song:'+i,`<span>${esc(s.name)}<br><span class="muted">${time(s.duration)} · ${s.role}</span></span><span class="${s.caption&&s.lyrics&&!tooLong(trackSizes[i])?'good':'key'}">${tooLong(trackSizes[i])?'Check text':s.caption&&s.lyrics?'✓':'Edit'}</span>`,'','track '+(idx===i?'active':'')):'').join('')
}
async function datasets(){
 rows=await api('tracks?n='+url(dataset))
 idx=Math.min(idx,Math.max(0,rows.length-1))
 view.innerHTML=title('Datasets','Edit a studio copy. Training jobs retain their own snapshots.',`<select aria-label="Dataset" id="dataset">${opt(state.datasets,dataset)}</select>`+btn('new','New dataset','plus','primary'))+`<div class="library"><div class="stack"><form hidden id="create" class="panel">${input('New dataset name','n','','required maxlength=56') }<div class="pad">${check('Copy current track list','copy',false)}</div><div class="pad">${submit('Create','plus')}</div></form>
 <div class="panel stack"><div class="between"><h2>${rows.length} tracks</h2><span class="muted">${time(rows.reduce((a,s)=>a+s.duration,0))}</span></div><label class="btn">${icon('upload')}Import audio & text<input hidden type="file" id="upload" multiple accept=".mp3,.flac,.wav,.ogg,.txt"></label><p>Pair each audio file with matching .txt, .lyrics.txt or .caption.txt files. Import them together.</p>
 <input id="filter" type="search" aria-label="Search tracks" placeholder="Search tracks"><div id="songs" class="scroll"></div>
 ${state.captioner?btn('caption','Caption missing tracks','wand-sparkles'):btn('settings','Get auto-captioner','download')}<p>Captions describe sound. Enter lyrics separately. Mark validation tracks as held.</p></div></div><div id="editor"></div></div>`
 trackSizes=[]
 list();editor()
 const initial=rows
 const sizes=await api('dataset-size?n='+url(dataset))
 if(rows===initial&&$('#songs')){trackSizes=sizes;list();if(!dirty)showSize(trackSizes[idx])}
}
const kingNames={'king-balance':'King Balance Preview','king-diverse':'King Diverse Preview'}
function modelSummary(){
 const f=$('#render')
 if(!f)return
 const {adapter,dit,scale,lm_base}=f.elements
 const lm=adapter.value&&Number(scale.value)>0?adapter.value.split('/').pop().replace(/\.safetensors$/,'')+' × '+scale.value:'Off'
 const fast=dit.value==='@lvw'
 $('#ditNote').textContent=fast?'LvW uses 4 Euler steps. It replaces the merged DiT and keeps your LM LoRA available.':dit.value?'This renderer includes your trained DiT LoRA. You can also select an LM LoRA.':state.components?.lvw?'Choose LvW Music f4 here for a fast preview or a merged DiT for your trained sound.':'Select a trained DiT here or install LvW in Settings for fast previews.'
 $('#modelSummary').innerHTML=line('Base LM',kingNames[lm_base.value]||'Flash')+line('LM LoRA',lm)+line('DiT LoRA',fast?'Off · LvW renderer':dit.value||'Off · Original Flash')
}
document.addEventListener('input',e=>{if(e.target.closest('#render')&&['dit','adapter','scale','lm_base'].includes(e.target.name))modelSummary()})
function syncRenderer(){
 const f=$('#render')
 if(!f)return
 const {dit,sampler,steps}=f.elements,fast=dit.value==='@lvw'
 if(fast&&!steps.disabled){
  steps.dataset.previous=steps.value;sampler.dataset.previous=sampler.value
  steps.value=4;sampler.value='euler'
 }else if(!fast&&steps.disabled){
  steps.value=steps.dataset.previous;sampler.value=sampler.dataset.previous
 }
 steps.disabled=sampler.disabled=fast
 modelSummary();updateComposition()
}
function syncKing(){
 syncRenderer()
 const f=$('#render')
 if(!f)return
 const king=f.elements.lm_base.value!=='flash'
 if(king)f.elements.abc.checked=false
 f.elements.abc.disabled=king
 $('#lmNote').textContent=king?'King generates music directly. ABC is off.':state.components?.['king-balance']||state.components?.['king-diverse']?'Flash supports optional ABC score generation.':'Install optional King models in Settings.'
}
// Editable starting points, not constraints on the genre.
const exampleStyle='Acoustic folk, clear lead vocal, fingerpicked guitar and brushed drums'
const styles={
 'Rap':[92,'D minor'],'Reggae':[78,'G major'],'Hip-hop':[90,'A minor'],'Trap':[140,'F minor'],
 'Dancehall':[100,'B minor'],'Reggaeton':[96,'C minor'],'Afrobeats':[106,'G major'],
 'R&B':[82,'E♭ major'],'Soul':[88,'F major'],'Pop':[116,'C major'],'Synthpop':[112,'A minor'],
 'Rock':[124,'E minor'],'Metal':[150,'D minor'],'Indie rock':[118,'G major'],
 'Country':[102,'D major'],'Folk':[96,'G major'],'Nordic folk':[105,'B minor'],
 'Blues':[84,'A major'],'Jazz':[120,'B♭ major'],'Acoustic ballad':[72,'C major'],
 'House':[124,'A minor'],'Techno':[132,'F minor'],'Trance':[138,'G minor'],
 'Drum and bass':[174,'F# minor'],'Lo-fi':[76,'E minor'],'Ambient':[65,'D major']
}
Object.assign(fieldHelp,{
 genre:'Choose an editable starting point for the key and tempo. A style tag is added to the description. Custom removes the suggested tag and lets you choose any values.',
 keyscale:'Choose a major or minor key, type its first letters to jump through the menu, or choose Other for a custom scale. Auto leaves the key to Flash.'
})
const roots=['C','C#','D♭','D','D#','E♭','E','F','F#','G♭','G','G#','A♭','A','A#','B♭','B']
const scaleChoices=['major','minor'].map(mode=>roots.map(root=>root+' '+mode))
function keyField(value){
 return `<label>${helpLabel('Key','keyscale')}<select name="keyscale"><option value="">Auto</option>
 ${scaleChoices.map((keys,i)=>`<optgroup label="${i?'Minor':'Major'}">${opt(keys,value)}</optgroup>`).join('')}
 ${value&&!scaleChoices.flat().includes(value)?`<option selected value="${esc(value)}">${esc(value)}</option>`:''}
 <option value="@other">Other…</option></select></label>
 <label id="otherKey" hidden>Custom key<input id="keyText" maxlength="40" placeholder="D Dorian"></label>`
}
function importKey(value){
 const sel=$('#render').elements.keyscale
 if(value&&![...sel.options].some(o=>o.value===value))sel.add(new Option(value,value),sel.options.length-1)
 sel.value=value
 syncKey()
}
function syncKey(){
 const other=$('#render').elements.keyscale.value==='@other'
 $('#otherKey').hidden=!other
 $('#keyText').required=other
}
function chosenKey(){
 const k=$('#render').elements.keyscale.value
 return k==='@other'?$('#keyText').value.trim():k
}
function genreTag(genre){return genre?genre+', ':''}
function setGenre(sel){
 const f=$('#render').elements
 const last=sel.dataset.last||'',genre=sel.value
 if(!last&&genre){
  sel.dataset.example=String(f.caption.value===exampleStyle)
  if(sel.dataset.example==='true')f.caption.value=''
  sel.dataset.bpm=f.bpm.value
  sel.dataset.key=chosenKey()
 }
 const old=genreTag(last)
 if(old&&sel.dataset.tagged==='true'){
  if(f.caption.value.startsWith(old))f.caption.value=f.caption.value.slice(old.length)
  else if(f.caption.value===last)f.caption.value=''
 }
 if(!genre&&!f.caption.value&&sel.dataset.example==='true')f.caption.value=exampleStyle
 sel.dataset.tagged=String(!!genre&&!f.caption.value.toLowerCase().startsWith(genre.toLowerCase()+','))
 if(sel.dataset.tagged==='true')f.caption.value=f.caption.value?genreTag(genre)+f.caption.value:genre
 if(genre){
  f.bpm.value=styles[genre][0]
  importKey(styles[genre][1])
 }else if(last){
  f.bpm.value=sel.dataset.bpm||''
  importKey(sel.dataset.key||'')
 }
 sel.dataset.last=genre
 dirty=true
 updateComposition()
}
document.addEventListener('change',e=>{
 if(e.target.id==='genre')setGenre(e.target)
 if(e.target.name==='keyscale')syncKey()
})


function generate(){
 const v=draft?.options||{},m=v.sampling?.music||{},ad=files.filter(f=>f.id.endsWith('safetensors'))
 const selected=chosen||'',active=ad.find(x=>x.id===selected),instrumental=v.lyrics==='[Instrumental]'
 const renderer=draft?.dit??selectedDit
 const renderers=[['','Original Flash DiT']]
 if(state.components?.lvw||renderer==='@lvw')renderers.push(['@lvw','LvW Music f4 · 4 Euler steps'])
 for(const name of state.dit_models||[])renderers.push([name,name])
 const bases=[['flash','ACE Music V1 Flash'],...Object.entries(kingNames).filter(([id])=>state.components?.[id]||draft?.lm_base===id)]
 const adapterList=[['','No LM LoRA'],...ad.map(f=>[f.id,f.id.split('/').pop().replace(/\.safetensors$/,'')+' · '+(f.id.includes('/checkpoints/')?f.id.split('/').slice(1,-1).join(' / '):f.tokenizer)])]
 return title('Generate','',`<label class="row"><input type="checkbox" id="shareText">Include song text</label><button id="exportSong" class="compact">${icon('download')}Export settings</button><button id="importSong" class="compact">${icon('upload')}Import settings</button><input type="file" id="loadSong" accept=".json" hidden>`)+`
 <div id="renderProgress" hidden></div>
 <form id="render" class="composer">
 <div class="songSheet">
 <section class="composePart">
 <div class="between"><h2>${icon('music')}Song</h2>${check('Instrumental','instrumental',instrumental)}</div>
 ${input('Song title','song_title',draft?.song_title||draft?.label||'','maxlength="120" placeholder="Untitled song"')}
 ${area('Style and description','caption',v.caption??exampleStyle,3)}
 <div id="lyricEditor">
 <div class="between"><label for="songLyrics">${helpLabel('Lyrics','lyrics')}</label><div class="sectionKeys">${['Verse','Chorus','Bridge','Outro'].map(k=>`<button type="button" data-section="${k}">+ ${k}</button>`).join('')}</div></div>
 <textarea id="songLyrics" name="lyrics" rows="9" placeholder="Enter lyrics or insert a section above">${esc(instrumental?'':v.lyrics??'[Verse]\nUnderneath the station clock\nI can hear the last train home')}</textarea></div>
 <div class="between counter"><span id="lyricsState"></span><span id="promptCount"></span></div>
 </section>
 <section class="composePart"><h2>${icon('metronome')}Arrangement</h2>
 <div id="fitTools">
 <div class="between"><label class="row"><input type="checkbox" id="autoFit">${helpLabel('Auto duration','autoFit')}</label>
 <select aria-label="Vocal pace" id="pace"><option value="75">Slow · 75 words/min</option><option value="110" selected>Moderate · 110 words/min</option><option value="160">Fast · 160 words/min</option></select></div>
 <p id="fitStatus"></p><label class="row" id="splitRow" hidden><input type="checkbox" id="splitSong">Split into separate songs</label></div>
 <div class="arrange"><label>${helpLabel('Genre preset','genre')}<select id="genre"><option value="">Custom</option>${opt(Object.keys(styles),'')}</select></label>${num('Duration (s)','duration',v.duration??30,10,600)}${input('BPM','bpm',v.bpm??'','min=1 max=300 placeholder="Auto"','number')}${keyField(v.keyscale||'')}${input('Beats per bar','timesignature',v.timesignature??'','placeholder="4" maxlength="10"')}${input('Vocal language','language',v.language??'','placeholder="en, nl, el…" pattern="[a-z]{2,3}"')}</div></section>
 </div>
 <div class="modelSheet">
 <section class="composePart"><h2>${icon('layers')}Models and adapters</h2>
 ${drop('Base language model','lm_base',bases,draft?.lm_base||'flash')}
 <div class="lmPair">${drop('LM LoRA','adapter',adapterList,selected)}${num('LM strength','scale',draft?.adapter?.scale??1,0,2,.01)}</div>
 <div class="between triggerRow"><p id="triggerInfo">${active?.trigger?'Trigger · '+esc(active.trigger):''}</p><button class="compact" type="button" id="insertTrigger" ${active?.trigger?'':'hidden'}>Insert trigger</button></div>
 ${drop('DiT model / merged LoRA','dit',renderers,renderer)}
 <p id="ditNote"></p></section>
 <section class="composePart"><div class="between"><h2>${icon('sliders-horizontal')}Sampling</h2><button class="compact" type="button" id="randomSeed">${icon('shuffle')}New seed</button></div>
 <div class="sampleGrid">${num('Seed','seed',v.seed??42,0,2147483647)}${select('Sampler','sampler',['midpoint','euler','ab3'],v.sampler)}${num('Steps','steps',v.steps??16,1,100)}</div>
 <details class="advanced"><summary>Advanced sampling</summary><div class="fields">
 ${num('CFG','cfg_scale',v.cfg_scale??1,1,20,.1)}${num('Temperature','temperature',m.temperature??1,.05,2,.01)}${num('Top K','top_k',m.top_k??100,1,1000)}${num('Top P','top_p',m.top_p??.95,.01,1,.01)}${num('Repetition penalty','penalty',m.penalty??1.2,1,2,.01)}${num('Penalty window','window',m.window??50,0,100)}
 </div>${check('Generate ABC score first','abc',v.abc)}<p id="lmNote"></p></details></section>
 <section class="composePart"><h2>${icon('headphones')}Output</h2>
 ${filterOptions().length?drop('Additional filtered copy','hissyfilter',[['0','Off'],...filterOptions().map(x=>[String(x),filterName(x)])],String(draft?.hissyfilter||0)):btn('settings','Get audio filters','download','compact')}
 ${check('Save MP3 too · 320 kbps','save_mp3',draft?.save_mp3??false)}</section>
 </div>
 <div class="renderBar"><div id="modelSummary" aria-live="polite"></div><div class="renderAction"><div id="busy"></div>${submit('Generate audio','audio-lines')}</div></div>
 </form>`
}
function updateComposition(){
 const f=$('#render')
 if(!f)return
 const {lyrics,caption,instrumental,adapter,scale}=f.elements
 const silent=instrumental.checked
 $('#lyricEditor').hidden=silent
 const length=chars(caption.value)+(silent?14:chars(lyrics.value.trim()))
 $('#promptCount').textContent=length.toLocaleString()+' / 3,999 characters'
 const sections=(lyrics.value.match(/^\s*\[[^\]\n]+\]/gm)||[]).length
 $('#lyricsState').textContent=silent?'Instrumental · lyrics retained while editing':sections+(sections===1?' section':' sections')
 caption.setCustomValidity(length>promptLimit?'Shorten the description or lyrics to 3,999 characters combined.':'')
 $('#promptCount').classList.toggle('bad',length>promptLimit)
 scale.disabled=!adapter.value
 $('#triggerInfo').parentElement.hidden=$('#insertTrigger').hidden
 fitSong()
}
document.addEventListener('input',e=>{if(e.target.closest('#render'))updateComposition()})
document.addEventListener('click',e=>{
 const button=e.target.closest('#randomSeed,[data-section]')
 if(!button)return
 const f=$('#render')
 if(!f)return
 const field=button.id==='randomSeed'?f.elements.seed:f.elements.lyrics
 if(button.id==='randomSeed')field.value=crypto.getRandomValues(new Uint32Array(1))[0]>>>1
 else{
  const a=field.selectionStart
  const prefix=a&&!field.value.slice(0,a).endsWith('\n')?'\n\n':''
  field.setRangeText(prefix+'['+button.dataset.section+']\n',a,a,'end')
  field.focus()
 }
 field.dispatchEvent(new Event('input',{bubbles:true}))
})
document.addEventListener('invalid',e=>{const fold=e.target.closest('#render details');if(fold)fold.open=true},true)

const promptLimit=3999
const chars=s=>Array.from(s).length
function songSeconds(text,pace){
 const words=text.replace(/\[[^\]]*\]/g,' ').match(/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]|[\p{L}\p{N}'’]+/gu)||[]
 const breaks=(text.match(/^\s*\[[^\]\n]+\]/gm)||[]).length
 return Math.max(15,5*Math.ceil((words.length*60/pace+12+breaks*3)/5))
}
function splitLyrics(text,limit,pace){
 // Keep sections intact whenever the whole section fits one generation.
 const parts=[]
 let current=''
 const fits=s=>chars(s)<=limit&&songSeconds(s,pace)<=600
 const add=chunk=>{
  const next=current?current+'\n'+chunk:chunk
  if(fits(next)){current=next;return true}
  if(!fits(chunk))return false
  if(current.trim())parts.push(current.trim())
  current=chunk
  return true
 }
 for(const block of text.split(/\n(?=[ \t]*\[[^\]\n]+\])/)){
  if(fits(block)){add(block);continue}
  const lines=block.split('\n')
  if(/^\s*\[[^\]]+\]\s*$/.test(lines[0])&&lines.length>1)lines.splice(0,2,lines.slice(0,2).join('\n'))
  for(const line of lines)if(!add(line))return []
 }
 if(current.trim())parts.push(current.trim())
 return parts
}
function lyricPlan(){
 const f=$('#render').elements
 const pace=Number($('#pace').value),lyrics=f.lyrics.value.trim(),space=promptLimit-chars(f.caption.value)
 const seconds=songSeconds(lyrics,pace)
 const parts=lyrics.length>50000?[]:seconds<=600&&chars(lyrics)<=space?[lyrics]:splitLyrics(lyrics,space,pace)
 const split=parts.length>1&&parts.length<=12&&$('#splitSong').checked&&!f.instrumental.checked
 return {seconds,parts,pace,split}
}
function fitSong(){
 const {duration,instrumental,lyrics,caption}=$('#render').elements
 const {seconds,parts,pace,split}=lyricPlan()
 const enabled=!instrumental.checked&&lyrics.value.trim()
 const auto=$('#autoFit').checked&&!!enabled
 $('#fitTools').hidden=!enabled
 $('#splitRow').hidden=!(parts.length>1&&parts.length<=12)
 if($('#splitRow').hidden)$('#splitSong').checked=false
 if(auto&&!split)duration.value=Math.min(seconds,600)
 if(split)duration.value=songSeconds(parts[0],pace)
 duration.readOnly=!!(auto||split)
 if(split){
  caption.setCustomValidity('')
  $('#promptCount').classList.remove('bad')
  $('#promptCount').textContent=parts.length+' parts · each within limit'
  $('#fitStatus').textContent=parts.map((p,i)=>'Part '+(i+1)+' · '+songSeconds(p,pace)+'s').join('   /   ')
 }else if(!parts.length&&enabled)$('#fitStatus').textContent='Shorten the description or break long lines before splitting.'
 else if(parts.length>12)$('#fitStatus').textContent='More than 12 parts. Divide the lyrics into smaller batches.'
 else if(parts.length>1)$('#fitStatus').textContent='Over the text or duration limit. Split into '+parts.length+' separate songs or shorten the lyrics.'
 else $('#fitStatus').textContent='Estimated '+time(seconds)+(seconds>Number(duration.value)?' · May cut off lyrics':' · Includes space for breaks')
 if(!caption.value.trim()||chars(caption.value)>3200)caption.setCustomValidity('Enter a description between 1 and 3,200 characters.')
 if(!split&&enabled&&seconds>600&&auto)lyrics.setCustomValidity('Split the lyrics or turn off automatic duration to set a shorter time.')
 else lyrics.setCustomValidity('')
 $('.renderAction').dataset.output=(split?parts.length+' songs':(duration.value||'—')+'s')+' · '+(fOutput())
}
function fOutput(){return $('#render').elements.save_mp3.checked?'WAV + MP3':'WAV'}
async function queueComposition(d){
 const {parts,pace,split}=lyricPlan()
 if(!split)return api('render',d)
 if(!confirm('Queue '+parts.length+' separate songs? Each starts a new performance. They may sound different.'))return null
 const entries=parts.map((lyrics,i)=>({...d,lyrics,duration:songSeconds(lyrics,pace),song_title:(d.song_title||'Untitled song').slice(0,100)+' - Part '+(i+1)}))
 return api('render-parts',entries)
}
function exportSettings(kind,settings){
 const a=document.createElement('a')
 a.download='flash-'+kind+'.json'
 a.href=URL.createObjectURL(new Blob([JSON.stringify({version:1,kind,settings},null,2)],{type:'application/json'}))
 a.click()
 setTimeout(()=>URL.revokeObjectURL(a.href),1500)
}
function writeGeneration(){
 const d={}
 for(const el of $('#render').elements){
  if(!el.name||(!$('#shareText').checked&&['song_title','caption','lyrics'].includes(el.name)))continue
  d[el.name]=el.type==='checkbox'?el.checked:el.value
 }
 d.genre=$('#genre').value
 d.keyscale=chosenKey()
 d.autoFit=$('#autoFit').checked
 d.pace=$('#pace').value
 exportSettings('generation',d)
}
async function readGeneration(file){
 if(!file||file.size>512000)throw Error('Choose a generation JSON file smaller than 500 KB.')
 const {version,kind,settings:d}=JSON.parse(await file.text())
 if(kind!=='generation'||version!==1||!d||!Object.hasOwn(d,'lm_base'))throw Error('Choose a Flash generation preset.')
 const f=$('#render'),missing=[],updates=[]
 for(const el of f.elements){
  if(!el.name||!Object.hasOwn(d,el.name))continue
  let value=d[el.name]
  if(el.type==='checkbox'?typeof value!=='boolean':typeof value!=='string')throw Error('Invalid setting for '+el.name)
  if(el.name==='adapter'&&value&&![...el.options].some(o=>o.value===value)){
   const matches=[...el.options].filter(o=>o.value.endsWith('/'+value.split('/').pop()))
   if(matches.length===1)value=matches[0].value
  }
  if(el.name==='keyscale'){
   if(value.length>40||value==='@other'||/[\r\n]/.test(value))throw Error('Invalid key')
   continue
  }
  if(el.tagName==='SELECT'&&![...el.options].some(o=>o.value===value)){
   if(!['adapter','dit','lm_base','hissyfilter'].includes(el.name))throw Error('Unknown '+el.name)
   missing.push(value.split('/').pop())
   value=el.options[0].value
  }
  if(el.type==='number'&&(value===''?el.required:!Number.isFinite(+value)||+value<+el.min||+value>+el.max))throw Error('Invalid '+el.name)
  updates.push([el,value])
 }
 if(missing.length&&!confirm('Unavailable here: '+missing.join(', ')+'. Use the default choices for these settings?'))return
 if(!f.isConnected||dirty&&!confirm('Replace the current settings with this preset?'))return
 for(const [el,value] of updates)if(el.type==='checkbox')el.checked=value;else el.value=value
 const genre=$('#genre'),tag=Object.hasOwn(styles,d.genre)?d.genre:''
 const prev=genreTag(genre.dataset.last)
 if(!Object.hasOwn(d,'caption')&&prev&&genre.dataset.tagged==='true'){
  if(f.elements.caption.value.startsWith(prev))f.elements.caption.value=f.elements.caption.value.slice(prev.length)
  else if(f.elements.caption.value===genre.dataset.last)f.elements.caption.value=''
 }
 genre.value=tag;genre.dataset.last=tag;genre.dataset.key='';genre.dataset.bpm=''
 if(tag&&!Object.hasOwn(d,'caption')&&f.elements.caption.value!==tag&&!f.elements.caption.value.startsWith(genreTag(tag))){
  f.elements.caption.value=f.elements.caption.value===exampleStyle?tag:genreTag(tag)+f.elements.caption.value
 }
 genre.dataset.tagged=String(!!tag&&(f.elements.caption.value===tag||f.elements.caption.value.startsWith(genreTag(tag))))
 importKey(d.keyscale||'')
 $('#autoFit').checked=d.autoFit===true
 $('#splitSong').checked=false
 $('#pace').value=['75','110','160'].includes(d.pace)?d.pace:'110'
 f.elements.steps.disabled=f.elements.sampler.disabled=false
 f.elements.adapter.dispatchEvent(new Event('change',{bubbles:true}))
 syncLyrics();syncKing();updateComposition();dirty=true
 toast('Settings imported. Review your song before generating.')
}
document.addEventListener('change',async e=>{
 if(e.target.id!=='loadSong')return
 const file=e.target.files[0];e.target.value=''
 if(file)try{await readGeneration(file)}catch(err){toast(err.message,true)}
})
document.addEventListener('click',e=>{
 if(e.target.closest('#exportSong'))writeGeneration()
 if(e.target.closest('#importSong'))$('#loadSong').click()
})

function filterOptions(){return [...(state.components?.hissyfilter?[.5,1,1.5]:[]),...(state.components?.luni?['luni']:[])]}
function filterName(v){return v==='luni'?'Luni SpecRefiner':'Hissyfilter '+Number(v).toFixed(1)+'×'}
function songTitle(f){return f.settings?.song_title||f.settings?.label||''}
function wavName(f,level=0){
 const title=songTitle(f).replace(/[<>:"/\\|?*\x00-\x1f\x7f]/g,'_').replace(/^[ .]+|[ .]+$/g,'')||'music'
 return title+(level==='luni'?' - Luni':+level?' - Hissyfilter '+Number(level).toFixed(1):'')+'.wav'
}
function compareAudio(f){
 const index=files.indexOf(f),levels=f.filtered||[]
 const buttons=levels.length?`<div class="row versions">${[0,...levels].map(v=>`<button type="button" class="compact" aria-pressed="${v===0}" data-action="listenVersion:${index}-${v}">${v==='luni'?'Luni':v?v.toFixed(1)+'×':'Original'}</button>`).join('')}</div>`:''
 const available=filterOptions().filter(x=>!levels.includes(x))
 return `<div class="stack audition">${buttons}<audio controls preload="none" src="/file?id=${url(f.id)}"></audio>
 <div class="between"><a download="${esc(wavName(f))}" href="/file?id=${url(f.id)}">Save WAV</a><a class="saveMP3" href="/mp3?id=${url(f.id)}" ${f.mp3?.includes(0)?'':'hidden'} download>Save MP3</a>${f.settings?btn('reuse:'+index,'Use settings','copy','compact'):''}</div>
 ${filterOptions().length?(available.length?`<div class="row"><label>Audio filter<select aria-label="Filter strength">${available.map(v=>`<option value="${v}" ${v===1?'selected':''}>${filterName(v)}</option>`).join('')}</select></label>${btn('filterWav:'+index,'Create version','audio-lines','compact')}</div>`:''):btn('settings','Get audio filters','download','compact')}</div>`
}
function library(){
 let wav=files.filter(f=>f.id.endsWith('.wav')),ad=files.filter(f=>f.id.endsWith('.safetensors'))
 return title('Library','Local samples and adapters',btn('refresh','Refresh','refresh-cw'))+`<div class="grid"><div class="stack"><h2>Samples · ${wav.length}</h2>${wav.map(f=>`<div class="panel stack"><div class="between"><h3 class="file">${esc(songTitle(f)||'Untitled song')}</h3>${f.settings?btn('renameSong:'+files.indexOf(f),'Rename','pencil','compact'):''}<time>${new Date(f.date*1000).toLocaleString()}</time></div><p class="file">${esc(kingNames[f.settings?.lm_base]||'Flash')} · ${f.settings?.adapter?esc(f.settings.adapter.name)+' × '+esc(f.settings.adapter.scale):'No LM LoRA'} · ${esc(f.settings?.dit==='@lvw'?'LvW Music f4':f.settings?.dit||'Original DiT')}</p><p>${esc(f.settings?.options?.caption||'')}</p>${compareAudio(f)}<details><summary>Generation settings</summary><pre>${esc(JSON.stringify(f.settings,null,2))}</pre></details></div>`).join('')}</div>
 <section class="panel"><h2>DiT adapters · ${ditFiles.length}</h2>${ditFiles.map((a,i)=>`<div class="line"><strong class="file">${esc(a.name)}</strong><p>${esc(a.tokenizer)} · ${a.merged?'Merged at '+a.scale:'Weights only'}</p><div class="between"><a href="/dit-file?id=${url(a.id)}">Download</a>${a.merged?btn('ditUse:'+i,'Use renderer','play','compact'):''}</div></div>`).join('')}<h2>LM adapters · ${ad.length}</h2>${ad.map(f=>`<div class="line"><div class="file">${esc(f.id)}<p>${esc(f.tokenizer)} · ${(f.size/1048576).toFixed(1)} MiB · ${new Date(f.date*1000).toLocaleDateString()}</p></div><div class="between pad"><a href="/file?id=${url(f.id)}">Download</a>${btn('use:'+files.indexOf(f),'Generate','play','compact')}</div></div>`).join('')}</section></div>`
}


async function stems(){
 const a=await api('tracks?n='+url(dataset)),st=await api('stems')
 view.innerHTML=title('Stem separation','Isolate a voice or remove it from the mix. Your source audio stays untouched.',`<select aria-label="Source dataset" id="stemsource">${opt(state.datasets,dataset)}</select>`)+`<div class="grid"><section class="stack"><form id="separate" class="panel stack"><h2>Source track</h2><label>Audio<select name="i" id="stemtrack" required>${a.map((s,i)=>`<option value="${i}" ${idx===i?'selected':''}>${esc(s.name)}</option>`).join('')}</select></label><div id="preview"></div><div class="fields"><label>${helpLabel('Model','method')}<select name="method"><option value="roformer">BS-RoFormer 1297</option><option value="demucs">HDemucs</option></select></label><label>${helpLabel('Overlap','overlap')}<select name="overlap"><option value="2">2× · Faster</option><option selected value="4">4× · Balanced</option><option value="8">8× · Detailed</option></select></label></div><div class="between">${select('Device','device',['cuda','cpu'],'cuda')}${submit('Separate stems','split')}</div><div id="busy"></div></form>
 <div id="stemProgress"></div><div class="between"><h2>Exports</h2>${btn('refresh','Refresh','refresh-cw','compact')}</div>
 ${st.map(f=>`<section class="panel stack"><h2>${esc(f.track)}</h2><span class="key">${esc(f.model)} ${f.model.startsWith("BS")?f.overlap+"×":""}</span><p>${time(f.seconds)} · 44.1 kHz · Stereo WAV · 24-bit</p>${['Vocals','Instrumental'].map(k=>`<div><div class="between"><h3>${k}</h3><div class="row"><a href="/stem?id=${f.id}&k=${k}" download="${esc(f.track)} - ${k}.wav">Save WAV</a>${btn('addstem:'+f.id+'-'+k,'Add to dataset','plus','compact')}</div></div><audio class="pad" controls preload="none" src="/stem?id=${f.id}&k=${k}"></audio></div>`).join('')}</section>`).join('')}</section>
 <div class="panel stack"><h2>Training with stems</h2>${select('Add exports to','target',state.datasets,dataset)}<p>New stems need a fresh description. Instrumentals get the instrumental label. Vocals keep the original lyrics for review.</p><p>Keep related mixes in the same split to avoid leaking validation audio into training.</p><h2>Choosing a model</h2><p>Start with BS-RoFormer for vocals. More overlap blends additional predictions at different offsets. Use CUDA for this model. HDemucs is faster on CPU and has fixed overlap.</p><p>Both run locally. Some reverb and bleed may remain. Both files share a gain adjustment, so you can mix them back together.</p></div></div>`
 preview()
}
function preview(){
 let i=$('#stemtrack').value
 $('#preview').innerHTML=i===''?'Import audio on Datasets first.':`<audio controls preload="none" src="/audio?n=${url(dataset)}&i=${i}"></audio>`
}
function busy(){
 if(!$('#busy'))return
 let a=state.job.action
 $('#busy').innerHTML=a?`<span class="key">${esc(a)} · ${esc(state.job.name)} in progress</span>`:''
 const b=$('#render button[type=submit]')
 if(b){
  const wait=!!(a||state.queue.hold||state.queue.running||state.queue.pending.length)
  b.textContent=wait?'Add song to queue':'Generate audio'
  $('#busy').textContent=wait?(state.queue.hold?'Queue on hold':(state.queue.running?.title||state.job.name||'GPU queue'))+' · '+state.queue.pending.length+' waiting':''
 }
}
async function show(next){
 if(dirty&&!confirm('Discard unsaved edits?'))return
 dirty=false;page=next
 $('nav').innerHTML=Object.entries(nav).map(([k,i])=>btn('page:'+k,k,i,page===k?'active':'')).join('')
 $('#crumb').textContent='ACE Music V1 Flash   /   '+page
 if(page==='Monitor'){
 view.innerHTML=title('Run monitor','Live generation and training progress.',`<select aria-label="Run" id="run">${opt(state.jobs,run)}</select>`+btn('page:Training','New run','plus','primary'))+'<div id="renderProgress" hidden></div><div id="queueDisplay"></div><div id="overview" class="stack"></div><details class="panel pad"><summary>Process log</summary><pre id="log"></pre></details>'
 monitor()
 }else if(page==='Datasets')await datasets()
 else if(page==='Stems'&&state.components?.stems===false)view.innerHTML=title(extras.stems[0],extras.stems[1],btn('settings','Install in Settings','download','primary'))
 else if(page==='Stems')await stems()
 else if(page==='Analyzer'&&state.components?.analysis===false)view.innerHTML=title(extras.analysis[0],extras.analysis[1],btn('settings','Install in Settings','download','primary'))
 else if(page==='Analyzer')await analysis()
 else if(page==='Training')await training()
 else if(page==='Generate'||page==='Library'){;[files,ditFiles]=await Promise.all([api('files'),api('adapters')]);view.innerHTML=page==='Generate'?generate():library();syncLyrics();syncKing()}
 else view.innerHTML=title('Settings','Installed components and local preferences')+`<div class="grid"><div class="stack"><section class="panel stack"><h2>Optional downloads</h2><p>Install once on this computer. Existing files are reused.</p><div id="tools"></div><p><a href="https://acemusic.ai" target="_blank" rel="noopener">ACE Music</a> v1 Flash · <a href="https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter/blob/main/LICENSE-ACE-Music-v1-Flash" target="_blank" rel="noopener">Community license</a> · Copyright © 2026 TimeDomain, Inc. All Rights Reserved.</p></section><section class="panel stack"><h2>Automatic captions</h2><p>Optional ACE-Step Captioner for Windows. The separate download needs about 7.5 GB on disk. It listens locally to tracks of at least 20 seconds. Existing captions and custom lyrics are preserved.</p><div id="download"></div>${state.captioner?btn('page:Datasets','Open datasets','library'):btn('install','Download captioner','download','primary')}<div id="busy"></div></section><section class="panel"><h2>Local workspace</h2>${line('Engine','ACE Music V1 Flash')+line('Tokenizers',Object.keys(state.presets).length+' supported')+line('Network','Loopback only')+line('Free disk',state.free+' GiB')}<p>Community tokenizer for research, learning and personal projects only.</p></section></div><section class="panel stack"><h2>Monitoring</h2>${select('Refresh interval in seconds','interval',['5','10','30','60'],localStorage.interval||'10')}<p>Refreshes measurements locally. Closing this page leaves the worker running.</p></section></div>`
 chromeUI();icons();window.scrollTo(0,0)
}
const extras={
 luni:['Luni Studio','Use SpecRefiner for high-frequency filtering in Generate or Library, and SpecEncoder for DiT training. Includes pinned model code.','263 MB','Generate'],
 lvw:['LvW Music f4','Optional four-step Euler renderer for faster previews. Replaces the selected DiT.','5.88 GB','Generate'],
 'king-balance':[kingNames['king-balance'],'Alternative Flash language model for generation. Works with LM LoRAs and merged DiTs. ABC is disabled.','3.9 GB','Generate'],
 'king-diverse':[kingNames['king-diverse'],'Try a different interpretation of the same lyrics and seed. Generation only, with ABC disabled.','3.9 GB','Generate'],
 ms2:['MS2 latent encoder','Alternative DiT training targets from 48 kHz recordings. Keeps the AceSpec cache separate. Research and learning only.','164 MB','Training'],
 hissyfilter:['Hissyfilter','Reduce decoder hiss on new songs or existing Library WAVs. Originals are preserved. Research and learning only.','1 MB','Generate'],
 stems:['Stem separation','BS-RoFormer and HDemucs for vocals and backing tracks.','1 GB','Stems'],
 analysis:['Vocal analysis','Align lyrics and estimate voice groups. Includes stem separation.','1.3 GB','Analyzer'],
 scores:['Score extraction','SheetSage2-Refined for LM training. CC BY-NC 4.0 weights for non-commercial use only.','3 GB','Training']
}
function toolCards(){
 const box=$('#tools')
 if(!box)return
 const locked=state.job.action||state.queue.running||state.queue.pending.length
 const install=$('[data-action="install"]')
 if(install)install.disabled=!!locked
 if(!state.components){box.textContent='Reconnect to the updated Studio server to manage downloads.';return}
 const html=Object.entries(extras).map(([key,[label,desc,size,tab]])=>{
  const ready=state.components[key],running=state.job.action==='Installing'&&state.job.name===key
  const failed=!ready&&state.exit&&state.last?.action==='Installing'&&state.last.name===key
  if(key==='analysis'&&!state.components.stems)size='2.3 GB'
  const detail=running?state.log.trim().split('\n').at(-1)?.slice(-110)||'Starting…':failed?'Installation failed. Check the process log in Monitor and retry.':ready?'Installed':'Approx. '+size
  return `<section class="extra"><div class="between"><strong>${label}</strong><span class="${ready?'good':'muted'}">${running?'Installing…':ready?'Installed':size}</span></div><p>${desc}</p>
   ${running||failed?`<p class="file" role="status">${esc(detail)}</p>`:''}
   ${ready?btn('page:'+tab,'Open '+tab,'','compact'):`<button type="button" class="compact" data-action="component:${key}" ${locked?'disabled':''}>${icon('download')}${running?'Installing…':failed?'Retry':'Install '+label.toLowerCase()}</button>`}</section>`
 }).join('')+(locked?'<p>Downloads are available when the current job and queue finish.</p>':'')
 if(box.dataset.last!==html){box.innerHTML=html;box.dataset.last=html;icons()}
}
function paintRender(){
 const box=$('#renderProgress')
 if(!box)return
 const r=state.render_progress
 if(r&&r.id&&box.dataset.job===r.id&&!r.failed){
  r.percent=Math.max(r.percent,Number(box.dataset.percent)||0)
 }
 if(r){box.dataset.job=r.id||'';box.dataset.percent=r.percent}
 box.hidden=!r
 if($('#run'))$('#run').hidden=!state.jobs.length||!!(r&&state.job.action)
 if(!r)return
 const names=['Plan','Music','DiT','Decode',r.filtering?'Filter':'Save']
 const stage=['Preparing song','Generating music','Rendering audio','Decoding waveform',r.filter_running?'Filtering audio':'Saving audio'][r.phase]
 const detail=r.failed?'See the process log in Monitor.':r.finished?'Ready to play in Library':r.filter_running?
   (r.chunk_count?r.chunks+' / '+r.chunk_count+' filter windows':'Loading filter'):
   r.phase===1?r.current.toLocaleString()+' / '+r.total.toLocaleString()+' tokens'+(r.rate?' · '+r.rate+' tokens/s':''):
   r.phase===2?r.steps+' sampling steps · '+r.duration+'s song':r.phase===3?'Converting to stereo audio':r.phase===0?'Loading models and planning the arrangement':'Writing the original WAV'
 const eta=r.eta||r.music_eta
 const label=r.eta?(r.filtering&&!r.filter_running?'Original WAV in':'Remaining'):r.music_eta?'Music stage left':'Remaining'
 const end=r.finished||r.failed
 const estimate=eta?'~'+time(eta):'Estimating…'
 const finish=eta?new Date(Date.now()+eta*1000).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'}):''
 const head=r.failed?'Job failed':r.finished?'Audio ready':stage
 box.innerHTML=`<section class="panel renderCard">
 <div class="between"><div><h2>${head}</h2><p>${esc(detail)}</p></div><div class="renderPct">${end?'':r.calibrated?'~':'≈'}${r.percent}%</div></div>
 <progress aria-label="Estimated audio progress" value="${r.percent}" max="100"></progress>
 ${r.standalone?'':`<div class="renderStages">${names.map((n,i)=>`<span class="${r.finished||i<r.phase?'good':i===r.phase?'key':'muted'}">${i<r.phase||r.finished?'✓ ':''}${n}</span>`).join('')}</div>`}
 <div class="between renderTimes"><span>Elapsed <b>${time(r.seconds)}</b></span>
 ${end?r.finished?btn('page:Library','Open Library','folder-open','compact'):'':`<span>${label} <b>${estimate}</b></span>${finish?`<span>${r.eta?(r.filtering&&!r.filter_running?'WAV ready':'Finish'):'Stage ends'} <b>~${finish}</b></span>`:''}`}</div>
 ${end?'':`<p class="renderHint">${r.filter_running?'Based on processed audio windows.':r.calibrated?'Estimated from local renders and live progress.':'Overall progress is approximate. Full timing becomes available after a completed render.'}${r.filtering&&!r.filter_running?' Hissyfilter runs after the original WAV.':''}</p>`}</section>`
}
function chromeUI(){
 paintRender()
 toolCards()
 if($('#stemProgress'))$('#stemProgress').innerHTML=(state.stem_progress||[]).map(r=>'<div class="panel"><h2>'+esc(r.track)+' · Processing</h2>'+meter(r.model==='roformer'?'BS-RoFormer 1297':'HDemucs',r.device.toUpperCase()+' · '+r.percent+'%',r.percent)+'<p>Listen below once this export finishes.</p></div>').join('')
 let g=state.gpu,a=state.job.action
 $('#device').innerHTML=`<span class="good dot">Local GPU</span><strong>${esc(g.name?.replace('NVIDIA GeForce ','')||'Detecting…')}</strong>${g.total?meter('VRAM',(g.used/1024).toFixed(1)+' / '+g.total/1024+' GiB',100*g.used/g.total):''}`
 $('#connection').textContent=a?(a==='External run'?'Batch job':a)+' · '+(state.queue.running?.title||state.job.name):state.exit?'Last job failed':'Local · Ready'
 $('#connection').style.color=!a&&state.exit?'var(--bad)':''
 if($('#log'))$('#log').textContent=state.log
 if($('#download'))$('#download').textContent=state.captioner?'Installed':state.download+'% downloaded'
 busy()
}
async function refresh(){
 const requested=run,old=state
 let s=await api('status?n='+url(requested))
 if(requested!==run)return
 const target=s.job.action==='Training'&&s.jobs.includes(s.job.name)?s.job.name:null
 const changed=target&&(!old||old.job.action!=='Training'||old.job.name!==target)
 const next=changed?target:!old&&s.jobs.includes(s.last?.name)?s.last.name:requested
 if(next!==requested){
   s=await api('status?n='+url(next))
   if(requested!==run)return
   run=next
 }
 state=s
 if(!s.jobs.includes(run))run=s.selected
 if(!s.datasets.includes(dataset))dataset=s.datasets[0]
 if(!s.datasets.includes(reviewSet))reviewSet=dataset
 if(page==='Training')$('#train')?.updatePlan?.()
 if(!old||next!==requested){

   if(page==='Monitor'){await show('Monitor');return}
 }
 if($('#run')&&JSON.stringify(old.jobs)!==JSON.stringify(s.jobs))$('#run').innerHTML=opt(s.jobs,run)
 if(page==='Stems'&&old.stem_progress?.length&&!s.stem_progress?.length){await show('Stems');toast('Stem list refreshed')}if(old.job.action&&!s.job.action){toast(s.exit?'Job failed. See the monitor log.':'Job finished',!!s.exit);if(!dirty&&['Settings','Library','Datasets','Stems'].includes(page))await show(page)}
 chromeUI();if(page==='Monitor')monitor()
}
async function tick(){try{await refresh()}catch(e){$('#connection').textContent='Disconnected · Retrying';console.error(e)}finally{setTimeout(tick,1000*(state?.render_progress&&state.job.action?3:Number(localStorage.interval||10)))}}
document.onclick=async e=>{
 if(e.target.id==='insertTrigger'){
 const tr=files.find(x=>x.id===$('[name=adapter]').value)?.trigger,field=$('[name=caption]')
 if(tr&&!field.value.startsWith(tr)){
  const genre=$('#genre'),tag=genreTag(genre.value)
  if(genre.dataset.tagged==='true'&&field.value.startsWith(tag)){
   const content=field.value.slice(tag.length)
   if(!content.startsWith(tr))field.value=tag+tr+', '+content
  }else field.value=tr+', '+field.value
  dirty=true;updateComposition()
 }
 return
 }
 const b=e.target.closest('[data-action]');if(!b)return
 const [a,v]=b.dataset.action.split(':')
 if(a==='renameSong'){
  const f=files[v],name=prompt('Song title',songTitle(f))
  if(name===null)return
  if(name.trim().length>120)return toast('Use up to 120 characters.',true)
  const saved=await api('song-title',{id:f.id,song_title:name.trim()})
  f.settings.song_title=saved.song_title
  const panel=b.closest('.panel')
  panel.querySelector('h3').textContent=songTitle(f)||'Untitled song'
  const version=panel.querySelector('[aria-pressed=true]')?.dataset.action.split('-').pop()||0
  panel.querySelector('a[download]').download=wavName(f,version)
  return
 }
 if(a==='listenVersion'){
  const [i,level]=v.split('-'),box=b.closest('.audition'),player=box.querySelector('audio'),link=box.querySelector('a')
  const pos=player.currentTime,resume=!player.paused
  const path=level!=='0'?'/filtered?id='+url(files[i].id)+'&strength='+level:'/file?id='+url(files[i].id)
  for(const x of box.querySelectorAll('.versions button'))x.setAttribute('aria-pressed',String(x===b))
  const mp3=box.querySelector('.saveMP3')
  mp3.hidden=!files[i].mp3?.includes(level==='luni'?'luni':+level)
  mp3.href='/mp3?id='+url(files[i].id)+'&strength='+level
  link.href=path;link.download=wavName(files[i],level)
  player.preload='metadata';player.src=path;player.load();player.currentTime=pos
  if(resume)await player.play()
  return
 }
 if(a==='filterWav'){
  const level=b.closest('.audition').querySelector('select').value
  b.disabled=true
  try{await api('filter?id='+url(files[v].id)+'&strength='+level,{});await refresh();toast('Filtering a copy. Library refreshes when ready.')}finally{b.disabled=false}
  return
 }
 if(a==='component'){
  const [label,desc]=extras[v]
  if(!confirm('Install '+label.toLowerCase()+'?\n\n'+desc+(v==='scores'?'\n\nSelect OK to confirm non-commercial use.':'')))return
  b.disabled=true
  try{await api('components?key='+url(v)+(v==='scores'?'&noncommercial=true':''),{});await refresh()}finally{b.disabled=false}
  return
 }
 if(a==='addstem'){
 const target=$('[name=target]').value,k=v.split('-').at(-1),id=v.slice(0,-k.length-1)
 idx=await api('addstem?n='+url(target)+'&id='+id+'&k='+k,{})
 dataset=target;await show('Datasets');toast('Stem added. Write a new description.');return
 }
 if(a==='queueUp'||a==='queueRemove'){
  if(a==='queueRemove'&&!confirm('Remove this waiting song from the queue?'))return
  await api('queue-song?request='+url(v)+'&move='+(a==='queueUp'?'up':'remove'),{})
  return refresh()
 }
 if(a==='hold'){await api('queue?hold='+v,{});return refresh()}
  if(a==='page')return show(v)
 if(a==='refresh')return show(page)
 if(a==='new')$('#create').hidden=!$('#create').hidden
 if(a==='song'){if(dirty&&!confirm('Discard unsaved edits?'))return;idx=+v;dirty=false;list();editor()}
 if(a==='settings')return show('Settings')
 if(a==='pause'||a==='resume'){await api('control?n='+url(run)+'&action='+a,{});await refresh()}
 if(a==='ditUse'){selectedDit=ditFiles[+v].name;draft=null;return show('Generate')}
 if(a==='use'||a==='reuse'){draft=a==='reuse'?files[v].settings:null;chosen=a==='use'?files[v].id:files.find(f=>f.id.endsWith('/'+draft?.adapter?.name+'.safetensors'))?.id||'base';return show('Generate')}
 if(a==='caption'||a==='install'){
  if(a==='install'&&!confirm('Download the optional captioner and its verified Windows runtime? Allow about 7.5 GB.'))return
  if(dirty)return toast('Save the current track first.')
  await api('caption?n='+url(dataset)+'&install='+(a==='install'),{});toast('Started. Follow progress on Monitor.');await refresh()
 }
}
document.oninput=e=>{if(e.target.id==='filter')list();else if(e.target.closest('#edit,#train,#render'))dirty=true}
document.onchange=async e=>{
 let t=e.target
 if(t.id==='stemsource'){dataset=t.value;idx=0;await show('Stems')}
 if(t.id==='stemtrack')preview()
 if(t.name==='adapter'){
 const tr=files.find(x=>x.id===t.value)?.trigger
 $('#triggerInfo').textContent=tr?'Trigger · '+tr:'No trigger required'
 $('#insertTrigger').hidden=!tr;updateComposition()
 }
 if(t.name==='method')$('[name=overlap]').disabled=t.value==='demucs'
 if(t.id==='run'){run=t.value;state=await api('status?n='+url(run));await show('Monitor')}
 if(t.id==='dataset'){if(dirty&&!confirm('Discard unsaved edits?')){t.value=dataset;return}dataset=t.value;idx=0;dirty=false;await datasets()}
 if(t.name==='interval')localStorage.interval=t.value
 if(t.name==='dit')syncRenderer()
 if(['adapter','scale'].includes(t.name))modelSummary()
 if(t.name==='lm_base')syncKing()
 if(t.name==='instrumental')syncLyrics()
 if(t.name==='sample_instrumental')$('[name=sample_lyrics]').disabled=t.checked
 if(t.id==='upload'&&t.files.length){
  if(dirty)return toast('Save the current track first')
  let form=new FormData;for(const f of t.files)form.append('files',f)
  toast('Importing files…');let res=await api('import?n='+url(dataset),form);toast([res.added+' imported',...res.skipped].join('\n'),!!res.skipped.length);await datasets()
 }
}
document.onsubmit=async e=>{
 e.preventDefault();let f=e.target,d={}
 for(let el of f.elements)if(el.name)d[el.name]=el.type==='checkbox'?el.checked:el.type==='number'?(el.value===''?null:+el.value):el.value
 if(d.sample_instrumental)d.sample_lyrics='[Instrumental]'
 delete d.sample_instrumental
 if(d.instrumental)d.lyrics='[Instrumental]';else if(f.id==='render')d.lyrics=d.lyrics.trim()
 delete d.instrumental
 if(f.id==='separate'){
 await api('separate?n='+url(dataset)+'&i='+d.i+'&device='+d.device+'&method='+d.method+'&overlap='+d.overlap,{})
 await refresh();toast('Separating vocals and backing track…')
 }
 if(f.id==='create'){if(dirty&&!confirm('Discard unsaved track edits?'))return;await api('create?n='+url(d.n)+'&source='+(d.copy?url(dataset):''),{});dataset=d.n;idx=0;dirty=false;await refresh();await datasets()}
 if(f.id==='edit'){await api('edit?n='+url(dataset)+'&i='+idx,d);dirty=false;rows[idx]={...rows[idx],...d};trackSizes[idx]=await api('text-size',{...d,duration:rows[idx].duration});list();showSize(trackSizes[idx]);toast('Track saved')}
 if(f.id==='render'){
  if(f.id==='render'&&!d.lyrics.trim())return toast('Enter lyrics or select Instrumental.',true)
  d.keyscale=chosenKey()
  const send=f.querySelector('button[type=submit]')
  if(send.disabled)return
  send.disabled=true
  let reply
  try{reply=await queueComposition(d)}finally{send.disabled=false}
  if(!reply)return
  dirty=false

  await refresh();await show('Monitor');toast(reply?.queued?reply.queued.length+' added to queue':'Job started')
 }
}
document.addEventListener('play',e=>{if(e.target.tagName==='AUDIO')document.querySelectorAll('audio').forEach(player=>{if(player!==e.target)player.pause()})},true)
window.onresize=()=>{if(page==='Monitor'&&state)monitor()}
tick()

function queueCard(s){
 const q=s.queue
 if(!q)return ''
 const live=q.running||(s.job.action?s.job:null),n=q.pending.length
 const summary=live?'Running':q.hold?'On hold':n?'Starting':'Idle'
 const recent=q.history.slice().reverse()
 const opened=$('#queueHistory')?.open
 function row(j,badge,kind,index=-1){
  const song=j.action==='Generating'
  const meta=song&&j.lm?[kingNames[j.lm]||'Flash',j.adapter||'No LM LoRA',j.dit==='@lvw'?'LvW Music f4':j.dit||'Original DiT',j.duration+'s',j.mp3?'WAV + MP3':'WAV']: [j.action]
  const end=j.finished||Date.now()/1000
  if(j.started&&end>=j.started)meta.push(time(Math.floor(end-j.started)))
  if(kind==='active'&&song&&s.render_progress?.eta>0)meta.push('About '+time(s.render_progress.eta)+' left')
  const actions=song&&index>=0&&j.request?`<div class="row">${index?btn('queueUp:'+j.request,'Move up','arrow-up','compact'):''}${btn('queueRemove:'+j.request,'Remove','x','compact')}</div>`:''
  return `<div class="queueItem ${kind}"><span>${esc(badge)}</span><div><strong>${esc(j.title||j.name)}</strong><p>${meta.map(esc).join(' · ')}</p></div>${actions}</div>`
 }
 return `<section class="panel gpuQueue"><div class="between"><h2>GPU queue</h2><div class="row"><span class="key">${summary} · ${n} waiting</span>${q.hold||live||n?btn('hold:'+!q.hold,q.hold?'Resume queue':'Hold next job',q.hold?'play':'pause','compact'):''}</div></div>
 ${q.hold?'<p>New jobs are on hold. Any active job will finish.</p>':''}
 ${live?row(live,'Now','active'):''}
 ${q.pending.map((j,i)=>row(j,i?String(i+1):'Next','waiting',i)).join('')}
 ${!live&&!n&&!q.hold?'<p>Ready for a song or training run.</p>':''}
 ${recent.length?`<details id="queueHistory" ${opened?'open':''}><summary>History · ${recent.length} ${recent.length===1?"job":"jobs"} · ${recent.filter(j=>j.result===0).length} finished</summary>${recent.map(j=>row(j,j.result===0?'Finished':j.result==='paused'?'Paused':j.result==='interrupted'?'Stopped':'Failed',j.result===0?'success':'issue')).join('')}</details>`:''}</section>`
}
let reviewSet='',songNumber=0
async function analysis(){
 const key='?n='+url(reviewSet), a=await api('review'+key),p=a.progress,i=songNumber,r=a.lines?.[i]
 if(page!=='Analyzer')return
 view.innerHTML=title('Vocal analyzer','Review the lyrics and voices together. Voice groups are estimates and can change between songs.')+`<div id="analysis" class="stack"><section class="panel stack"><div class="fields"><label>Dataset<select id="reviewSet">${opt(state.datasets,reviewSet)}</select></label>
 ${a.lines?`<label>Track<select id="reviewTrack">${a.tracks.map((t,j)=>`<option value="${j}" ${i===j?'selected':''}>${esc(t.name)}</option>`).join('')}</select></label>`:''}</div>
 ${!a.lines?`<p id="analysisStage">${esc(p?.stage||'Separate vocals, align supplied lyrics and estimate line languages.')}</p><button id="analyzeNow">Start or resume analysis</button>`:
 `<div class="row"><label><input id="vocals" type="checkbox" checked> Vocals only</label><audio controls id="listen" src="/listen${key}&i=${i}&vocal=true"></audio></div>
 <p>Check long lines and possible overlaps by ear. A and B have no assigned gender. Only fully approved songs receive corrected lyrics in the exported dataset.</p><div class="row"><button id="saveLines" class="primary">Save track</button><button id="exportLines">Export combined dataset</button></div>`}</section>
 ${(r||[]).map((l,j)=>`<section class="panel stack lyricLine"><div class="between"><button data-seek="${j}">▶ Line ${j+1}</button><span>${l.overlap?'Possible overlap · ':''}${l.review||l.end-l.start>12?'Check timing or labels':''}</span><label><input type="checkbox" name="approved" ${l.approved?'checked':''}> Approved</label></div>
 ${input('Lyric','text',l.text)}<div class="fields">${num('Start · s','start',l.start,0,a.tracks[i].duration,'any')}${num('End · s','end',l.end,0,a.tracks[i].duration,'any')}${select('Voice','voice',['?','A','B','Both'],l.voice)}${select('Language','language',['unknown','en','no','da','fi','is','sv','other'],l.language)}</div></section>`).join('')}</div>`
 $('#reviewSet').onchange=e=>{if(dirty&&!confirm('Discard unsaved edits?')){e.target.value=reviewSet;return}dirty=false;reviewSet=e.target.value;songNumber=0;analysis()}
 if(!a.lines){
 $('#analyzeNow').onclick=async()=>{await api('analyze'+key,{});await refresh();await analysis()}
 if(state.job.action==='Analyzing'&&state.job.name===reviewSet){
 $('#analyzeNow').disabled=true
 if(p)$('#analysisStage').textContent=p.stage+' · '+(p.i+1)+' / '+p.n+' · '+p.track
 const node=$('#analysis');setTimeout(()=>{if(node.isConnected)analysis()},15000)
 }
 return
 }
 const audio=$('#listen'),nodes=[...document.querySelectorAll('.lyricLine')]
 let stop=Infinity,edited=false
 nodes.forEach(n=>n.oninput=()=>{dirty=edited=true})
 $('#reviewTrack').onchange=e=>{if(edited&&!confirm('Discard unsaved edits?')){e.target.value=i;return}dirty=false;songNumber=+e.target.value;analysis()}
 $('#vocals').onchange=e=>{let pos=audio.currentTime;audio.src='/listen'+key+'&i='+i+'&vocal='+e.target.checked;audio.currentTime=pos}
 audio.ontimeupdate=()=>{if(audio.currentTime>=stop){audio.pause();stop=Infinity}}
 nodes.forEach(n=>n.querySelector('button').onclick=()=>{stop=+n.querySelector('[name=end]').value;audio.currentTime=+n.querySelector('[name=start]').value;audio.play()})
 const save=async()=>{await api('review'+key+'&i='+i,nodes.map(n=>Object.fromEntries([...n.querySelectorAll('[name]')].map(e=>[e.name,e.type==='checkbox'?e.checked:e.type==='number'?+e.value:e.value]))));dirty=edited=false;toast('Saved track')}
 $('#saveLines').onclick=save
 $('#exportLines').onclick=async()=>{const name=prompt('New dataset name',reviewSet+' reviewed');if(name){await save();await api('review-export'+key+'&target='+url(name),{});await refresh();toast('Created '+name)}}
}

/* Cover score picker v2: pick a score, or upload a reference song to make one */
;(()=>{
 let busy=false,timer=null
 const text=(id,msg)=>{const e=document.getElementById(id);if(e)e.textContent=msg}
 const fill=(sel,list,keep)=>{
  sel.textContent=''
  sel.add(new Option('None (normal song)',''))
  for(const s of list)sel.add(new Option(s.label,s.file))
  if(keep&&list.some(s=>s.file===keep))sel.value=keep
 }
 const scores=async()=>{try{return await (await fetch('/cover-scores')).json()}catch(e){return []}}
 function watch(){
  clearInterval(timer)
  timer=setInterval(async()=>{
   let j
   try{j=await (await fetch('/cover-job')).json()}catch(e){return}
   if(j.state==='running'){text('coverStatus',j.message||'Working...');return}
   clearInterval(timer)
   if(j.state==='done'){
    const sel=document.querySelector('#render [name=score_file]')
    if(sel)fill(sel,await scores(),j.file)
    text('coverStatus','Score ready and selected: '+(j.name||''))
   }else if(j.state==='error'){
    text('coverStatus',(j.message||'Failed')+(/voice/i.test(j.message||'')?' Clear the lyrics box and upload again.':''))
   }
  },2000)
 }
 async function send(file){
  if(!file)return
  const fd=new FormData()
  fd.append('file',file)
  const ly=document.getElementById('coverLyrics')
  fd.append('lyrics',ly?ly.value:'')
  text('coverStatus','Uploading...')
  try{
   const r=await fetch('/cover-upload',{method:'POST',headers:{'X-Studio':'local'},body:fd})
   if(!r.ok){
    let m='Upload failed'
    try{const e=await r.json();m=typeof e.detail==='string'?e.detail:m}catch(_){}
    text('coverStatus',m)
    return
   }
  }catch(e){text('coverStatus','Upload failed');return}
  text('coverStatus','Starting SheetSage2 (the first load can take a minute)...')
  watch()
 }
 async function addCoverPicker(){
  const f=document.getElementById('render')
  if(busy||!f||f.elements.score_file)return
  busy=true
  try{
   const list=await scores()
   const form=document.getElementById('render')
   const host=form&&form.querySelector('.arrange')
   if(!host||form.elements.score_file)return
   const wrap=document.createElement('div')
   wrap.className='coverScore'
   wrap.style.cssText='margin-top:14px;display:grid;gap:8px'
   const label=document.createElement('label')
   label.textContent='Cover score (.abc)'
   const sel=document.createElement('select')
   sel.name='score_file'
   fill(sel,list,'')
   label.appendChild(document.createElement('br'))
   label.appendChild(sel)
   const pick=document.createElement('label')
   pick.className='btn'
   pick.textContent='Upload reference song'
   const input=document.createElement('input')
   input.type='file'
   input.hidden=true
   input.accept='.mp3,.flac,.wav,.ogg'
   input.addEventListener('change',()=>{send(input.files[0]);input.value=''})
   pick.appendChild(input)
   const det=document.createElement('details')
   const sum=document.createElement('summary')
   sum.textContent='Reference lyrics (optional)'
   const ta=document.createElement('textarea')
   ta.id='coverLyrics'
   ta.rows=4
   ta.placeholder='Paste the song\u2019s lyrics if it has a sung melody to follow. Leave empty to follow chords and instruments only.'
   det.appendChild(sum)
   det.appendChild(ta)
   const note=document.createElement('p')
   note.className='muted'
   note.id='coverStatus'
   note.textContent='Optional. Flash follows this song\u2019s melody and chords instead of writing its own score. Upload a song to make one (needs the GPU free), then set Duration close to its length.'
   wrap.append(label,pick,det,note)
   host.insertAdjacentElement('afterend',wrap)
  }finally{busy=false}
 }
 new MutationObserver(()=>{addCoverPicker()}).observe(document.body,{childList:true,subtree:true})
 addCoverPicker()
})()
