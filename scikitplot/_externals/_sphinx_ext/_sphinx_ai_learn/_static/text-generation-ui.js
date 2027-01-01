/* Shared AI Learn text-generation runtime + lifecycle helpers. */
(() => {
  'use strict';
  const CHAT_CONTRACT='scikitplot-chat-v1';
  const modelApi=()=>window.AI_ASSISTANT_MODEL_API||null;
  const endpointApi=()=>window.AI_ASSISTANT_ENDPOINT_API||null;
  const generationUi=()=>window.AI_LEARN_GENERATION_UI||null,readable=()=>window.AI_LEARN_READABLE;

  function activeModel(){
    try{const api=modelApi(),state=api&&typeof api.getState==='function'?api.getState():null,active=state&&state.active;if(active&&(active.model||active.id))return{model:String(active.model||active.id),label:String(active.label||active.model||active.id),effort:state.effort||null};}catch{}
    try{const rows=Array.isArray(window.AI_ASSISTANT_CONFIG?.panelApiModels)?window.AI_ASSISTANT_CONFIG.panelApiModels:[];if(rows.length)return{model:String(rows[0].model||rows[0].id||''),label:String(rows[0].label||rows[0].model||rows[0].id||''),effort:null};}catch{}
    return{model:'',label:'Not selected',effort:null};
  }
  function chatEndpoint(){
    try{const api=endpointApi();if(api&&typeof api.resolveEndpoint==='function'){const direct=api.resolveEndpoint('chat');if(direct)return String(direct).replace(/\/+$/,'');}}catch{}
    try{const rows=Array.isArray(window.AI_ASSISTANT_CONFIG?.panelApiModels)?window.AI_ASSISTANT_CONFIG.panelApiModels:[];if(rows.length&&rows[0].endpoint)return String(rows[0].endpoint).replace(/\/+$/,'');}catch{}
    return'';
  }
  /** Whether a press can send at all: there is a model, and a place that answers. */
  function canSend(){return Boolean(activeModel().model&&chatEndpoint());}
  /** Tell when another model is chosen, also when the Assistant comes later than the page. */
  function followModel(listener){
    const follow=()=>modelApi()?.onChange?.(()=>listener());
    follow();window.addEventListener?.('ai-assistant-model-api-ready',()=>{follow();listener();});
  }
  function extractReply(data){
    data=data&&typeof data==='object'?data:{};
    if(Array.isArray(data.choices)&&data.choices.length){const msg=data.choices[0]&&data.choices[0].message;if(msg&&typeof msg.content==='string'&&msg.content.trim())return msg.content.trim();}
    if(Array.isArray(data.content)){const value=data.content.filter(x=>x&&x.type==='text'&&typeof x.text==='string').map(x=>x.text).join('\n').trim();if(value)return value;}
    for(const key of ['reply','answer','text'])if(typeof data[key]==='string'&&data[key].trim())return data[key].trim();
    return'';
  }
  // The provider stopped because the length limit was reached: the end of the text is missing.
  function wasCut(data){return data?.choices?.[0]?.finish_reason==='length'||data?.stop_reason==='max_tokens';}
  function canonicalRequest(input){
    input=input&&typeof input==='object'?input:{};
    if(input.contract&&input.contract!==CHAT_CONTRACT)throw new Error('Unsupported text-generation request contract.');
    const context=input.context&&typeof input.context==='object'?input.context:{};
    const rawMaxTokens=input.max_tokens==null?1400:input.max_tokens;
    if(typeof rawMaxTokens!=='number'||!Number.isInteger(rawMaxTokens)||rawMaxTokens<256||rawMaxTokens>32000)throw new Error('max_tokens must be an integer from 256 to 32000.');
    const maxTokens=rawMaxTokens;
    // A model reads what a reader reads, whether it is from a field, a kept form or a record.
    const words=(value,most)=>readable().text(String(value||'')).slice(0,most);
    return{contract:CHAT_CONTRACT,model:String(input.model||''),user_message:words(input.user_message,20000),context:{page_text:words(context.page_text,32000),page_descriptor:words(context.page_descriptor||'AI Learn text generation',1000)},max_tokens:maxTokens,stream:false};
  }
  /**
   * Join what a model is given. `ids` are the records of it that still fit: a draft names them as what it was made from. `marks` say in which state.
   * `fits` counts the parts of each `kind` that are in it, and `cut` the characters at its end that are not: so a page can say what the model gets.
   */
  function contextOf(parts,limit=32000){
    let at=0;const ids=new Set(),marks={},fits={};
    for(const {line,id,mark,kind} of parts){if(at<limit){if(id){ids.add(id);if(mark)marks[id]=mark;}if(kind)fits[kind]=(fits[kind]||0)+1;}at+=line.length+2;}
    const text=parts.map(part=>part.line).join('\n\n');
    return{text:text.slice(0,limit),ids:[...ids],marks,fits,cut:Math.max(0,text.length-limit)};
  }
  /** An error that is no fault: the words say everything. */
  function kept(words){return Object.assign(new Error(words),{calm:true});}
  async function runRequest(input,{signal,model:knownModel,onSwitch}={}){
    const endpoint=chatEndpoint(),request=canonicalRequest(input);
    if(!endpoint)throw new Error('The active Assistant profile has no chat endpoint.');
    if(!request.model)throw new Error('Nothing was sent. No model is chosen. Choose a model.');
    const transport=generationUi()?.fetchJson,ask=generationUi()?.askModel;
    if(typeof transport!=='function'||typeof ask!=='function')throw new Error('Shared AI Learn runtime transport is unavailable.');
    // The owner can pause the models. A pause that the page knows of is asked about again; while it lasts, the text stays here.
    const held=await generationUi().heldBack?.(endpoint,request.model,false,signal);
    if(held)throw kept(`${held} Nothing was sent.`);
    const answer=await ask(request.model,name=>transport(endpoint,{method:'POST',headers:{'Content-Type':'application/json','Accept':'application/json'},body:JSON.stringify({...request,model:name}),signal},{label:'AI text generation',timeoutMs:120000,maxBytes:1024*1024}),onSwitch).catch(async error=>{
      // Nothing was made and nothing was paid. The page did not know of the pause yet.
      const why=error?.status===503?await generationUi().heldBack?.(endpoint,request.model,true,signal):'';
      throw why?kept(why):error;
    });
    const payload=answer.body;
    // From here on: the model that answered, not the one that was asked first.
    request.model=answer.model;
    const now=activeModel(),model=[knownModel,now].find(m=>m&&m.model===answer.model)||{model:answer.model,label:answer.model,effort:null};
    const reply=readable().text(extractReply(payload)).trim(),cut=wasCut(payload);
    if(!reply)throw new Error(cut?'The model used the whole length limit for thinking and wrote no text. Choose another model, less effort, or “Much detail” for more room.':'The AI runtime returned no text.');
    return{reply,cut,payload,request,model,endpoint,note:answer.note};
  }
  async function run({userMessage,pageText,pageDescriptor,maxTokens=1400,signal,onSwitch}){
    const model=activeModel();
    return runRequest({contract:CHAT_CONTRACT,model:model.model,user_message:userMessage,context:{page_text:pageText,page_descriptor:pageDescriptor},max_tokens:maxTokens,stream:false},{signal,model,onSwitch});
  }

  function workflowMessage(messages,key,fallback,context){
    const value=messages&&messages[key];
    if(typeof value==='function')return String(value(context||{})||fallback||'');
    if(typeof value==='string')return value;
    return String(fallback||'');
  }

  function createWorkflow(options){
    options=options&&typeof options==='object'?options:{};
    const runButton=options.runButton||null,cancelButton=options.cancelButton||null;
    const publishButtons=Array.isArray(options.publishButtons)?options.publishButtons.filter(Boolean):[];
    const messages=options.messages||{};
    const publication=options.publication&&typeof options.publication==='object'?options.publication:null;
    let controller=null,running=false,publishing=false;

    const status=(value,state='idle')=>{if(typeof options.status==='function')options.status(String(value||''),state);};
    const currentDraft=()=>typeof options.getDraft==='function'?options.getDraft():null;
    const readProfile=()=>typeof options.readProfile==='function'?options.readProfile():{};
    // What is missing or too long, in words, or nothing.
    const refused=()=>typeof options.refuse==='function'?String(options.refuse()||''):'';

    function sync(){
      const draft=currentDraft();
      if(runButton)runButton.disabled=running||publishing;
      if(cancelButton)cancelButton.hidden=!(running&&controller);
      const unavailable=!draft||publication?.box?.blocked()===true;
      for(const button of publishButtons)button.disabled=running||publishing||unavailable;
      try{if(typeof options.onSync==='function')options.onSync({running,publishing,draft});}catch{}
    }

    function requestFor(profile,startState){
      const request=typeof options.buildRequest==='function'?options.buildRequest(profile,startState):null;
      if(!request||typeof request!=='object')throw new Error('Generation request is unavailable.');
      return canonicalRequest(request);
    }

    async function copyRequest(){
      const profile=readProfile(),why=refused();
      if(why){status(why,'warning');return false;}
      let request;
      try{request=requestFor(profile);}catch(error){status(String(error?.message||error),'error');return false;}
      // Without a service there is no model to choose. The request can go to any AI.
      if(options.requireModel!==false&&!request.model&&chatEndpoint()){status(workflowMessage(messages,'copyModelMissing','Nothing was copied. No model is chosen. Choose a model.'),'warning');return false;}
      try{await navigator.clipboard.writeText(JSON.stringify(request,null,2));status(workflowMessage(messages,'copySuccess','Generation request copied. No network request was sent.'),'success');return true;}
      catch{status(workflowMessage(messages,'copyFailure','Clipboard is unavailable. The draft settings remain editable.'),'warning');return false;}
    }

    // options.drafts: the store of this place, options.again: asks before the same request is sent again,
    // options.draftId: the entry that is shown.
    async function generate(another=false){
      if(running||publishing)return false;
      const profile=readProfile(),why=refused();
      if(why){status(why,'warning');return false;}
      let request,startState;
      try{
        startState=typeof options.captureRunState==='function'?options.captureRunState({profile}):undefined;
        request=requestFor(profile,startState);
      }catch(error){status(String(error?.message||error),'error');return false;}
      if(options.requireModel!==false&&!request.model){status(workflowMessage(messages,'generateModelMissing','Nothing was sent. No model is chosen. Choose a model.'),'warning');return false;}
      const wanted=JSON.stringify(request);
      if(options.drafts){
        await options.drafts.ready;if(running||publishing)return false;
        const same=another?null:options.drafts.same(wanted);
        if(same){if(options.again)options.again.ask(same);else status('You already made this with the same settings.','warning');return false;}
      }
      if(typeof runRequest!=='function'){status(workflowMessage(messages,'runtimeUnavailable','AI generation runtime helpers are unavailable on this page.'),'warning');return false;}
      controller=typeof AbortController==='function'?new AbortController():null;
      running=true;sync();
      status(workflowMessage(messages,'generating','Generating a private AI draft…',{request,profile,model:activeModel()}),'working');
      try{
        const response=await runRequest(request,{signal:controller?.signal,onSwitch:(why,next)=>status(`${why} Asking ${next}…`,'working')});
        request=response.request;
        const requestedMax=Number(options.maxDraftChars??50000),maxChars=Number.isInteger(requestedMax)&&requestedMax>=1000&&requestedMax<=200000?requestedMax:50000;
        if(response.reply.length>maxChars)throw new Error(workflowMessage(messages,'oversize',`Generated text exceeds the ${maxChars.toLocaleString()}-character draft limit.`,{response,request,profile}));
        const context={response,request,profile,startState,wanted,cut:response.cut};
        const draft=typeof options.createDraft==='function'?await options.createDraft(context):response.reply;
        const kept=typeof options.saveDraft==='function'?await options.saveDraft(draft,context):null,lost=kept?.stored===false,cut=response.cut?workflowMessage(messages,'cut','The answer stopped at the length limit, so its end is missing. Choose “Much detail” for more room, or ask for less, and generate again.'):'';
        status([cut||workflowMessage(messages,'generated','AI draft ready for human review.',{...context,draft}),lost?window.AI_LEARN_DRAFTS.notStored(kept):'',response.note].filter(Boolean).join(' '),lost||cut?'warning':'success');
        try{if(typeof options.onGenerated==='function')await options.onGenerated({...context,draft});}catch{}
        return true;
      }catch(error){
        if(error?.name==='AbortError')status(workflowMessage(messages,'cancelled','Generation cancelled. No draft was changed.'),'warning');
        else if(error?.calm)status(`${error.message} You can copy the request.`,'warning');
        else status(workflowMessage(messages,'generateFailed','Unable to generate: '+String(error?.message||error),{error,request,profile}),'error');
        return false;
      }finally{controller=null;running=false;sync();generationUi()?.keepKeyboard?.(options.mainButton?.()||runButton);}
    }

    function cancel(){if(controller)controller.abort();}

    /** Why the draft that is shown cannot leave the browser as it is, or nothing. */
    function refusal(){
      if(!currentDraft())return workflowMessage(messages,'publishMissingDraft','Generate or restore a draft before opening a pull request.');
      return options.drafts?.rows().find(row=>row.id===options.draftId?.())?.cut?'This draft is not sent: '+workflowMessage(messages,'cut','its end is missing.'):'';
    }

    async function publish(){
      if(publishing||running)return false;
      if(!publication?.box){status('Publication workflow is unavailable.','error');return false;}
      const draft=currentDraft(),{why,request:publicationRequest}=publication.box.ready();
      if(why){status(why,'warning');publication.box.tell(why);sync();return false;}
      if(!window.confirm(publication.box.question()))return false;
      publishing=true;sync();
      const pubStatus=publication.statusNode||null,pubLink=publication.linkNode||null,sentId=options.draftId?.();
      // The reader may look at another draft meanwhile; the answer belongs to the one that was sent.
      const shown=()=>options.draftId?.()===sentId;
      publication.box.tell(workflowMessage(messages,'publishing','Sending reviewed draft for repository validation…',{draft}));
      if(pubLink){pubLink.hidden=true;pubLink.replaceChildren();}
      try{
        const ui=generationUi();
        const receipt=await ui?.submitPublication?.(publicationRequest);
        if(!receipt)throw new Error('Publication transport is unavailable.');
        const answer=ui?.publicationReceiptMessage?.(receipt)||String(receipt.message||'Publication request completed.');
        if(options.drafts&&receipt.mode!=='stub')await options.drafts.update(sentId,{state:'sent',message:answer});
        if(shown())publication.box.show(draft,sentId);
        if(pubStatus&&shown())pubStatus.textContent=answer;
        if(pubLink&&shown())ui?.appendPublicationReceiptLink?.(pubLink,receipt);
        status(workflowMessage(messages,'published',receipt.mode==='stub'?'Publication validated in stub mode; no GitHub write occurred.':'Draft queued for repository validation and human review.',{draft,receipt}),'success');
        try{if(typeof options.onPublished==='function')await options.onPublished({draft,receipt});}catch{}
        return true;
      }catch(error){
        if(pubStatus&&shown())pubStatus.textContent=workflowMessage(messages,'publicationStatusFailed','Publication failed; this draft remains local. '+String(error?.message||error),{draft,error});
        status(workflowMessage(messages,'publishFailed','Unable to open publication review: '+String(error?.message||error),{draft,error}),'error');
        publication.box.askAgain();
        return false;
      }finally{publishing=false;sync();generationUi()?.keepKeyboard?.(publishButtons[0]);}
    }

    publication?.box?.onPlace(sync);
    sync();
    return{copyRequest,generate,cancel,publish,refusal,sync,request:()=>requestFor(readProfile()),isRunning:()=>running,isPublishing:()=>publishing};
  }

  function openModelPicker(button){try{const api=modelApi();return !!(api&&typeof api.openPicker==='function'&&api.openPicker(button));}catch{return false;}}
  window.AI_LEARN_TEXT_GENERATION_API={CHAT_CONTRACT,activeModel,chatEndpoint,canSend,followModel,extractReply,canonicalRequest,contextOf,runRequest,run,createWorkflow,openModelPicker};
  window.dispatchEvent(new CustomEvent('ai-learn-text-generation-api-ready'));
})();
