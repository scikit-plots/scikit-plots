/* Shared AI Learn text-generation runtime + lifecycle helpers. */
(() => {
  'use strict';
  const CHAT_CONTRACT='scikitplot-chat-v1';
  const modelApi=()=>window.AI_ASSISTANT_MODEL_API||null;
  const endpointApi=()=>window.AI_ASSISTANT_ENDPOINT_API||null;
  const generationUi=()=>window.AI_LEARN_GENERATION_UI||null;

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
    return{contract:CHAT_CONTRACT,model:String(input.model||''),user_message:String(input.user_message||'').slice(0,20000),context:{page_text:String(context.page_text||'').slice(0,32000),page_descriptor:String(context.page_descriptor||'AI Learn text generation').slice(0,1000)},max_tokens:maxTokens,stream:false};
  }
  async function runRequest(input,{signal,model:knownModel,onSwitch}={}){
    const endpoint=chatEndpoint(),request=canonicalRequest(input);
    if(!endpoint)throw new Error('The active Assistant profile has no chat endpoint.');
    if(!request.model)throw new Error('Select an Assistant model before generating.');
    const transport=generationUi()?.fetchJson,ask=generationUi()?.askModel;
    if(typeof transport!=='function'||typeof ask!=='function')throw new Error('Shared AI Learn runtime transport is unavailable.');
    const answer=await ask(request.model,name=>transport(endpoint,{method:'POST',headers:{'Content-Type':'application/json','Accept':'application/json'},body:JSON.stringify({...request,model:name}),signal},{label:'AI text generation',timeoutMs:120000,maxBytes:1024*1024}),onSwitch);
    const payload=answer.body;
    // From here on: the model that answered, not the one that was asked first.
    request.model=answer.model;
    const now=activeModel(),model=[knownModel,now].find(m=>m&&m.model===answer.model)||{model:answer.model,label:answer.model,effort:null};
    const reply=extractReply(payload),cut=wasCut(payload);
    if(!reply)throw new Error(cut?'The model used the whole length limit for thinking and wrote no text. Choose another model, less effort, or “Deep” for more room.':'The AI runtime returned no text.');
    return{reply,cut,payload,request,model,endpoint,note:answer.note};
  }
  async function run({userMessage,pageText,pageDescriptor,maxTokens=1400,signal,onSwitch}){
    const model=activeModel();
    return runRequest({contract:CHAT_CONTRACT,model:model.model,user_message:userMessage,context:{page_text:pageText,page_descriptor:pageDescriptor},max_tokens:maxTokens,stream:false},{signal,model,onSwitch});
  }

  // Paragraphs and lists of a plain text; the same rule as text_blocks() in _pages.py.
  const LIST_LINE=/^[ \t]{0,3}(?:[-*\u2022]|([1-9][0-9]{0,2})[.)])[ \t]+(\S.*)$/;
  function textBlocks(value){
    const blocks=[];
    for(const part of String(value||'').replace(/\r\n/g,'\n').split(/\n[ \t]*\n/)){
      let fresh=true;
      for(const line of part.split('\n')){
        if(!line.trim())continue;
        const item=LIST_LINE.exec(line),kind=!item?'text':item[1]?'numbers':'bullets',last=blocks[blocks.length-1];
        if(item&&last?.[0]===kind&&(kind==='bullets'||Number(item[1])===last[1]+last[2].length))last[2].push(item[2].trim());
        else if(item)blocks.push([kind,Number(item[1]||0),[item[2].trim()]]);
        else if(fresh||!last)blocks.push(['text',0,[line.trim()]]);
        else last[2][last[2].length-1]+='\n'+line.trim();
        fresh=false;
      }
    }
    return blocks;
  }
  /** Show a plain text; everything in it stays text. */
  function renderText(root,value){
    const element=(tag,text)=>{const node=document.createElement(tag);node.textContent=text;return node;};
    root.replaceChildren(...textBlocks(value).map(([kind,first,parts])=>{
      if(kind==='text')return element('p',parts[0]);
      const list=document.createElement(kind==='bullets'?'ul':'ol');if(first>1)list.start=first;
      list.append(...parts.map(part=>element('li',part)));return list;
    }));
  }
  /** The plain text of what is shown, with its lists. */
  function plainText(root){
    return [...(root?.children||[])].map(node=>/^[UO]L$/.test(node.tagName)
      ?[...node.children].map((item,index)=>(node.tagName==='UL'?'- ':`${(node.start||1)+index}. `)+item.textContent.trim()).join('\n')
      :node.tagName==='P'?node.textContent:'').filter(Boolean).join('\n\n').trim();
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
    const stage=value=>{if(value&&typeof options.stage==='function')options.stage(value);};
    const currentDraft=()=>typeof options.getDraft==='function'?options.getDraft():null;
    const readProfile=()=>typeof options.readProfile==='function'?options.readProfile():{};
    const validateProfile=profile=>generationUi()?.validateLensProfile?.(profile)||'';

    function sync(){
      const draft=currentDraft();
      if(runButton)runButton.disabled=running||publishing;
      if(cancelButton)cancelButton.hidden=!(running&&controller);
      const unavailable=!draft;
      for(const button of publishButtons)button.disabled=running||publishing||unavailable;
      try{if(typeof options.onSync==='function')options.onSync({running,publishing,draft});}catch{}
    }

    function requestFor(profile,startState){
      const request=typeof options.buildRequest==='function'?options.buildRequest(profile,startState):null;
      if(!request||typeof request!=='object')throw new Error('Generation request is unavailable.');
      return canonicalRequest(request);
    }

    async function copyRequest(){
      const profile=readProfile(),profileError=validateProfile(profile);
      if(profileError){status(profileError,'warning');return false;}
      let request;
      try{request=requestFor(profile);}catch(error){status(String(error?.message||error),'error');return false;}
      if(options.requireModel!==false&&!request.model){status(workflowMessage(messages,'copyModelMissing','Select an Assistant model before copying the generation request.'),'warning');return false;}
      try{await navigator.clipboard.writeText(JSON.stringify(request,null,2));status(workflowMessage(messages,'copySuccess','Generation request copied. No network request was sent.'),'success');return true;}
      catch{status(workflowMessage(messages,'copyFailure','Clipboard is unavailable. The draft settings remain editable.'),'warning');return false;}
    }

    // options.drafts: the store of this place, options.again: asks before the same request is sent again,
    // options.draftId: the entry that is shown.
    async function generate(another=false){
      if(running||publishing)return false;
      const profile=readProfile(),profileError=validateProfile(profile);
      if(profileError){status(profileError,'warning');return false;}
      let request,startState;
      try{
        startState=typeof options.captureRunState==='function'?options.captureRunState({profile}):undefined;
        request=requestFor(profile,startState);
      }catch(error){status(String(error?.message||error),'error');return false;}
      if(options.requireModel!==false&&!request.model){status(workflowMessage(messages,'generateModelMissing','Select an Assistant model before generating.'),'warning');return false;}
      const wanted=JSON.stringify(request);
      if(options.drafts){
        await options.drafts.ready;if(running||publishing)return false;
        const same=another?null:options.drafts.same(wanted);
        if(same){status('You already made this with the same settings.','warning');options.again?.ask(same);return false;}
        options.again?.hide();
      }
      if(typeof runRequest!=='function'){status(workflowMessage(messages,'runtimeUnavailable','AI generation runtime helpers are unavailable on this page.'),'warning');return false;}
      controller=typeof AbortController==='function'?new AbortController():null;
      running=true;sync();stage(options.generatingStage||'draft');
      status(workflowMessage(messages,'generating','Generating a private AI draft…',{request,profile,model:activeModel()}),'working');
      try{
        const response=await runRequest(request,{signal:controller?.signal,onSwitch:(why,next)=>status(`${why} Asking ${next}…`,'working')});
        request=response.request;
        const requestedMax=Number(options.maxDraftChars??50000),maxChars=Number.isInteger(requestedMax)&&requestedMax>=1000&&requestedMax<=200000?requestedMax:50000;
        if(response.reply.length>maxChars)throw new Error(workflowMessage(messages,'oversize',`Generated text exceeds the ${maxChars.toLocaleString()}-character draft limit.`,{response,request,profile}));
        const context={response,request,profile,startState,wanted,cut:response.cut};
        const draft=typeof options.createDraft==='function'?await options.createDraft(context):response.reply;
        const kept=typeof options.saveDraft==='function'?await options.saveDraft(draft,context):null,lost=kept?.stored===false,cut=response.cut?workflowMessage(messages,'cut','The answer stopped at the length limit, so its end is missing. Choose “Deep” for more room, or ask for less, and generate again.'):'';
        stage(options.generatedStage||'review');
        status([cut||workflowMessage(messages,'generated','AI draft ready for human review.',{...context,draft}),lost?window.AI_LEARN_DRAFTS.notStored(kept):'',response.note].filter(Boolean).join(' '),lost||cut?'warning':'success');
        try{if(typeof options.onGenerated==='function')await options.onGenerated({...context,draft});}catch{}
        return true;
      }catch(error){
        if(error?.name==='AbortError')status(workflowMessage(messages,'cancelled','Generation cancelled. No draft was changed.'),'warning');
        else status(workflowMessage(messages,'generateFailed','Unable to generate: '+String(error?.message||error),{error,request,profile}),'error');
        return false;
      }finally{controller=null;running=false;sync();}
    }

    function cancel(){if(controller)controller.abort();}

    async function publish(){
      if(publishing||running)return false;
      const draft=currentDraft();
      if(!draft){status(workflowMessage(messages,'publishMissingDraft','Generate or restore a draft before opening a pull request.'),'warning');sync();return false;}
      if(options.drafts?.rows().find(row=>row.id===options.draftId?.())?.cut){status('This draft is not sent: '+workflowMessage(messages,'cut','its end is missing.'),'warning');return false;}
      if(!publication||typeof publication.buildRequest!=='function'){status('Publication workflow is unavailable.','error');return false;}
      const confirmation=workflowMessage(messages,'publishConfirm','Send this reviewed draft to the configured publication service for a JSON-only pull request?',{draft});
      if(confirmation&&!window.confirm(confirmation))return false;
      publishing=true;sync();
      const pubStatus=publication.statusNode||null,pubLink=publication.linkNode||null,sentId=options.draftId?.();
      // The reader may look at another draft meanwhile; the answer belongs to the one that was sent.
      const shown=()=>options.draftId?.()===sentId;
      if(pubStatus)pubStatus.textContent=workflowMessage(messages,'publishing','Sending reviewed draft for repository validation…',{draft});
      if(pubLink){pubLink.hidden=true;pubLink.replaceChildren();}
      try{
        const ui=generationUi(),contributor=ui?.publicationContributor?.(options.root)||{display_name:'Anonymous'};
        const publicationRequest=publication.buildRequest(draft,contributor);
        const receipt=await ui?.submitPublication?.(publicationRequest);
        if(!receipt)throw new Error('Publication transport is unavailable.');
        const answer=ui?.publicationReceiptMessage?.(receipt)||String(receipt.message||'Publication request completed.');
        if(options.drafts&&receipt.mode!=='stub')await options.drafts.update(sentId,{state:'sent',message:answer});
        if(pubStatus&&shown())pubStatus.textContent=answer;
        if(pubLink&&shown())ui?.appendPublicationReceiptLink?.(pubLink,receipt);
        stage(options.publishedStage||'handoff');
        status(workflowMessage(messages,'published',receipt.mode==='stub'?'Publication validated in stub mode; no GitHub write occurred.':'Draft queued for repository validation and human review.',{draft,receipt}),'success');
        try{if(typeof options.onPublished==='function')await options.onPublished({draft,receipt});}catch{}
        return true;
      }catch(error){
        if(pubStatus&&shown())pubStatus.textContent=workflowMessage(messages,'publicationStatusFailed','Publication failed; this draft remains local. '+String(error?.message||error),{draft,error});
        status(workflowMessage(messages,'publishFailed','Unable to open publication review: '+String(error?.message||error),{draft,error}),'error');
        return false;
      }finally{publishing=false;sync();}
    }

    sync();
    return{copyRequest,generate,cancel,publish,sync,request:()=>requestFor(readProfile()),isRunning:()=>running,isPublishing:()=>publishing};
  }

  function openModelPicker(button){try{const api=modelApi();return !!(api&&typeof api.openPicker==='function'&&api.openPicker(button));}catch{return false;}}
  window.AI_LEARN_TEXT_GENERATION_API={CHAT_CONTRACT,activeModel,chatEndpoint,extractReply,canonicalRequest,runRequest,run,createWorkflow,openModelPicker,textBlocks,renderText,plainText};
  window.dispatchEvent(new CustomEvent('ai-learn-text-generation-api-ready'));
})();
