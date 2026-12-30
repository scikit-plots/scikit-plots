/* What a form is about: topics, sources, a web address, or a text of the reader.
 *
 * An entry can be about many things (`composable`), a medium about one (`exclusive`): the one that was chosen or typed last.
 * A mark in a list is always what it is about. Words that wait stay in their field, which says so and has a button to use them.
 * Looking into another tab chooses nothing.
 */
(() => {
  'use strict';
  const TYPES=['topic','source','url','prompt'];
  const one=(root,selector)=>root?.querySelector?.(selector)||null;
  const all=(root,selector)=>root?.querySelectorAll?[...root.querySelectorAll(selector)]:[];
  const clean=value=>String(value||'').trim();
  const words=value=>[...new Set((Array.isArray(value)?value.join(' '):String(value||'')).split(/[\s,]+/).filter(kind=>TYPES.includes(kind)))];
  const LABEL={topic:'Topic',source:'Source',url:'Web address',prompt:'Your text'};
  const NOTE={ready:'Chosen',required:'Still empty',invalid:'This address does not work here. Use a public one that begins with https',needed:'One of these is needed',optional:'Optional'};

  /**
   * Decide each context tab's state and whether the context is ready.
   *
   * Pure: the same input always gives the same output, so the tabs, the
   * summary and a studio's own check can all ask it.
   *
   * @param {object} input
   *   ``policy`` ('composable' or 'exclusive'), ``active`` (what an
   *   exclusive form is about, or ''), ``counts`` ({topic, source, url, prompt}: items filled in),
   *   ``urlValid`` (the URL passes the public HTTPS rule), ``required``
   *   (types each needed on their own), ``oneOf`` (types of which one is
   *   needed) and ``alsoFilled`` (a field outside the picker, the wish of
   *   the reader, is enough on its own).
   * @returns {{states: object, ready: boolean, missing: string[], groupSatisfied: boolean}}
   *   ``states`` maps each type to 'ready', 'required', 'invalid',
   *   'needed' or 'optional'. With the exclusive policy only the type that
   *   the form is about counts, and the others are 'optional'.
   */
  function readiness(input){
    const policy=input?.policy==='composable'?'composable':'exclusive';
    const active=TYPES.includes(input?.active)?input.active:policy==='exclusive'?'':'topic';
    const counts=input?.counts||{};
    const n=kind=>Number(counts[kind])||0;
    const invalidUrl=n('url')>0&&!input?.urlValid;
    const filled=kind=>n(kind)>0&&!(kind==='url'&&invalidUrl);
    const scope=policy==='exclusive'?[active]:TYPES;
    const required=new Set(policy==='exclusive'?(active?[active]:[]):words(input?.required));
    const oneOf=policy==='exclusive'?[]:words(input?.oneOf);
    const groupSatisfied=policy==='exclusive'?Boolean(active||input?.alsoFilled):!oneOf.length||Boolean(input?.alsoFilled)||oneOf.some(filled);
    const states={};
    for(const kind of TYPES){
      if(!scope.includes(kind))states[kind]='optional';
      else if(kind==='url'&&invalidUrl)states[kind]='invalid';
      else if(filled(kind))states[kind]='ready';
      else if(required.has(kind))states[kind]='required';
      else if(oneOf.includes(kind)&&!groupSatisfied)states[kind]='needed';
      else states[kind]='optional';
    }
    const missing=TYPES.filter(kind=>states[kind]==='required'||states[kind]==='invalid');
    return {states,ready:!missing.length&&groupSatisfied,missing,groupSatisfied};
  }

  function bind(root){
    if(!root||root._aiLearnContext)return root?._aiLearnContext||null;
    const policy=root.dataset.generationContextPolicy==='composable'?'composable':'exclusive',single=policy==='exclusive';
    // `view` is the tab that is open. `used` is what an exclusive form is about, and `last` what was chosen last.
    let view=TYPES.includes(root.dataset.generationContextDefault)?root.dataset.generationContextDefault:'topic',used='',last=null;
    const tabs=all(root,'[data-generation-context-tab]');
    const panels=all(root,'[data-generation-context-panel]');
    const urlInput=one(root,'[data-generation-context-url]');
    const promptInput=one(root,'[data-generation-context-prompt]');
    const requiredKinds=words(root.dataset.generationContextRequired);
    const oneOfKinds=words(root.dataset.generationContextOneOf);
    const scopeForm=root.closest?.('form')||document;
    const alsoInputs=root.dataset.generationContextAlso?all(scopeForm,root.dataset.generationContextAlso):[];
    // A source can be evidence for one part of a record: "Add evidence" on its page brings that. `part` says which, and the row
    // of a source shows it with a tick. Every other form of an entry only keeps it.
    const partRow=one(root,'[data-context-part]'),partTick=one(partRow,'input');
    let part=null,titles=new Map();
    const validUrl=raw=>Boolean(window.AI_LEARN_GENERATION_UI?.cleanPublicReferenceUrl?.(raw));

    function records(kind){return all(root,`[data-generation-context-record][data-context-kind="${kind}"]`);}
    function selectedIds(kind){return records(kind).filter(node=>node.checked).map(node=>node.value).filter(Boolean);}
    function value(kind){return kind==='url'?clean(urlInput?.value):kind==='prompt'?clean(promptInput?.value):selectedIds(kind)[0]||'';}
    function count(kind){if(kind==='topic'||kind==='source')return selectedIds(kind).length;return value(kind)?1:0;}
    function total(){return TYPES.reduce((sum,kind)=>sum+count(kind),0);}

    function setActive(kind,{focus=false}={}){
      if(!TYPES.includes(kind))return;
      view=kind;
      tabs.forEach(tab=>{const on=tab.dataset.generationContextTab===kind;tab.setAttribute('aria-selected',on?'true':'false');tab.tabIndex=on?0:-1;});
      panels.forEach(panel=>{panel.hidden=panel.dataset.generationContextPanel!==kind;});
      none();
      if(focus)tabs.find(tab=>tab.dataset.generationContextTab===kind)?.focus();
      render();
    }
    function changed(){render();root.dispatchEvent(new CustomEvent('ai-learn-context-change',{bubbles:true,detail:snapshot()}));}
    /** A form of one thing is about this from now on, or about nothing when there is nothing in it. */
    function use(kind){
      used=count(kind)?kind:'';
      for(const other of ['topic','source'])if(other!==used)records(other).forEach(node=>{node.checked=false;});
      none();
    }
    /** As long as no topic and no source is chosen, the row for nothing is marked in the list that is open. */
    function none(){
      if(selectedIds('topic').length||selectedIds('source').length)return;
      all(root,'[data-generation-context-none] input').forEach(node=>{node.checked=node.dataset.contextKind===(view==='source'?'source':'topic');});
    }

    /** Where a source belongs, or null: {subject_id, section_id, title}. */
    function belongs(){return part&&partRow&&partTick.checked?{...part,title:titles.get(part.subject_id)}:null;}
    function setPart(next){
      const subject=String(next?.subject_id||''),section=String(next?.section_id||''),known=!partRow||titles.has(subject);
      part=subject&&known&&/^[a-z0-9-]{0,64}$/.test(section)?{subject_id:subject,section_id:section}:null;
      if(!partRow)return;
      partTick.checked=partRow.toggleAttribute('hidden',!part)===false;
      one(partRow,'[data-context-part-said]').textContent=part?`Evidence for ${titles.get(subject)}${section?` · section ${section}`:''}`:'';
    }
    /** What it is about, in the words of the page: titles, an address, the beginning of a text. A source does not belong to its own address and text. */
    function chosen(){
      const names=kind=>records(kind).filter(node=>node.checked&&node.value).map(node=>clean(one(node.closest('label'),'strong')?.textContent));
      const said={topic:()=>names('topic'),source:()=>names('source'),url:()=>[value('url')],prompt:()=>{const text=value('prompt').replace(/\s+/g,' ');return [text.length>60?`${text.slice(0,60).trimEnd()}…`:text];}};
      const place=belongs(),things=(policy==='exclusive'?[used]:partRow?['topic','source']:TYPES).filter(kind=>kind&&count(kind)).flatMap(kind=>said[kind]()).filter(Boolean);
      return place?[`${place.title}${place.section_id?` · section ${place.section_id}`:''}`,...things.filter(title=>title!==place.title)]:things;
    }
    function state(){
      return readiness({policy,active:policy==='exclusive'?used:view,counts:{topic:count('topic'),source:count('source'),url:count('url'),prompt:count('prompt')},
        urlValid:validUrl(urlInput?.value),required:requiredKinds,oneOf:oneOfKinds,alsoFilled:alsoInputs.some(input=>clean(input.value))});
    }
    function render(){
      const now=state();
      for(const kind of TYPES){
        const tabState=now.states[kind],n=count(kind);
        const tab=tabs.find(node=>node.dataset.generationContextTab===kind);
        if(tab){
          if(tabState==='optional')delete tab.dataset.contextState;else tab.dataset.contextState=tabState;
          tab.title=tabState==='optional'?'':`${LABEL[kind]}: ${NOTE[tabState]}`;
        }
        const panel=panels.find(node=>node.dataset.generationContextPanel===kind);
        if(panel){if(tabState==='optional')delete panel.dataset.contextState;else panel.dataset.contextState=tabState;}
        const note=one(root,`[data-generation-context-tab-state="${kind}"]`);
        if(note)note.textContent=tabState==='optional'?'':`, ${NOTE[tabState]}`;
        const badge=one(root,`[data-generation-context-tab-count="${kind}"]`);
        if(badge){
          const show=tabState==='ready'||tabState==='required'||tabState==='invalid';
          badge.hidden=!show;
          if(show)badge.textContent=tabState==='ready'?(kind==='url'||kind==='prompt'?'✓':String(n)):'!';
          badge.setAttribute('aria-hidden','true');
        }
        const idle=one(root,`[data-generation-context-idle="${kind}"]`);
        if(idle)idle.hidden=!n||used===kind;
      }
      if(urlInput){if(now.states.url==='invalid')urlInput.setAttribute('aria-invalid','true');else urlInput.removeAttribute('aria-invalid');}
      root.dataset.contextReady=now.ready?'true':'false';
      const n=policy==='composable'?total():count(used);
      root.dataset.contextActive=policy==='exclusive'?used:view;
      root.dataset.contextCount=String(n);
    }

    function snapshot(){
      return {policy,active:policy==='exclusive'?used:view,topic_ids:selectedIds('topic'),source_ids:selectedIds('source'),url:clean(urlInput?.value),prompt:clean(promptInput?.value),...(part&&(!partRow||partTick.checked)?{part}:{}),...(last&&selectedIds(last.kind).includes(last.id)?{last}:{})};
    }
    function restore(state){
      if(!state||typeof state!=='object')return;
      const topicIds=new Set(Array.isArray(state.topic_ids)?state.topic_ids:state.topic_id?[state.topic_id]:[]);
      const sourceIds=new Set(Array.isArray(state.source_ids)?state.source_ids:state.source_id?[state.source_id]:[]);
      records('topic').forEach(node=>node.checked=topicIds.has(node.value));
      records('source').forEach(node=>node.checked=sourceIds.has(node.value));
      setPart(state.part);
      last=state.last&&typeof state.last==='object'?{kind:String(state.last.kind||''),id:String(state.last.id||'')}:null;
      if(urlInput&&typeof state.url==='string')urlInput.value=state.url;
      else if(urlInput&&typeof state.source_url==='string')urlInput.value=state.source_url;
      if(promptInput&&typeof state.prompt==='string')promptInput.value=state.prompt;
      else if(promptInput&&typeof state.free_prompt==='string')promptInput.value=state.free_prompt;
      const kind=[state.active,state.mode].find(name=>TYPES.includes(name))||'';
      // A form that was saved with more things keeps the one that it was about.
      if(single)use(kind);
      setActive(tabs.some(tab=>tab.dataset.generationContextTab===kind)?kind:'topic');
    }
    function applyQuery(params){
      if(!params)return;
      // The address of a form gives a kind and a record of this site.
      const mode=params.get('mode'),id=params.get('id')||params.get('subject')||'';
      if(!id||!(mode==='topic'||mode==='source'||(!mode&&policy==='composable')))return false;
      const kind=(mode?[mode]:['topic','source']).find(name=>records(name).some(node=>node.value===id));
      if(!mode&&partRow)setPart({subject_id:id,section_id:params.get('section')});
      if(!kind){if(part&&partRow)changed();return Boolean(part&&partRow);}
      return selectId(kind,id);
    }
    function singleId(kind){return selectedIds(kind)[0]||'';}
    function selectId(kind,id){
      const node=records(kind).find(item=>item.value===String(id||''));if(!node)return false;
      node.checked=true;last={kind,id:node.value};if(single)use(kind);setActive(kind);changed();return true;
    }

    tabs.forEach(tab=>{
      tab.addEventListener('click',()=>setActive(tab.dataset.generationContextTab,{focus:false}));
      tab.addEventListener('keydown',event=>{
        const index=tabs.indexOf(tab);let next=-1;
        if(event.key==='ArrowRight'||event.key==='ArrowDown')next=(index+1)%tabs.length;
        if(event.key==='ArrowLeft'||event.key==='ArrowUp')next=(index-1+tabs.length)%tabs.length;
        if(next>=0){event.preventDefault();setActive(tabs[next].dataset.generationContextTab,{focus:true});}
      });
    });
    all(root,'[data-generation-context-list] input').forEach(input=>input.addEventListener('change',()=>{
      const kind=input.dataset.contextKind;
      if(input.checked&&input.value)last={kind,id:input.value};
      // A source that is not about this record any more is no evidence for a part of it.
      if(!input.checked&&part?.subject_id===input.value){if(partRow)partTick.checked=false;else part=null;}
      if(single)use(input.value?kind:'');
      changed();
    }));
    for(const [kind,input] of [['url',urlInput],['prompt',promptInput]]){
      // Whoever writes in a field uses it. Words that are not used can go without a change of what the form is about.
      input?.addEventListener('input',()=>{if(single&&(count(kind)||used===kind))use(kind);changed();});
      one(root,`[data-generation-context-idle="${kind}"] button`)?.addEventListener('click',()=>{input.focus();use(kind);changed();});
    }
    partTick?.addEventListener('change',changed);
    alsoInputs.forEach(input=>input.addEventListener('input',render));
    all(root,'[data-generation-context-filter]').forEach(filter=>filter.addEventListener('input',()=>{
      const kind=filter.dataset.generationContextFilter,q=clean(filter.value).toLowerCase();let visible=0;
      all(root,`[data-generation-context-row][data-context-kind="${kind}"]`).forEach(row=>{row.hidden=!!q&&!String(row.dataset.search||'').includes(q);if(!row.hidden)visible++;});
      const empty=one(root,`[data-generation-context-empty="${kind}"]`);if(empty)empty.hidden=visible!==0;
    }));

    /** The records that a source can be evidence for: rows of {id, title}. */
    function subjects(rows){titles=new Map(rows.map(row=>[String(row.id),clean(row.title)]));}
    const api={policy,belongs,subjects,activeType:()=>policy==='exclusive'?used:view,setActive,selectedIds,singleId,selectId,chosen,url:()=>clean(urlInput?.value),prompt:()=>clean(promptInput?.value),snapshot,restore,applyQuery,render,readiness:state};
    root._aiLearnContext=api;setActive(view);return api;
  }
  function get(root){const picker=root?.matches?.('[data-generation-context-picker]')?root:one(root,'[data-generation-context-picker]');return picker?bind(picker):null;}
  all(document,'[data-generation-context-picker]').forEach(bind);
  window.AI_LEARN_CONTEXT_API={get,bind,readiness};
})();
