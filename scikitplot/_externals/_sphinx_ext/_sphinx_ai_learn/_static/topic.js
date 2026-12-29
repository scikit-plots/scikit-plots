/* AI Learn detail pages: reading, discovery, libraries, media viewing and page-level actions. */
(() => {
  'use strict';
  const one = (root, selector) => root?.querySelector?.(selector) || null;
  const all = (root, selector) => root?.querySelectorAll ? [...root.querySelectorAll(selector)] : [];
  const text = (tag, value) => { const el = document.createElement(tag); el.textContent = value; return el; };
  // A link target taken from page data is a navigation only if it resolves to
  // http(s). Anything else - javascript:, data:, vbscript:, an unparsable
  // value - returns '' and the caller renders the label without a link.
  const safeHref = value => {
    if (typeof value !== 'string' || !value) return '';
    try {
      const url = new URL(value, document.baseURI);
      return url.protocol === 'https:' || url.protocol === 'http:' ? url.href : '';
    } catch { return ''; }
  };
  const safeLink = (label, target) => { const a = text('a', label), href = safeHref(target); if (href) a.href = href; return a; };
  const download = (value, name, type='application/json') => {
    const blob = new Blob([typeof value === 'string' ? value : JSON.stringify(value, null, 2)], {type});
    const url = URL.createObjectURL(blob), a = document.createElement('a');
    a.href=url; a.download=name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  /** The place that the address of the page names, or null. */
  const aimed = () => { try { return document.getElementById(decodeURIComponent(location.hash.slice(1))); } catch { return null; } };
  /** Open what is closed around a place, and go there. */
  const reveal = target => {
    const next = target.nextElementSibling;
    let closed = target.closest('details') || (next?.matches('details') ? next : null);
    while (closed) { closed.open = true; closed = closed.parentElement.closest('details'); }
    target.scrollIntoView();
  };
  const rstEscape = value => value.replace(/[\\`*_<>|]/g, '\\$&');
  const heading = (title, mark) => { const value=rstEscape(title); return value+'\n'+mark.repeat(value.length)+'\n\n'; };
  const sha = async value => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(value)))].map(b=>b.toString(16).padStart(2,'0')).join('');
  all(document, '[data-enhanced]').forEach(el => el.hidden=false);

  // A browser can refuse to store, or be full. Then a choice is gone on the next page, and nothing says that it was kept.
  const NOT_KEPT='This browser does not store settings, so the choice was not kept.';
  /** Who shows something that is stored: the beginning of its name, and how to show it again. */
  const followers=[];
  const follow=(begins,show)=>{ followers.push({begins,show}); };
  /** Tell them that a value has changed. Without a name another tab has cleared everything. */
  const tell=name=>{ for (const {begins,show} of followers) if (name===null||name.startsWith(begins)) show(); };
  window.addEventListener('storage',event=>tell(event.key));
  const write=(name,value)=>{ try { if (value===null) localStorage.removeItem(name); else localStorage.setItem(name,value); return localStorage.getItem(name)===value; } catch { return false; } };
  /**
   * Store a value, or take it away with null. True only when it is so afterwards; then everything on this page that shows it is told.
   * `note` ({name,value}) stands beside it. When only the note finds no room, none stays: an older one would tell a wrong day.
   */
  const keep=(name,value,note)=>{ const kept=write(name,value); if (kept) { if (note&&!write(note.name,note.value)) write(note.name,null); tell(name); } return kept; };
  /** What is stored under a name as JSON, or {} when it is none. */
  const unpack=name=>{ try { return Object(JSON.parse(localStorage.getItem(name))); } catch { return {}; } };
  /** Whether it can be known what is stored. A browser that is full still tells. */
  const readable=()=>{ try { localStorage.getItem(''); return true; } catch { return false; } };
  /**
   * The marks of a reader on one site: what is a bookmark (`bookmark`, `answer`) and how far it was read (`reading`).
   * Whoever shows a mark reads, keeps and follows it here, so it is right after a press, in another tab, and after going back.
   * A bookmark of a record and a reading status have a note beside them: when it was set, and the title of the record then. The mark
   * itself is one word, so an older page at the same address still finds it.
   */
  const marksOf=site=>{
    const prefix='learn-user:v1:'+site+':', name=(type,id)=>prefix+type+':'+id, noteName=(type,id)=>name('about-'+type,id);
    return {
      prefix,name,
      about:(type,id)=>unpack(noteName(type,id)),
      /** The note for a mark that is set now, or none (null) for one that is taken away: `title` is empty then. */
      note:(type,id,title,at=new Date())=>({name:noteName(type,id),value:title?JSON.stringify({at:at||undefined,title}):null}),
      read:(type,id)=>{ try { return localStorage.getItem(name(type,id)); } catch { return null; } },
      keep:(type,id,value,note)=>keep(name(type,id),value,note),
      follow:(type,id,show)=>follow(name(type,id),show)
    };
  };
  window.AI_LEARN_MARKS={open:marksOf};
  /** A place for words below an element. It is there from the beginning, so that a screen reader reads out what comes into it. */
  const below=node=>{
    const said=text('p',''); said.className='learn-said'; said.setAttribute('role','status'); node.after(said);
    return sayIn(said);
  };
  const sayIn=said=>(words,problem=false)=>{ said.textContent=words; said.classList.toggle('learn-problem',problem); if (problem) said.scrollIntoView?.({block:'nearest'}); };

  // Reusable Topic Prompts and Skills share one bounded preference mechanism.
  // Preferences are browser-local presentation state; they never mutate canonical JSON.
  function installInteractionVisibility({toggleAttr,controlsAttr,storagePrefix,where='on topic pages'}) {
    const selector='['+toggleAttr+']', inputs=all(document,selector), sites=new Map();
    for (const input of inputs) {
      const host=input.closest('['+controlsAttr+']');
      if (!host) continue;
      const site=host.dataset.site || 'default';
      if (!sites.has(site)) sites.set(site, []);
      sites.get(site).push(input);
    }
    const key=site=>storagePrefix+site;
    function defaults(rows) {
      return Object.fromEntries(rows.map(input=>[input.getAttribute(toggleAttr),input.dataset.default==='true']));
    }
    /** Every choice that is stored, also those that this page does not show. */
    function stored(site) {
      try {
        const raw=localStorage.getItem(key(site)), parsed=raw&&raw.length<=10000?JSON.parse(raw):null;
        if (parsed && typeof parsed==='object' && !Array.isArray(parsed)) return Object.fromEntries(Object.entries(parsed).filter(([,on])=>typeof on==='boolean'));
      } catch {}
      return {};
    }
    function read(site,rows) {
      const state=defaults(rows), choices=stored(site);
      for (const id of Object.keys(state)) if (typeof choices[id]==='boolean') state[id]=choices[id];
      return state;
    }
    /** Show the choices. A part of the page that a link opened stays open when its own switch did not change. */
    function apply(site,state,before={}) {
      const rows=sites.get(site)||[];
      for (const input of rows) input.checked=state[input.getAttribute(toggleAttr)]!==false;
      all(document,'[data-learn-page]').filter(page=>page.dataset.site===site).forEach(page=>{
        for (const [id,enabled] of Object.entries(state)) {
          if (enabled===before[id]) continue;
          // The part of the page and its line in the contents. Until now the server's choice stood there.
          const parts=[all(page,'.learn-section').find(item=>item.dataset.section===id)?.closest('section')];
          for (const link of all(document,'[data-toc-section]')) if (link.dataset.tocSection===id) parts.push(link.closest('li'));
          for (const part of parts) if (part) { part.classList.remove('learn-off'); part.hidden=!enabled; }
        }
      });
    }
    for (const [site,rows] of sites) {
      const state=read(site,rows), lines=new Map(); apply(site,state);
      /** Show what the next page will find. What was said about a switch goes when the switch has changed. */
      const refresh=()=>{
        const before={...state}; Object.assign(state,read(site,rows)); apply(site,state,before);
        for (const [input,say] of lines) { const id=input.getAttribute(toggleAttr); if (state[id]!==before[id]) say(''); }
      };
      follow(key(site),refresh);
      for (const input of rows) {
        const say=below(input.closest('.learn-switch').parentElement); lines.set(input,say);
        input.addEventListener('change',()=>{
          const id=input.getAttribute(toggleAttr), wanted=input.checked;
          keep(key(site),JSON.stringify({...stored(site),...read(site,rows),[id]:wanted}));
          refresh();
          if(state[id]===wanted)say('\u201c'+input.dataset.title+'\u201d is '+(wanted?'shown':'hidden')+' '+where+'.');
          else say(NOT_KEPT,true);
        });
      }
    }
  }
  installInteractionVisibility({
    toggleAttr:'data-prompt-toggle',controlsAttr:'data-prompt-controls',storagePrefix:'learn-prompts:v1:'
  });
  installInteractionVisibility({
    toggleAttr:'data-skill-toggle',controlsAttr:'data-skill-controls',storagePrefix:'learn-skills:v1:'
  });
  installInteractionVisibility({
    toggleAttr:'data-media-toggle',controlsAttr:'data-media-controls',storagePrefix:'learn-media:v1:',where:'on the pages of this site'
  });

  all(document, '[data-learn-page]').forEach(page => {
    try {
    const dataNode=one(page,'.learn-page-data');
    if (!dataNode) return;
    let data;
    try { data=JSON.parse(dataNode.textContent); } catch { return; }
    const subject=data.subject, message=one(page,'.learn-message');
    const announce=value=>{message.textContent=value;};
    // Legacy revision-scoped keys remain readable only for bookmark/reading migration.
    // Section bodies are now owned by the provenance-aware AI draft controller.
    const prefix='learn-page:v1:'+data.site_id+':'+subject.id+':'+data.revision+':';
    const bookmark=one(page,'[data-bookmark]'), reading=one(page,'[data-reading]');
    const marks=marksOf(data.site_id);
    function migratePreference(stableKey, legacyKey) {
      try {
        if(localStorage.getItem(stableKey)!==null)return;
        const legacy=localStorage.getItem(legacyKey);
        if(legacy!==null)localStorage.setItem(stableKey,legacy);
      } catch {}
    }
    migratePreference(marks.name('bookmark',subject.id),prefix+'bookmark');
    migratePreference(marks.name('reading',subject.id),prefix+'reading');
    const belowRow=control=>below(control.closest('[data-page-tools]').lastElementChild);
    if(bookmark){
      const say=belowRow(bookmark), saved=()=>marks.read('bookmark',subject.id)==='true';
      const show=()=>{const on=saved();bookmark.setAttribute('aria-pressed',String(on));bookmark.textContent=on?'Bookmarked':'Bookmark';say('');};
      marks.follow('bookmark',subject.id,show);show();
      bookmark.addEventListener('click',()=>{const on=!saved();if(!marks.keep('bookmark',subject.id,String(on),marks.note('bookmark',subject.id,on?subject.title:'')))say(NOT_KEPT,true);});
    }
    if(reading){
      const say=belowRow(reading), known=[...reading.options].map(option=>option.value);
      const show=()=>{const status=marks.read('reading',subject.id);reading.value=known.includes(status)?status:known[0];say('');};
      marks.follow('reading',subject.id,show);show();
      reading.addEventListener('change',()=>{if(!marks.keep('reading',subject.id,reading.value,marks.note('reading',subject.id,reading.value===known[0]?'':subject.title))){show();say(NOT_KEPT,true);}});
    }
    one(page,'[data-copy-url]')?.addEventListener('click',async()=>{try{await navigator.clipboard.writeText(location.href);announce('Page URL copied.');}catch{announce('Copy the URL from your browser address bar.');}});
    let letGo=()=>{};
    /** The buttons and lines of the sections above appear a moment later. The place stays where it is until the reader does something. */
    function hold(target) {
      letGo();
      if (!window.ResizeObserver) return;
      const size=new ResizeObserver(()=>target.scrollIntoView()), acts=['wheel','touchstart','pointerdown','keydown'], how={capture:true,passive:true};
      const end=setTimeout(()=>letGo(),3000);
      letGo=()=>{ size.disconnect(); clearTimeout(end); for (const act of acts) window.removeEventListener(act,letGo,how); letGo=()=>{}; };
      for (const act of acts) window.addEventListener(act,letGo,how);
      size.observe(page);
    }
    /** A link to a part of the page shows it, also when it is closed, hidden or switched off. */
    function revealHash() {
      const target=aimed(), place=target?.closest('section');
      if (!target || !page.contains(target)) return;
      if (place) place.hidden=false;
      one(place,':scope > .learn-section [data-collapse][aria-expanded="false"]')?.click();
      reveal(target);
      hold(target);
    }
    window.addEventListener('hashchange',revealHash);revealHash();
    } catch (error) {
      console.error('AI Learn: detail-page interaction initialization failed.', error);
      const message=one(page,'.learn-message');
      if(message)message.textContent='Some interactive controls could not initialize. Reload this page and check the browser console.';
    }
  });
  // A page with all versions of a text: a link to one of them opens it.
  all(document,'.learn-versions').forEach(list=>{
    const open=()=>{const target=aimed();if(target&&list.contains(target))reveal(target);};
    window.addEventListener('hashchange',open);open();
  });
  // Browser-local Bookmarks and Collections pages. These share stable keys
  // with topic-page controls and migrate the previous revision-scoped keys.
  all(document,'[data-user-library]').forEach(library=>{
    const dataNode=one(library,'.learn-user-library-data');
    let data; try {data=JSON.parse(dataNode.textContent);} catch {return;}
    const marks=marksOf(data.site_id), {prefix,name:key}=marks;
    // The count is written after every change. So what a press changed has a place of its own, or nobody could read it.
    const status=one(library,'[data-library-status]'), said=sayIn(one(library,'[data-library-said]')), undo=one(library,'[data-library-undo]');
    const readingValues=['Unread','Want to Read','Currently Reading','Completed'];
    const grid=one(library,'.learn-library-grid');
    const more=data.mode==='collections'?null:window.SK_SHOW_MORE({
      button:one(library,'[data-display-load-more]'),count:one(library,'[data-display-summary]'),
      row:'.learn-library-item',way:library.dataset.showMore,size:Number(library.dataset.size),
      draw:()=>{const before=grid.children.length;render();return grid.children[before]||null;}
    });
    function migrate(record) {
      const legacy='learn-page:v1:'+data.site_id+':'+record.id+':'+data.revision+':';
      try {
        if(localStorage.getItem(key('bookmark',record.id))===null){const value=localStorage.getItem(legacy+'bookmark');if(value!==null)localStorage.setItem(key('bookmark',record.id),value);}
        if(localStorage.getItem(key('reading',record.id))===null){const value=localStorage.getItem(legacy+'reading');if(value!==null)localStorage.setItem(key('reading',record.id),value);}
      } catch {}
    }
    data.records.forEach(migrate);
    const places=new Map(data.records.map((record,place)=>[record.id,place]));
    const isMark={bookmark:value=>value==='true',reading:value=>readingValues.indexOf(value)>0};
    const timeOf=at=>typeof at==='string'&&Date.parse(at)||0;
    /** The marks that are stored, also those whose record is gone: they have no `record`. */
    function marked(type,wanted=isMark[type]) {
      const begins=key(type,''), rows=[];
      for(const name of Object.keys(localStorage).sort()){
        const id=name.slice(begins.length);
        if(!id||!name.startsWith(begins)||!wanted(marks.read(type,id)))continue;
        const place=places.get(id)??Infinity, record=data.records[place], {at,title}=marks.about(type,id);
        rows.push({name,type,id,place,record,at,title:typeof title==='string'&&title||id});
      }
      return rows;
    }
    // A mark from before there were notes learns the title while its record is still here. Nobody knows its day.
    if(readable())for(const {type,id,record} of [...marked('bookmark'),...marked('reading')]){
      if(record&&!marks.about(type,id).title){const note=marks.note(type,id,record.title,null);write(note.name,note.value);}
    }
    /** The newest first. What has no day comes last, in the order of the site, and then what the site no longer has. */
    const newest=rows=>rows.sort((a,b)=>timeOf(b.at)-timeOf(a.at)||(a.place<b.place?-1:a.place>b.place?1:0));
    /** The day of a mark, where the reader is. Nothing when it is not known. */
    function dayOf({type,at}) {
      const when=new Date(timeOf(at));if(!timeOf(at))return '';
      const line=text('p',''), words=text('span',type==='reading'?'Since ':'Saved '), day=text('time',when.toLocaleDateString(document.documentElement.lang||undefined,{day:'numeric',month:'long',year:'numeric'}));
      line.className='learn-meta';day.dateTime=when.toISOString();words.append(day);line.append(words);return line;
    }
    /** How many of these are no longer on the site, as the end of a sentence. */
    function goneOf(rows) {
      const count=rows.filter(row=>row.type&&!row.record).length;
      if(!count)return '.';
      return rows.length===1?', and it is no longer on this site.':', '+count+' of them '+(count===1?'is':'are')+' no longer on this site.';
    }
    const getState=record=>({bookmark:marks.read('bookmark',record.id)==='true',reading:marks.read('reading',record.id)||'Unread'});
    /** The answers that the reader marked (answer.js): they are no record of the site. */
    function markedAnswers() {
      const rows=[], begins=prefix+'answer:';
      try {
        for(const name of Object.keys(localStorage).filter(name=>name.startsWith(begins)).sort()){
          const {title,about,href,at}=unpack(name);
          if(typeof title==='string')rows.push({title,about,href,at,name,place:Infinity});
        }
      } catch {}
      return rows;
    }
    /** The last change made here: the mark, its new value, and how to take it back. */
    let last=null;
    /** Keep a mark, say what became of it, and offer the way back. False, and nothing said, when the browser did not keep it. */
    function change(name,value,words,note) {
      const older=last;let before,noted;try {before=localStorage.getItem(name);noted=note&&{name:note.name,value:localStorage.getItem(note.name)};} catch {return false;}
      last={name,value,takeBack:()=>change(name,before,words,noted)};
      if(!keep(name,value,note)){last=older;return false;}
      said(words(value));undo.hidden=false;return true;
    }
    // Undo stays, so the keyboard stays on it, and takes itself back too. The second press of a double click is none.
    undo?.addEventListener('click',event=>{if(!(event.detail>1)&&!last.takeBack())said(NOT_KEPT,true);});
    /** A title as a part of a sentence. One that is a sentence itself, such as a question, stands in quotation marks. */
    const named=(title,quoted=/[.!?]$/.test(title))=>quoted?'\u201c'+title+'\u201d':title;
    const bookmarked=(title,on)=>title+(on?' is in your bookmarks.':' is no longer in your bookmarks.');
    const nowIn=(title,value)=>title+' is now '+(readingValues.indexOf(value)>0?'in '+value:'Unread')+'.';
    function makeAnswer(row) {
      const article=document.createElement('article');article.className='learn-library-item';
      const title=safeLink(row.title,row.href);title.className='learn-library-title';
      const meta=text('p','Answer'+(row.about?' · '+row.about:''));meta.className='learn-meta';
      const actions=document.createElement('div'), remove=text('button','Remove bookmark');actions.className='learn-actions';remove.type='button';remove.setAttribute('aria-pressed','true');
      actions.append(remove);article.append(title,meta,dayOf(row),actions);
      const say=below(actions);
      remove.addEventListener('click',()=>{if(!change(row.name,null,value=>bookmarked(named(row.title,true),value!==null)))say(NOT_KEPT,true);});
      return article;
    }
    /** A record that the site no longer has: its name, and no link. */
    function makeGone(row) {
      const article=document.createElement('article'), line=text('p',''), title=text('span',row.title), remove=text('button','Remove');
      article.className='learn-library-item learn-library-gone';title.className='learn-library-title';title.dir='auto';
      line.append(title,(/[.!?]$/.test(row.title)?' ':'. ')+'No longer on this site');
      remove.type='button';remove.setAttribute('aria-label','Remove '+row.title);
      article.append(line,dayOf(row),remove);
      const say=below(remove), name=named(row.title);
      const words=value=>row.type==='bookmark'?bookmarked(name,value!==null):value===null?name+' is no longer in '+data.collection_name+'.':nowIn(name,value);
      remove.addEventListener('click',()=>{if(!change(row.name,null,words,marks.note(row.type,row.id,'')))say(NOT_KEPT,true);});
      return article;
    }
    function makeItem(row) {
      if(!row.record)return makeGone(row);
      const {record}=row;
      const state=getState(record), article=document.createElement('article');article.className='learn-library-item';
      const title=safeLink(record.title,record.href);title.className='learn-library-title';title.dir='auto';article.append(title);
      if(record.summary){const summary=text('p',record.summary);summary.className='learn-library-summary';summary.dir='auto';article.append(summary);}
      const meta=text('p',[record.kind,...record.domains.map(tag=>'#'+tag)].join(' · '));meta.className='learn-meta';article.append(meta,dayOf(row));
      const actions=document.createElement('div');actions.className='learn-actions';
      const label=text('label','Reading '), select=document.createElement('select');select.setAttribute('aria-label','Reading status for '+record.title);
      for(const value of readingValues){const option=new Option(value,value);if(value===state.reading)option.selected=true;select.append(option);}label.append(select);actions.append(label);
      const bookmark=text('button',state.bookmark?'Remove bookmark':'Bookmark');bookmark.type='button';bookmark.setAttribute('aria-pressed',String(state.bookmark));actions.append(bookmark);article.append(actions);
      const say=below(actions);
      select.addEventListener('change',()=>{
        const note=marks.note('reading',record.id,isMark.reading(select.value)?record.title:'');
        if(!change(key('reading',record.id),select.value,value=>nowIn(named(record.title),value),note)){select.value=getState(record).reading;say(NOT_KEPT,true);}
      });
      bookmark.addEventListener('click',()=>{
        const on=!getState(record).bookmark, note=marks.note('bookmark',record.id,on?record.title:'');
        if(!change(key('bookmark',record.id),String(on),value=>bookmarked(named(record.title),value==='true'),note))say(NOT_KEPT,true);
      });
      return article;
    }
    function render() {
      // The page begins without a count and without the words for an empty list: only what was read may say so.
      if(!readable()){status.textContent='This browser does not store settings, so nothing can be kept here.';return;}
      // Another tab has changed the same mark: the words are no longer true, and Undo would take back what was done there.
      if(last&&localStorage.getItem(last.name)!==last.value){last=null;said('');undo.hidden=true;}
      if(data.mode==='collections'){
        for(const counter of all(library,'[data-collection-count-for]')){
          const name=counter.dataset.collectionCountFor;
          counter.textContent=String(name==='Bookmarks'?marked('bookmark').length+markedAnswers().length:marked('reading',value=>value===name).length);
        }
        status.textContent='Collection counts reflect this browser only.';
        return;
      }
      if(data.mode==='bookmarks'){
        const host=one(library,'[data-bookmarks-list]'), empty=one(library,'[data-bookmarks-empty]');host.replaceChildren();
        const saved=newest([...marked('bookmark'),...markedAnswers()]), visible=saved.slice(0,more.of(saved.length));
        visible.forEach(row=>host.append(row.type?makeItem(row):makeAnswer(row)));empty.hidden=saved.length>0;more.drawn(visible.length,saved.length);
        status.textContent=saved.length+' bookmark'+(saved.length===1?'':'s')+' in this browser'+goneOf(saved);
        return;
      }
      const host=one(library,'[data-collection-items]'), empty=one(library,'[data-collection-empty]');
      host.replaceChildren();
      const matches=newest(marked('reading',value=>value===data.collection_name)), visible=matches.slice(0,more.of(matches.length));
      visible.forEach(row=>host.append(makeItem(row)));empty.hidden=matches.length>0;more.drawn(visible.length,matches.length);
      status.textContent=matches.length+' record'+(matches.length===1?'':'s')+' in '+data.collection_name+goneOf(matches);
    }
    follow(prefix,render);
    render();
  });

  // Whiteboard viewer: no external lightbox dependency. The modal is built from
  // the rendered Sphinx images so versioned documentation paths keep working.
  function whiteboardHost(image) {
    const gallery=image.closest('[data-whiteboard-gallery]');
    if(gallery)return gallery;
    const explorer=image.closest('.learn-explorer[data-kind="whiteboard"]');
    if(explorer)return one(explorer,'.learn-items')||explorer;
    return image.closest('.learn-section[data-section="whiteboard"]');
  }
  function whiteboardCaption(image) {
    return image.closest('figure')?.querySelector('figcaption')?.textContent?.trim() ||
      image.closest('.learn-entry')?.querySelector('.learn-card h3')?.textContent?.trim() ||
      image.alt || 'Whiteboard image';
  }
  function whiteboardImages(host) {
    if(!host)return [];
    return all(host,'img').filter(image=>!image.closest('[hidden]') && !image.closest('.learn-lightbox'));
  }
  const whiteboardSelector='[data-whiteboard-gallery] img, .learn-explorer[data-kind="whiteboard"] .learn-items img, .learn-section[data-section="whiteboard"] img';
  function isWhiteboardImage(image) {
    return image instanceof HTMLImageElement && image.matches(whiteboardSelector);
  }
  function decorateWhiteboard(image) {
    if(!isWhiteboardImage(image) || image.dataset.whiteboardViewer==='true')return image;
    image.dataset.whiteboardViewer='true';
    image.classList.add('learn-whiteboard-openable');
    image.tabIndex=0;
    image.setAttribute('role','button');
    image.setAttribute('aria-label','Open whiteboard image viewer: '+whiteboardCaption(image));
    image.draggable=false;
    return image;
  }
  function decorateWhiteboards() {
    all(document,whiteboardSelector).forEach(decorateWhiteboard);
  }
  function openWhiteboardViewer(opener) {
    const host=whiteboardHost(opener), images=whiteboardImages(host);
    let index=images.indexOf(opener);
    if(index<0 || !images.length)return;
    const previousOverflow=document.body.style.overflow;
    let scale=1, panX=0, panY=0, dragging=false, dragX=0, dragY=0, originX=0, originY=0, slideshow=0;

    const overlay=text('div','');overlay.textContent='';overlay.className='learn-lightbox';overlay.tabIndex=-1;
    overlay.setAttribute('role','dialog');overlay.setAttribute('aria-modal','true');overlay.setAttribute('aria-label','Whiteboard image viewer');
    const nav=text('div','');nav.className='learn-lightbox-nav';
    const toolbar=text('div','');toolbar.className='learn-lightbox-toolbar';
    const counter=text('div','');counter.className='learn-lightbox-counter';counter.setAttribute('aria-live','polite');
    const stage=text('div','');stage.className='learn-lightbox-stage';
    const image=text('img','');image.textContent='';image.className='learn-lightbox-image';image.draggable=false;image.tabIndex=0;image.setAttribute('role','button');
    const caption=text('div','');caption.className='learn-lightbox-caption';caption.setAttribute('aria-live','polite');
    const thumbs=text('div','');thumbs.className='learn-lightbox-thumbnails';thumbs.hidden=true;
    const prev=text('button','‹');prev.type='button';prev.className='learn-lightbox-slide learn-lightbox-previous';prev.title='Previous image';prev.setAttribute('aria-label','Previous image');
    const next=text('button','›');next.type='button';next.className='learn-lightbox-slide learn-lightbox-next';next.title='Next image';next.setAttribute('aria-label','Next image');

    function tool(symbol,label,handler){const button=text('button',symbol);button.type='button';button.className='learn-lightbox-tool';button.title=label;button.setAttribute('aria-label',label);button.addEventListener('click',handler);toolbar.append(button);return button;}
    const thumbsButton=tool('▦','Thumbnails',()=>{if(images.length<2)return;thumbs.hidden=!thumbs.hidden;thumbsButton.setAttribute('aria-pressed',String(!thumbs.hidden));if(!thumbs.hidden)thumbs.querySelector('[aria-current="true"]')?.scrollIntoView({block:'nearest',inline:'nearest'});});
    const zoomIn=tool('+','Zoom in',()=>zoomBy(.25));
    const zoomOut=tool('−','Zoom out',()=>zoomBy(-.25));
    const reset=tool('100%','Reset zoom',()=>setZoom(1));
    const slideshowButton=tool('▶','Turn on slideshow',()=>toggleSlideshow());
    const fullscreenButton=tool('⛶','Enter fullscreen',()=>toggleFullscreen());
    const closeButton=tool('×','Close',()=>close());
    thumbsButton.setAttribute('aria-pressed','false');slideshowButton.setAttribute('aria-pressed','false');
    if(images.length<2){thumbsButton.disabled=true;slideshowButton.disabled=true;}
    if(!overlay.requestFullscreen)fullscreenButton.disabled=true;

    nav.append(toolbar,counter);stage.append(image,prev,next);overlay.append(nav,stage,caption,thumbs);document.body.append(overlay);
    document.body.style.overflow='hidden';

    for(const [thumbIndex,source] of images.entries()){
      const button=text('button','');button.type='button';button.className='learn-lightbox-thumb';button.title='View image '+(thumbIndex+1)+': '+whiteboardCaption(source);
      const preview=text('img','');preview.textContent='';preview.src=source.currentSrc||source.src;preview.alt='';preview.draggable=false;button.append(preview);
      button.addEventListener('click',()=>show(thumbIndex));thumbs.append(button);
    }

    function clampPan(){if(scale<=1){panX=0;panY=0;return;}const maxX=Math.max(0,image.clientWidth*(scale-1)/2),maxY=Math.max(0,image.clientHeight*(scale-1)/2);panX=Math.max(-maxX,Math.min(maxX,panX));panY=Math.max(-maxY,Math.min(maxY,panY));}
    function transform(){clampPan();image.style.transform=`translate(${panX}px, ${panY}px) scale(${scale})`;image.style.cursor=scale>1?(dragging?'grabbing':'grab'):'zoom-in';image.title=scale===1?'Click once to zoom to 200%':'Click once to reset to 100%; drag to pan';image.setAttribute('aria-label',scale===1?'Zoom whiteboard image to 200%':'Reset whiteboard image to 100%; drag to pan');zoomIn.disabled=scale>=5;zoomOut.disabled=scale<=1;reset.disabled=scale===1;reset.textContent=Math.round(scale*100)+'%';}
    function setZoom(value){scale=Math.max(1,Math.min(5,Math.round(value*4)/4));if(scale===1){panX=0;panY=0;}transform();}
    function setZoomAt(value,clientX,clientY){
      const next=Math.max(1,Math.min(5,Math.round(value*4)/4));
      if(next===1){scale=1;panX=0;panY=0;transform();return;}
      const rect=image.getBoundingClientRect();
      const centerX=rect.left+rect.width/2,centerY=rect.top+rect.height/2;
      const ratio=next/scale;
      panX=(panX-(clientX-centerX)) * ratio + (clientX-centerX);
      panY=(panY-(clientY-centerY)) * ratio + (clientY-centerY);
      scale=next;transform();
    }
    function zoomBy(delta){setZoom(scale+delta);}
    function preload(at){if(at<0||at>=images.length)return;const preloadImage=new Image();preloadImage.src=images[at].currentSrc||images[at].src;}
    function show(nextIndex){
      if(nextIndex<0||nextIndex>=images.length)return;
      index=nextIndex;scale=1;panX=0;panY=0;dragging=false;
      const source=images[index], label=whiteboardCaption(source);image.src=source.currentSrc||source.src;image.alt=source.alt||label;caption.textContent=label;counter.textContent=(index+1)+' / '+images.length;
      prev.hidden=index===0;next.hidden=index===images.length-1;
      all(thumbs,'.learn-lightbox-thumb').forEach((button,i)=>{button.setAttribute('aria-current',String(i===index));if(i===index&&!thumbs.hidden)button.scrollIntoView({block:'nearest',inline:'nearest'});});
      transform();preload(index-1);preload(index+1);
    }
    function stopSlideshow(){if(slideshow){clearInterval(slideshow);slideshow=0;}slideshowButton.textContent='▶';slideshowButton.title='Turn on slideshow';slideshowButton.setAttribute('aria-label','Turn on slideshow');slideshowButton.setAttribute('aria-pressed','false');}
    function toggleSlideshow(){if(images.length<2)return;if(slideshow){stopSlideshow();return;}slideshowButton.textContent='❚❚';slideshowButton.title='Pause slideshow';slideshowButton.setAttribute('aria-label','Pause slideshow');slideshowButton.setAttribute('aria-pressed','true');slideshow=setInterval(()=>show(index+1<images.length?index+1:0),4000);}
    async function toggleFullscreen(){try{if(document.fullscreenElement===overlay){if(document.exitFullscreen)await document.exitFullscreen();}else await overlay.requestFullscreen();}catch{}}
    function updateFullscreen(){const active=document.fullscreenElement===overlay;fullscreenButton.textContent=active?'▣':'⛶';fullscreenButton.title=active?'Exit fullscreen':'Enter fullscreen';fullscreenButton.setAttribute('aria-label',fullscreenButton.title);}
    function close(){stopSlideshow();document.removeEventListener('fullscreenchange',updateFullscreen);if(document.fullscreenElement===overlay&&document.exitFullscreen){const result=document.exitFullscreen();result?.catch?.(()=>{});}overlay.remove();document.body.style.overflow=previousOverflow;opener.focus({preventScroll:true});}

    prev.addEventListener('click',()=>show(index-1));next.addEventListener('click',()=>show(index+1));
    image.addEventListener('error',()=>{caption.textContent='This whiteboard image could not be loaded.';});
    let moved=false;
    function toggleImageZoom(clientX,clientY){setZoomAt(scale===1?2:1,clientX,clientY);}
    image.addEventListener('click',event=>{
      if(moved){moved=false;return;}
      event.preventDefault();
      toggleImageZoom(event.clientX,event.clientY);
    });
    image.addEventListener('keydown',event=>{
      if(!['Enter',' '].includes(event.key))return;
      event.preventDefault();
      const rect=image.getBoundingClientRect();
      toggleImageZoom(rect.left+rect.width/2,rect.top+rect.height/2);
    });
    image.addEventListener('wheel',event=>{event.preventDefault();setZoomAt(scale+(event.deltaY<0?.25:-.25),event.clientX,event.clientY);},{passive:false});
    image.addEventListener('pointerdown',event=>{if(scale<=1)return;moved=false;dragging=true;dragX=event.clientX;dragY=event.clientY;originX=panX;originY=panY;image.setPointerCapture(event.pointerId);transform();});
    image.addEventListener('pointermove',event=>{if(!dragging)return;if(Math.abs(event.clientX-dragX)>4||Math.abs(event.clientY-dragY)>4)moved=true;panX=originX+event.clientX-dragX;panY=originY+event.clientY-dragY;transform();});
    const endDrag=()=>{dragging=false;transform();};image.addEventListener('pointerup',endDrag);image.addEventListener('pointercancel',endDrag);
    stage.addEventListener('click',event=>{if(event.target===stage)close();});
    document.addEventListener('fullscreenchange',updateFullscreen);
    overlay.addEventListener('keydown',event=>{
      if(event.key==='Escape'){event.preventDefault();close();}
      else if(event.key==='ArrowLeft'&&index>0){event.preventDefault();show(index-1);}
      else if(event.key==='ArrowRight'&&index<images.length-1){event.preventDefault();show(index+1);}
      else if(event.key==='+'||event.key==='='){event.preventDefault();zoomBy(.25);}
      else if(event.key==='-'){event.preventDefault();zoomBy(-.25);}
      else if(event.key==='0'){event.preventDefault();setZoom(1);}
      else if(event.key.toLowerCase()==='f'&&!fullscreenButton.disabled){event.preventDefault();toggleFullscreen();}
      else if(event.key.toLowerCase()==='t'&&!thumbsButton.disabled){event.preventDefault();thumbsButton.click();}
      else if(event.key===' '&&event.target===overlay&&!slideshowButton.disabled){event.preventDefault();toggleSlideshow();}
      else if(event.key==='Tab'){
        const focusable=all(overlay,'button:not([disabled]):not([hidden])').filter(button=>button.offsetParent!==null);if(!focusable.length)return;
        const first=focusable[0],last=focusable[focusable.length-1];if(event.shiftKey&&document.activeElement===first){event.preventDefault();last.focus();}else if(!event.shiftKey&&document.activeElement===last){event.preventDefault();first.focus();}
      }
    });
    show(index);closeButton.focus();
  }
  document.addEventListener('click',event=>{
    const image=event.target.closest?.('img');
    if(!isWhiteboardImage(image))return;
    decorateWhiteboard(image);
    event.preventDefault();
    event.stopPropagation();
    openWhiteboardViewer(image);
  },true);
  document.addEventListener('keydown',event=>{
    const image=event.target.closest?.('img');
    if(!isWhiteboardImage(image)||!['Enter',' '].includes(event.key))return;
    decorateWhiteboard(image);
    event.preventDefault();
    event.stopPropagation();
    openWhiteboardViewer(image);
  },true);
  decorateWhiteboards();
  // A list has made new cards.
  document.addEventListener('ai-learn-list-shown',decorateWhiteboards);
})();
