// A message of the panel is on top of the panel, and screen readers hear it.
//
// All messages, errors too, stood in the corner of the page behind the open
// panel: z-index 1021 against 2147483500.
import fs from 'node:fs';

const src = fs.readFileSync(process.argv[2], 'utf8');
const css = fs.readFileSync(process.argv[2].replace(/\.js$/, '.css'), 'utf8');
function extract(n){const st=src.indexOf('function '+n+'(');if(st<0)throw new Error('missing '+n);
 let d=0,b=false,q='',e=false,l=false,bl=false;
 for(let i=st;i<src.length;i++){const c=src[i],x=src[i+1];
  if(l){if(c==='\n')l=false;continue;} if(bl){if(c==='*'&&x==='/'){bl=false;i++;}continue;}
  if(q){if(e){e=false;continue;}if(c==='\\'){e=true;continue;}if(c===q)q='';continue;}
  if(c==='/'&&x==='/'){l=true;i++;continue;} if(c==='/'&&x==='*'){bl=true;i++;continue;}
  if(c==='"'||c==="'"||c==='`'){q=c;continue;} if(c==='{'){d++;b=true;}else if(c==='}'&&--d===0&&b)return src.slice(st,i+1);}
 throw new Error('unterminated '+n);}
let n=0,f=0; const ok=(c,m)=>{c?n++:(f++,console.error('FAIL '+m));};

class El {
  constructor() { this.children = []; this.attrs = {}; this.style = {}; this.classList = { add() {}, remove() {}, contains: c => (this.open && c === 'ai-assistant-panel--open') || false }; }
  setAttribute(k, v) { this.attrs[k] = v; }
  toggleAttribute(k, on) { if (on) this.attrs[k] = ''; else delete this.attrs[k]; }
  appendChild(e) { this.children.push(e); e.parentNode = this; return e; }
  remove() { this.parentNode.children = this.parentNode.children.filter(e => e !== this); }
  get isConnected() { let e = this; while (e.parentNode) e = e.parentNode; return e === page; }
  getBoundingClientRect() { return this.rect; }
}
const page = new El(), panel = new El(), talk = new El();
panel.rect = { top: 12, left: 916, width: 358, height: 880 };
talk.rect = { top: 97, left: 916, width: 358, height: 600 };
const timers = [];
const api = new Function('document','setTimeout','_aiPanelEl',
  'var _notificationRegions = null;\n' + ['_notificationRegion','_placeNotifications','_notificationDuration','_showMessage','showNotification','showProblem'].map(extract).join('\n') +
  '\nreturn { show: showNotification, problem: showProblem, duration: _notificationDuration };')(
  { body: page, createElement: () => new El(), getElementById: id => (id === 'ai-assistant-panel-body' ? talk : null) },
  (fn, ms) => timers.push([ms, fn]), panel);
const run = until => { timers.sort((a, b) => a[0] - b[0]); while (timers.length && timers[0][0] <= until) timers.shift()[1](); };

panel.open = true;
api.show('Copied');
const host = page.children[0], [good, bad] = host.children;
ok(page.children.length === 1 && good.attrs.role === 'status' && bad.attrs.role === 'alert', 'one region for messages, one for errors');
ok(good.children.length === 0, 'the region is there before its text');
ok(host.style.top === '105px' && host.style.left === '928px' && host.style.width === '334px' && 'data-in-panel' in host.attrs, 'inside the open panel, below its head');
run(20);
ok(good.children.length === 1 && good.children[0].textContent === 'Copied', 'then the text');
api.problem('It failed'); run(20);
ok(page.children.length === 1 && bad.children.length === 1 && good.children.length === 1, 'an error joins, nothing is replaced');
api.problem('It failed'); run(20);
ok(bad.children.length === 1, 'the same message again takes the place of the first');
api.problem('It failed again'); run(20);
ok(bad.children.length === 2, 'another one joins');
talk.rect = { top: 0, left: 0, width: 0, height: 0 };
api.show('x');
ok(host.style.top === '76px', 'a sheet over the conversation: below the head of the panel');
panel.open = false;
api.show('x');
ok(host.style.top === '' && host.style.width === '' && !('data-in-panel' in host.attrs), 'without a panel the corner of the page');
ok(api.duration('short') === 3000 && api.duration('x'.repeat(100)) === 7000 && api.duration('x'.repeat(999)) === 10000, 'time to read it, but not for ever');

const layer = name => Number((css.match(new RegExp('\\' + name + '\\s*\\{[^}]*?z-index:\\s*(\\d+)')) || [])[1]);
ok(layer('.ai-assistant-notifications') > 2147483500, 'above the panel');
ok(!/\.ai-assistant-notification\s*\{[^}]*z-index/.test(css), 'one place decides the layer');

console.log(`${n} passed, ${f} failed`); if (f) process.exit(1);
