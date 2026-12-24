// After a reload an answer keeps its question, its number and its rating.
//
// The panel gave every restored answer the last question of the conversation:
// "Retry" asked, and paid for, another question. One rated answer hid the
// ratings of all others, because answers were counted by their rating forms.
import fs from 'node:fs';

const src = fs.readFileSync(process.argv[2], 'utf8');
function extract(n){const st=src.indexOf('function '+n+'(');if(st<0)throw new Error('missing '+n);
 let d=0,b=false,q='',e=false,l=false,bl=false;
 for(let i=st;i<src.length;i++){const c=src[i],x=src[i+1];
  if(l){if(c==='\n')l=false;continue;} if(bl){if(c==='*'&&x==='/'){bl=false;i++;}continue;}
  if(q){if(e){e=false;continue;}if(c==='\\'){e=true;continue;}if(c===q)q='';continue;}
  if(c==='/'&&x==='/'){l=true;i++;continue;} if(c==='/'&&x==='*'){bl=true;i++;continue;}
  if(c==='"'||c==="'"||c==='`'){q=c;continue;} if(c==='{'){d++;b=true;}else if(c==='}'&&--d===0&&b)return src.slice(st,i+1);}
 throw new Error('unterminated '+n);}
let n=0,f=0; const ok=(c,m)=>{c?n++:(f++,console.error('FAIL '+m));};

// ── The question of an answer ──────────────────────────────────────────────
function replay(transcript) {
  const seen = [];
  new Function('_transcript','_ensureFirstMessagePrivacyBanner','_renderBubble','_showEnd','body',
    extract('_replayTranscript') + '\n_replayTranscript(body);')(
    transcript, () => {}, (_b, text, role, question) => seen.push([role, text, question && question.text]), () => {}, {});
  return seen.filter(row => row[0] !== 'user').map(row => row[2]);
}
const user = (text, displayText) => ({ role: 'user', text, displayText });
const answer = text => ({ role: 'assistant', text });
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
ok(same(replay([user('ONE'), answer('a'), user('TWO'), answer('b')]), ['ONE', 'TWO']), 'each answer has its own question');
ok(same(replay([user('ONE'), { role: 'error', text: 'x' }, user('ONE'), answer('a'), user('TWO'), answer('b')]), ['ONE', 'ONE', 'TWO']), 'an error has its question too');
ok(replay([answer('late')])[0] === null && same(replay([answer('late'), user('TWO'), answer('b')]), [null, 'TWO']), 'without its question an answer gets none, not a wrong one');
ok(same(replay([user('ONE with the attached text', 'ONE'), answer('a')]), ['ONE with the attached text']), 'the complete question, as it was sent');
ok(same(replay([]), []), 'nothing to restore');

// ── The number of an answer ────────────────────────────────────────────────
const count = new Function('body', extract('_answerCount') + '\nreturn _answerCount(body);');
ok(count({ querySelectorAll: s => (s === '[data-answer-row]' ? [1, 2] : []) }) === 2, 'answers are counted, not forms');
ok(!src.includes("'.ai-assistant-panel-feedback').length"), 'nothing counts the rating forms any more');
ok((src.match(/setAttribute\('data-answer-row'/g) || []).length === 2, 'an answer is shown in one place, a failure in another, and both are numbered');

// ── Its rating ─────────────────────────────────────────────────────────────
const float = extract('_buildFbkFloat'), form = extract('_buildFeedbackBlock') + extract('_drawFeedbackBlock');
ok(!/_feedbackGivenSet\.has\(answerIndex\)\) return null/.test(float + form), 'a rated answer keeps its controls');
ok(float.includes("given.ratingMode === 'quick' && Number(given.ratingValue) === opt.value ? 'true' : 'false'"), 'the given rating is shown as pressed');
ok(form.includes('_showFeedbackThanks(container, answerIndex, answerText, questionText, _cfg());'), 'a rated answer can still be changed');

console.log(`${n} passed, ${f} failed`); if (f) process.exit(1);
