// Run functions of the shipped script in a space of their own.
//
// The functions are private to ai-assistant.js, so a test cannot import them.
// `shipped` cuts them out by name and runs them where they see only what the
// test gives them. A name that is missing fails with a ReferenceError, instead
// of finding a variable of the test by accident, as it could with `eval`.
//
// This keeps tests apart. It is not a sandbox for code that nobody trusts: the
// only text that may go in is the script of this repository.
import vm from 'node:vm';

/** The text of the function *name* in *src*, with `async` where it is there. */
export function extract(src, name) {
  const at = src.indexOf('function ' + name + '(');
  if (at < 0) throw new Error('missing ' + name);
  let depth = 0, started = false;
  for (let j = at; j < src.length; j++) {
    if (src[j] === '{') { depth++; started = true; }
    else if (src[j] === '}' && --depth === 0 && started) {
      return (src.slice(0, at).endsWith('async ') ? 'async ' : '') + src.slice(at, j + 1);
    }
  }
  throw new Error('unbalanced ' + name);
}

/** The space with the functions *names* of *src* beside everything in *given*. */
export function shipped(src, names, given = {}) {
  const space = vm.createContext(given);
  for (const name of names) vm.runInContext(extract(src, name), space, { filename: 'ai-assistant.js:' + name });
  return space;
}
