# What is tested: feedback

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/feedback.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>feedback.helpful</code> (normal) One press is enough</summary>

`_sphinx_feedback` · sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Helpful (+1)**
3. → `.sphinx-feedback-status` says `Thank you. Your feedback was received.`
4. → 1 request(s) went to the feedback service since the page was opened
5. → the button **Not helpful (-1)** cannot be used

</details>

<details><summary><code>feedback.reload-remembers</code> (normal) The page remembers the answer after a reload</summary>

`_sphinx_feedback` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Not helpful (-1)**
3. → `.sphinx-feedback-status` says `Thank you`
4. Reload the page
5. → `.sphinx-feedback-status` says `You already gave feedback on this page.`
6. → the button **Helpful (+1)** cannot be used

</details>

<details><summary><code>feedback.detailed</code> (normal) A rating with a comment and a public credit</summary>

`_sphinx_feedback` · sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Detailed feedback options**
3. → the button **Send feedback** cannot be used
4. Press the button **Good (+3)**
5. Type into the field **Optional details…**: `A smaller example first, please.`
6. Type into the field **Public credit…**: `Ada`
7. Press the button **Send feedback**
8. → `.sphinx-feedback-status` says `Thank you`
9. → what went to the feedback service contains `A smaller example first, please.`
10. → what went to the feedback service contains `Ada`

</details>

<details><summary><code>feedback.quiet</code> (edge) Opening a page sends nothing</summary>

`_sphinx_feedback` · sites: main, learn · windows: desktop · effect: none

The README promises it. A change that counts page views would break the promise.

1. Open the page *guide*
2. Wait 1 s
3. → 0 request(s) went to the feedback service since the page was opened

</details>

<details><summary><code>feedback.outage</code> (failure) The service is down: nothing is locked, and trying again works</summary>

`_sphinx_feedback` · sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Let the feedback service answer `503`
3. Press the button **Helpful (+1)**
4. → `.sphinx-feedback-status` says `We could not confirm that your feedback was saved.`
5. → the button **Not helpful (-1)** can be used
6. → the button **Detailed feedback options** can be used
7. Let every service answer normally again
8. Press the button **Try again**
9. → `.sphinx-feedback-status` says `Thank you`
10. → the keyboard is in `.sphinx-feedback-status`

</details>

<details><summary><code>feedback.lost-reply</code> (failure) The reply is lost and the reader changes their mind: counted once</summary>

`_sphinx_feedback` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Let the feedback service answer `lost`
3. Press the button **Helpful (+1)**
4. → `.sphinx-feedback-status` says `It is counted once either way.`
5. Let every service answer normally again
6. Press the button **Not helpful (-1)**
7. → `.sphinx-feedback-status` says `Your earlier answer, “Helpful”, had already been received`

</details>

<details><summary><code>feedback.offline</code> (failure) No connection</summary>

`_sphinx_feedback` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Let the feedback service answer `offline`
3. Press the button **Helpful (+1)**
4. → `.sphinx-feedback-status` says `Try again, or choose another answer.`
5. Reload the page
6. → `.sphinx-feedback-status` says `Your earlier feedback may not have been saved.`
7. Press the button **Don't send**
8. → `.sphinx-feedback-status` says `This answer will not be sent again.`
9. → the button **Helpful (+1)** can be used

</details>

<details><summary><code>feedback.too-many</code> (failure) Too many requests</summary>

`_sphinx_feedback` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Let the feedback service answer `429`
3. Press the button **Helpful (+1)**
4. → `.sphinx-feedback-status` says `Too much feedback arrived just now.`

</details>

<details><summary><code>feedback.hostile-comment</code> (hostile) A comment that contains a script is only text</summary>

`_sphinx_feedback` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Detailed feedback options**
3. Press the button **Poor (-4)**
4. Type into the field **Optional details…**: `<img src=x onerror=window.__canary=1><script>window.__canary=1</script>`
5. Press the button **Send feedback**
6. → `.sphinx-feedback-status` says `Thank you`

</details>

<details><summary><code>feedback.tampered-storage</code> (hostile) A damaged browser storage entry does not break the page</summary>

`_sphinx_feedback` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Let the feedback service answer `503`
3. Press the button **Helpful (+1)**
4. → `.sphinx-feedback-status` says `We could not confirm`
5. Put `{"sent":[{"rating":99,"comment":"<img onerror=window.__canary=1>"}]}` into the browser storage entry `sphinx-feedback:…` (`name…`: into every entry that begins so; there must be one)
6. Reload the page
7. → the button **Helpful (+1)** can be used
8. → the button **Not helpful (-1)** can be used

</details>

<details><summary><code>feedback.secret-in-comment</code> (hostile) A key in a comment is refused, and the text stays in the form</summary>

`_sphinx_feedback` · sites: main, learn · windows: desktop · effect: publish

Comments become pull requests in a public repository.

1. Open the page *guide*
2. Press the button **Detailed feedback options**
3. Press the button **Neutral (0)**
4. Type into the field **Optional details…**: `token @TOKEN@`
5. Press the button **Send feedback**
6. → `.sphinx-feedback-status` says `looks like it holds a GitHub token. Nothing was published.`
7. → `.sphinx-feedback-status` does not say `@TOKEN@`
8. → the field **Optional details…** holds `token`

</details>
