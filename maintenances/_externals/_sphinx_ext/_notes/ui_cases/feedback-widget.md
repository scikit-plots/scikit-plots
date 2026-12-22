# What is tested: feedback-widget

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/feedback-widget.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>feedback.say-why</code> (normal) After one press the reader can still say why</summary>

`_sphinx_feedback` · sites: main, learn · windows: desktop · effect: publish · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_feedback/no-reason-after-one-press.md`

1. Open the page *guide*
2. Press the button **Not helpful (-1)**
3. → `.sphinx-feedback-status` says `Thank you`
4. → the button **Tell us why…** is visible

</details>

<details><summary><code>feedback.long-comment</code> (edge) A comment that is too long is not cut in silence</summary>

`_sphinx_feedback` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Detailed feedback options**
3. Type into the field **Optional details**: `@LONG@`
4. → `.sphinx-feedback` says `too long`

</details>

<details><summary><code>feedback.typed-text-survives</code> (edge) A typed comment is still there after a reload</summary>

`_sphinx_feedback` · sites: main, learn · windows: desktop · effect: browser

1. Open the page *guide*
2. Press the button **Detailed feedback options**
3. Type into the field **Optional details**: `The second figure is wrong.`
4. Reload the page
5. → the field **Optional details** holds `The second figure is wrong.`

</details>

<details><summary><code>feedback.thumb-keeps-text</code> (edge) One press on a thumb does not throw a typed text away</summary>

`_sphinx_feedback` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Detailed feedback options**
3. Type into the field **Optional details**: `The link is dead.`
4. Press the button **Not helpful (-1)**
5. → `.sphinx-feedback-status` says `You have typed a text`
6. → the field **Optional details** holds `The link is dead.`
7. Press the button **Send feedback**
8. → `.sphinx-feedback-status` says `Thank you`

</details>

<details><summary><code>feedback.keyboard-place</code> (edge) The keyboard keeps its place after a rating</summary>

`_sphinx_feedback` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Helpful (+1)**
3. → `.sphinx-feedback-status` says `Thank you`
4. → the keyboard is in `.sphinx-feedback`

</details>
