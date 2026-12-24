# What is tested: assistant-info-sheets

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/assistant-info-sheets.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>info.every-sheet-by-mouse</code> (normal) Every text of the menu opens and closes by mouse</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Usage Policy…**
9. Wait 0.6 s
10. → `#ai-assistant-panel-usage-policy` is visible
11. Press the button **Close Usage Policy**
12. → `#ai-assistant-panel-usage-policy` is not visible
13. Press the button **Open menu**
14. Wait 0.4 s
15. Press the menuitem **More, shortcut O**
16. Wait 0.4 s
17. Press the menuitem **Privacy & Responsibility…**
18. Wait 0.6 s
19. → `#ai-assistant-panel-privacy` is visible
20. Press the button **Close Privacy & Responsibility**
21. → `#ai-assistant-panel-privacy` is not visible
22. Press the button **Open menu**
23. Wait 0.4 s
24. Press the menuitem **More, shortcut O**
25. Wait 0.4 s
26. Press the menuitem **Terms of Service…**
27. Wait 0.6 s
28. → `#ai-assistant-panel-terms` is visible
29. Press the button **Close Terms of Service**
30. → `#ai-assistant-panel-terms` is not visible
31. Press the button **Open menu**
32. Wait 0.4 s
33. Press the menuitem **More, shortcut O**
34. Wait 0.4 s
35. Press the menuitem **Keyboard shortcuts…**
36. Wait 0.6 s
37. → `#ai-assistant-panel-shortcuts-sheet` is visible
38. Press the button **Close Keyboard shortcuts**
39. → `#ai-assistant-panel-shortcuts-sheet` is not visible
40. Press the button **Open menu**
41. Wait 0.4 s
42. Press the menuitem **More, shortcut O**
43. Wait 0.4 s
44. Press the menuitem **Project Links…**
45. Wait 0.6 s
46. → `#ai-assistant-panel-links-sheet` is visible
47. Press the button **Close Project Links**
48. → `#ai-assistant-panel-links-sheet` is not visible

</details>

<details><summary><code>info.every-sheet-by-its-letter</code> (normal) Every text of the menu opens by its letter</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.3 s
6. Press the key `u`
7. → `#ai-assistant-panel-usage-policy` is visible
8. Press the button **Close Usage Policy**
9. → `#ai-assistant-panel-usage-policy` is not visible
10. Press the button **Open menu**
11. Wait 0.3 s
12. Press the key `p`
13. → `#ai-assistant-panel-privacy` is visible
14. Press the button **Close Privacy & Responsibility**
15. → `#ai-assistant-panel-privacy` is not visible
16. Press the button **Open menu**
17. Wait 0.3 s
18. Press the key `t`
19. → `#ai-assistant-panel-terms` is visible
20. Press the button **Close Terms of Service**
21. → `#ai-assistant-panel-terms` is not visible
22. Press the button **Open menu**
23. Wait 0.3 s
24. Press the key `k`
25. → `#ai-assistant-panel-shortcuts-sheet` is visible
26. Press the button **Close Keyboard shortcuts**
27. → `#ai-assistant-panel-shortcuts-sheet` is not visible
28. Press the button **Open menu**
29. Wait 0.3 s
30. Press the key `l`
31. → `#ai-assistant-panel-links-sheet` is visible
32. Press the button **Close Project Links**
33. → `#ai-assistant-panel-links-sheet` is not visible

</details>

<details><summary><code>info.ratings-text-is-true</code> (normal) The usage policy does not say that ratings stay local while they are sent</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Usage Policy…**
9. Wait 0.6 s
10. → `#ai-assistant-panel-usage-policy` does not say `Assistant ratings stay local`

</details>

<details><summary><code>info.privacy-names-earlier-messages</code> (normal) The privacy text says that earlier questions are sent</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Privacy & Responsibility…**
9. Wait 0.6 s
10. → `#ai-assistant-panel-privacy` says `earlier questions`

</details>

<details><summary><code>info.sheet-has-a-name</code> (normal) A sheet is a dialog with a name</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Terms of Service…**
9. Wait 0.6 s
10. → the dialog **Terms of Service** is visible

</details>

<details><summary><code>info.links-are-whole</code> (normal) The descriptions in Project Links are readable</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Project Links…**
9. Wait 0.6 s
10. → the text of `#ai-assistant-panel-links-sheet .ai-assistant-panel-link-card-desc` is not cut off

</details>

<details><summary><code>info.title-is-whole</code> (normal) The title of a sheet is readable</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Privacy & Responsibility…**
9. Wait 0.6 s
10. → the text of `#ai-assistant-panel-privacy strong >> nth=0` is not cut off

</details>

<details><summary><code>info.keyboard-stays-in-the-sheet</code> (normal) The Tab key goes round in an open sheet, and Escape closes it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Keyboard shortcuts…**
9. Wait 0.6 s
10. → the keyboard is in `#ai-assistant-panel-shortcuts-sheet`
11. Press the key `Shift+Tab`
12. → the keyboard is in `#ai-assistant-panel-shortcuts-sheet .ai-assistant-panel-privacy-body`
13. Press the key `Tab`
14. → the keyboard is in `#ai-assistant-panel-shortcuts-sheet`
15. Press the key `Tab`
16. Press the key `Tab`
17. Press the key `Tab`
18. Press the key `Tab`
19. → the keyboard is in `#ai-assistant-panel-shortcuts-sheet .ai-assistant-panel-privacy-body`
20. Press the key `Escape`
21. Wait 0.5 s
22. → `#ai-assistant-panel-shortcuts-sheet` is not visible
23. → the keyboard is in `#ai-assistant-panel`

</details>

<details><summary><code>info.escape-is-explained</code> (normal) The list says in words what Escape does</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Keyboard shortcuts…**
9. Wait 0.6 s
10. → `#ai-assistant-panel-shortcuts-sheet` says `then closes`

</details>

<details><summary><code>info.skill-copy</code> (normal) The skill made from the page is copied, and the message is not one of an error</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Skill Generator…**
9. Wait 0.8 s
10. Press the button **Generate draft**
11. → `.ai-assistant-notification:not(.error)` says `Skill draft generated`
12. Wait 1 s
13. Press the button **Copy SKILL.md**
14. → `.ai-assistant-notification:not(.error)` says `SKILL.md copied`
15. → the clipboard holds `description:`

</details>

<details><summary><code>info.escape-after-the-menu</code> (edge) Escape closes the sheet, and the next Escape the panel</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Privacy & Responsibility…**
9. Wait 0.6 s
10. Press the key `Escape`
11. Wait 0.5 s
12. Press the key `Escape`
13. → the button **Open AI Assistant** is visible

</details>

<details><summary><code>info.escape-after-a-click</code> (edge) Escape closes a sheet after a click on its text</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Privacy & Responsibility…**
9. Wait 0.6 s
10. Press `#ai-assistant-panel-privacy h4 >> nth=0`
11. Press the key `Escape`
12. Wait 0.5 s
13. → `#ai-assistant-panel-privacy` is not visible

</details>

<details><summary><code>info.active-endpoint-follows</code> (edge) Project Links shows the endpoint in use</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Mine`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press the button **Close Endpoint Configuration**
14. Wait 0.5 s
15. Press the button **Open menu**
16. Wait 0.4 s
17. Press the menuitem **More, shortcut O**
18. Wait 0.4 s
19. Press the menuitem **Project Links…**
20. Wait 0.6 s
21. → `#ai-assistant-panel-links-sheet` says `alpha.example.com`

</details>

<details><summary><code>info.reopened-sheet-has-the-keyboard</code> (edge) A sheet that is open when the panel comes back has the keyboard</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Privacy & Responsibility…**
9. Wait 0.6 s
10. Press the key `Alt+Shift+A`
11. → the button **Open AI Assistant** is visible
12. Wait 0.5 s
13. Press the key `Alt+Shift+A`
14. Wait 0.6 s
15. → the keyboard is in `#ai-assistant-panel-privacy`

</details>
