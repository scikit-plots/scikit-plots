# What is tested: assistant-endpoints

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/assistant-endpoints.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>endpoints.list-fits-the-panel</code> (normal) Every service shows its address and its buttons without scrolling sideways</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Endpoint Configuration…**
9. Wait 0.6 s
10. → there are 8 of `#ai-assistant-panel-ep-active-routes li`
11. → the text of `#ai-assistant-panel-ep-active-routes a` is not cut off
12. Press `#ai-assistant-panel-ep-active-routes .ai-assistant-panel-ep-health-btn >> nth=0`
13. → `#ai-assistant-panel-ep-active-routes li >> nth=0` says `Reachable`
14. → `#ai-assistant-panel-ep-active-routes button >> nth=0` is inside the window and nothing covers it
15. → `#ai-assistant-panel-ep-active-routes` does not say `P0`

</details>

<details><summary><code>endpoints.delete-asks</code> (normal) A profile is deleted after a second press only</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Alpha`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press the button **Delete profile: Alpha**
14. → `[data-ep-key=custom_alpha]` is visible
15. Press the button **Delete profile: Alpha**
16. Wait 0.4 s
17. → `[data-ep-key=custom_alpha]` is not visible
18. → `[data-ep-key=default].ai-assistant-panel-ep-card--active` is visible

</details>

<details><summary><code>endpoints.simple-save-keeps-routes</code> (edge) Saving in the simple view keeps the addresses of single features</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Gamma`
10. Press `#ai-assistant-panel-ep-add-profile-form .ai-assistant-panel-ep-mode-btn:text-is('Advanced')`
11. Type into `#ep-add-adv-base`: `https://alpha.example.com`
12. Type into `#ep-add-adv-chat`: `https://chat.example.com/v1/chat/completions`
13. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
14. Wait 2.5 s
15. Type into the field **HuggingFace dataset repo id**: `me/data`
16. Press the button **Save changes**
17. Wait 0.6 s
18. → `#ai-assistant-panel-ep-active-routes` says `https://chat.example.com/v1/chat/completions`

</details>

<details><summary><code>endpoints.import-asks</code> (edge) Importing does not replace the profile in use without asking</summary>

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
10. Type into `#ep-add-base`: `https://mine.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press the button **Import endpoint profiles from JSON**
14. Type into `#ai-assistant-panel-ep-import-json`: `{"custom_mine": {"label": "Other", "base": "https://other.example.net"}}`
15. Wait 0.6 s
16. → `#ai-assistant-panel-ep-import-profiles-form` says `1 replaces one of yours`
17. → `#ai-assistant-panel-ep-import-profiles-form` says `Mine is in use: your next question goes to https://other.example.net`
18. → `#ai-assistant-panel-ep-import-profiles-form .ai-assistant-panel-ep-import-submit` cannot be used
19. → `#ai-assistant-panel-ep-active-routes` does not say `other.example.net`
20. Press `#ai-assistant-panel-ep-import-profiles-form .ai-assistant-panel-ep-import-replace input`
21. Press `#ai-assistant-panel-ep-import-profiles-form .ai-assistant-panel-ep-import-submit`
22. Wait 0.6 s
23. → `#ai-assistant-panel-ep-import-profiles-form` says `Imported 1 profile.`
24. → `#ai-assistant-panel-ep-active-routes` says `https://other.example.net/v1/chat/completions`
25. → `[data-ep-key=custom_mine]` says `Other`

</details>

<details><summary><code>endpoints.follows-after-reopening</code> (edge) A sheet that was closed and opened again shows what was saved</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Alpha`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press the button **Close Endpoint Configuration**
14. Wait 0.6 s
15. Press the button **Endpoint Configuration…**
16. Wait 1 s
17. Type into the field **Base service endpoint**: `https://second.example.com`
18. Press the button **Save changes**
19. Wait 0.6 s
20. → `#ai-assistant-panel-ep-active-routes` says `https://second.example.com`

</details>

<details><summary><code>endpoints.advanced-says-saved</code> (edge) Saving the routing says so</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Delta`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press `#ai-assistant-panel-ep-sheet .ai-assistant-panel-ep-body .ai-assistant-panel-ep-mode-btn:text-is('Advanced') >> nth=0`
14. Type into `.ai-assistant-panel-ep-route-input >> nth=1`: `https://new.example.com/v1/chat/completions`
15. Press the button **Save changes**
16. Wait 0.3 s
17. → `.ai-assistant-panel-ep-save-row` says `Saved`

</details>

<details><summary><code>endpoints.card-follows-saving</code> (edge) A profile card shows the address that was saved</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Delta`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press `[data-ep-key=custom_delta] .ai-assistant-panel-ep-card-detail-toggle, [data-ep-key=custom_delta] button:has-text('Show URLs')`
14. Type into the field **Base service endpoint**: `https://second.example.com`
15. Press the button **Save changes**
16. Wait 0.6 s
17. → `[data-ep-key=custom_delta]` says `https://second.example.com`

</details>

<details><summary><code>endpoints.publication-test-per-profile</code> (edge) Another profile does not show the publication test of the first one</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Test AI Learn publication**
9. Wait 1.5 s
10. Press the button **Add custom endpoint profile**
11. Type into `#ep-add-name`: `Alpha`
12. Type into `#ep-add-base`: `https://alpha.example.com`
13. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
14. Wait 2.5 s
15. → `#ai-assistant-panel-ep-sheet .ai-assistant-panel-ep-body` says `Checks disabled/stub/GitHub workflow policy`

</details>

<details><summary><code>endpoints.add-once</code> (edge) Two quick presses add one profile</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Twice`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child` twice, quickly
12. Wait 2.5 s
13. → there are 1 of `[data-profile-source=custom]`

</details>

<details><summary><code>endpoints.typed-address-survives</code> (edge) An address that is not saved yet survives a look at another profile</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Alpha`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Type into the field **Base service endpoint**: `https://typed.example.com`
14. Press `[data-ep-key=default] .ai-assistant-panel-ep-card-label`
15. Wait 0.5 s
16. Press `[data-ep-key=custom_alpha] .ai-assistant-panel-ep-card-label`
17. Wait 0.5 s
18. → the field **Base service endpoint** holds `https://typed.example.com`

</details>

<details><summary><code>endpoints.conf-helper-agrees</code> (edge) The conf.py helper shows the form it names</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Alpha`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press the button **Open conf.py endpoint profile helper**
14. Press `#ai-assistant-panel-ep-conf-helper button:text-is('Expanded')`
15. Press `[data-ep-key=default] .ai-assistant-panel-ep-card-label`
16. Wait 0.5 s
17. → `#ai-assistant-panel-ep-conf-helper pre` says `/v1/chat/completions`

</details>

<details><summary><code>endpoints.key-preview</code> (edge) A name in another script gets a key preview</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Мой прокси`
10. Wait 0.5 s
11. → `.ai-assistant-panel-ep-key-preview-value` does not say `(enter a name)`

</details>

<details><summary><code>endpoints.undo</code> (edge) Undo brings back what is stored, and says what is not saved before</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Alpha`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Type into the field **Base service endpoint**: `https://typed.example.com`
14. → `.ai-assistant-panel-ep-save-row` says `Not saved: Base endpoint`
15. Press the button **Undo changes**
16. → the field **Base service endpoint** holds `https://alpha.example.com`
17. → `.ai-assistant-panel-ep-save-row` does not say `Not saved`

</details>

<details><summary><code>endpoints.delete-keeps-the-keyboard</code> (edge) After deleting a profile the keyboard is on the active one, and Escape works</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Alpha`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press the button **Delete profile: Alpha**
14. Wait 0.3 s
15. Press the key `Enter`
16. Wait 0.4 s
17. → the keyboard is in `[data-ep-key=default]`
18. Press the key `Escape`
19. → `#ai-assistant-panel-ep-sheet` is not visible

</details>

<details><summary><code>endpoints.privacy-names-my-server</code> (edge) The privacy text names the server of the active profile</summary>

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
19. Press the menuitem **Privacy & Responsibility…**
20. Wait 0.5 s
21. → `[data-leaves=question]` says `alpha.example.com`

</details>

<details><summary><code>endpoints.display-can-be-read-under-the-mouse</code> (edge) Simple and Advanced can be read while the mouse is on them</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Put the mouse pointer on `.ai-assistant-panel-ep-mode-btn--active >> nth=0` and leave it there
9. Wait 0.4 s
10. → every text in `.ai-assistant-panel-ep-mode-btn` stands out from its ground (contrast 4.5, large text 3)
11. Put the mouse pointer on `.ai-assistant-panel-ep-mode-btn:not(.ai-assistant-panel-ep-mode-btn--active) >> nth=0` and leave it there
12. Wait 0.4 s
13. → every text in `.ai-assistant-panel-ep-mode-btn` stands out from its ground (contrast 4.5, large text 3)

</details>

<details><summary><code>endpoints.display-can-be-read-in-dark</code> (edge) Simple and Advanced can be read while the mouse is on them, in dark mode</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Color mode**
3. Press the button **Dark**
4. Wait 0.6 s
5. Press the button **Open AI Assistant**
6. Wait 0.8 s
7. Press the button **Maximize panel**
8. Wait 0.8 s
9. Press the button **Endpoint Configuration…**
10. Wait 1 s
11. Put the mouse pointer on `.ai-assistant-panel-ep-mode-btn--active >> nth=0` and leave it there
12. Wait 0.4 s
13. → every text in `.ai-assistant-panel-ep-mode-btn` stands out from its ground (contrast 4.5, large text 3)
14. Put the mouse pointer on `.ai-assistant-panel-ep-mode-btn:not(.ai-assistant-panel-ep-mode-btn--active) >> nth=0` and leave it there
15. Wait 0.4 s
16. → every text in `.ai-assistant-panel-ep-mode-btn` stands out from its ground (contrast 4.5, large text 3)

</details>

<details><summary><code>endpoints.small-words-can-be-read</code> (edge) Every word of the list of endpoints stands out from its ground</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/small-words-are-too-pale.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. → every text in `#ai-assistant-panel-ep-sheet` stands out from its ground (contrast 4.5, large text 3)

</details>

<details><summary><code>endpoints.wrong-address</code> (failure) A wrong address says what is wrong with it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `A`
10. Type into `#ep-add-base`: `proxy.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. → `#ai-assistant-panel-ep-add-profile-form .ai-assistant-panel-ep-status--error` says `https`

</details>

<details><summary><code>endpoints.import-names-refusals</code> (failure) An import names the profile it refused</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Import endpoint profiles from JSON**
9. Type into `#ai-assistant-panel-ep-import-json`: `{"home_server": {"label": "Home", "base": "http://192.168.0.1"}}`
10. Wait 0.6 s
11. → `#ai-assistant-panel-ep-import-profiles-form` says `home_server is refused. base: Private`
12. → `.ai-assistant-panel-ep-import-submit` cannot be used

</details>

<details><summary><code>endpoints.copy</code> (failure) Copy an endpoint: a check mark when it is copied, a message when it is not</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Copy Chat endpoint**
9. → the clipboard holds `http`
10. Let the browser copy from now on, on this page: `refused`
11. Press the button **Copy Share endpoint**
12. → `.ai-assistant-notifications` says `Not copied: your browser did not allow it.`

</details>

<details><summary><code>endpoints.import-names-the-chat-address</code> (hostile) The notice of an import names the new chat address</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/import-notice-names-the-wrong-address.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Mine`
10. Type into `#ep-add-base`: `https://mine.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press the button **Import endpoint profiles from JSON**
14. Type into `#ai-assistant-panel-ep-import-json`: `{"custom_mine": {"label": "Mine", "base": "https://mine.example.com", "chat": "https://other.example.net/v1/chat/completions"}}`
15. Wait 0.6 s
16. → `#ai-assistant-panel-ep-import-profiles-form` says `other.example.net`

</details>

<details><summary><code>endpoints.import-is-text</code> (hostile) A name from an imported file is shown as text and runs nothing</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Import endpoint profiles from JSON**
9. Type into `#ai-assistant-panel-ep-import-json`: `{"zz": {"label": "<img src=x onerror=alert(1)>", "base": "https://a.example.com"}}`
10. Wait 0.6 s
11. Press `#ai-assistant-panel-ep-import-profiles-form button:has-text('Import profiles')`
12. Wait 0.6 s
13. → `[data-ep-key=zz]` says `<img src=x`

</details>

<details><summary><code>endpoints.questions-go-to-my-server</code> (hostile) With a server of my own, no question goes to the site's service</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

The site ties its models to its own proxy. The reader chose another server; the address must not be overruled in silence.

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
15. Type into the field **Your question**: `What is a ROC curve?`
16. Press the button **Send question**
17. → `#ai-assistant-panel-body` says `The AI service does not answer`

</details>
