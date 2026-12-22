# UI audit: assistant-models

- Commit: `ef74a93f86d5865b29cb02f51c378447a200f404`
- Sites and windows: main / desktop, learn / phone
- Controls: 38 in the code, 28 used

| Control | Result |
|---|---|
| Model name in the composer (opens the sheet) | ok |
| Model link in the footer | not tested: hidden in every window that was used |
| Try a different model: menu, a model, during an answer | `_sphinx_ai_assistant/menus-under-an-answer-do-not-behave-like-menus.md`, `_sphinx_ai_assistant/focus-is-lost-when-the-pressed-button-disappears.md` |
| Close model picker | ok |
| Providers: All, one provider | ok |
| Search models, Clear search, Clear filter | ok |
| Search in: All, Name, Provider | ok |
| Search in: Tags, Description, ID | not tested: not reached in this audit |
| Sort: four orders, Escape | `_sphinx_ai_assistant/focus-is-lost-when-the-pressed-button-disappears.md` |
| Pages: number | `_sphinx_ai_assistant/focus-is-lost-when-the-pressed-button-disappears.md` |
| Pages: Previous, Next | not tested: the numbers do the same |
| A model: choose with the mouse | ok |
| A model: arrow keys | `_sphinx_ai_assistant/arrow-key-chooses-a-model-and-closes-the-list.md` |
| A model that is not available | ok |
| Markup in the name of a model | ok |
| A name of 90 characters | `_sphinx_ai_assistant/long-model-name-widens-the-model-sheet.md` |
| Open actions for a model (phone) | `_sphinx_ai_assistant/menus-under-an-answer-do-not-behave-like-menus.md` |
| Edit | `_sphinx_ai_assistant/opening-the-model-form-again-empties-it.md` |
| Delete | `_sphinx_ai_assistant/deleting-a-model-cannot-be-undone.md`, `_sphinx_ai_assistant/deleting-the-active-model-selects-a-test-model.md`, `_sphinx_ai_assistant/focus-is-lost-when-the-pressed-button-disappears.md` |
| Reset, Edited (a site model that was edited) | not tested: not reached in this audit |
| External link of a model | not tested: no model of the test proxy has one |
| Add model: open, empty, wrong ID | ok |
| Fields of the form | `_sphinx_ai_assistant/fields-of-the-model-form-have-no-names.md`, `_sphinx_ai_assistant/opening-the-model-form-again-empties-it.md` |
| Own metadata: add, remove, badge | not tested: not reached in this audit |
| + Add model | `_sphinx_ai_assistant/profile-not-stored-is-not-said.md`, `_sphinx_ai_assistant/own-model-is-forgotten-after-a-reload.md` |
| Cancel | ok |
| Saved custom models: × | not tested: the same as Delete by its code, not pressed |
| Revert | `_sphinx_ai_assistant/deleting-a-model-cannot-be-undone.md`, `_sphinx_ai_assistant/deleting-the-active-model-selects-a-test-model.md` |
| Customize (model) | ok |
| Effort: five levels | `_sphinx_ai_assistant/effort-and-thinking-are-shown-where-they-do-nothing.md` |
| Customize effort: rename, empty name, remove, Cancel, Save | `_sphinx_ai_assistant/focus-is-lost-when-the-pressed-button-disappears.md` |
| Effort presets, Add effort level | not tested: not reached in this audit |
| Extended reasoning | `_sphinx_ai_assistant/effort-and-thinking-are-shown-where-they-do-nothing.md` |
| Token budget | not tested: needs a budget mapping |
| Customize Thinking: Claude · Adaptive, Save | ok |
| Customize Thinking: other presets, own fields, Reset | not tested: not reached in this audit |
| Coming soon: four lines | `_sphinx_ai_assistant/effort-and-thinking-are-shown-where-they-do-nothing.md` |
| A model the proxy refuses | ok |

## Suggestions

- Choosing first, managing second: the sheet opens with search and list; add, edit, hide and revert are behind one
  **Manage models**. 160 controls are in the sheet today, hidden ones included.
  Source: https://www.nngroup.com/articles/progressive-disclosure/
- One row for filters: the providers. "Search in" (six buttons) is not needed when the search looks at everything, which
  it does by default. Source: UI_DESIGN.md, rule 3
- Real models first; test models in a group "For testing" at the end, a model that is not available last. Today it is the
  first row of the list. Source: the rule "Test models never replace a real one" in `_getActiveModelId`
- **Hide** with an eye for a model of the site, **Delete** with a bin for an own one, instead of a flame for both.
  Source: UI_DESIGN.md, rules 1 and 2
- Radio buttons of 13 px: the whole row is the target already, so the circle can be the usual check mark at the end of
  the row. Source: https://www.w3.org/TR/WCAG22/#target-size-minimum
