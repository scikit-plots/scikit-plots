# UI audit: assistant-endpoints

- Commit: `1f2297407f569daea45bb0cc3dcd16d6740c224d`
- Sites and windows: main, learn / desktop; learn / phone (layout and the add form only)
- Controls: 25 in the code, 23 used

| Control | Result |
|---|---|
| Open and close the sheet: button, ×, Escape | `_sphinx_ai_assistant/endpoint-sheet-stops-following-after-closing.md` |
| Choose a profile by mouse and by arrow keys | `_sphinx_ai_assistant/choosing-a-profile-drops-typed-text.md` |
| Show URLs on a card | `_sphinx_ai_assistant/profile-cards-keep-old-values.md` |
| Delete profile | `_sphinx_ai_assistant/endpoint-sheet-stops-following-after-closing.md`, `_sphinx_ai_assistant/focus-is-lost-when-the-pressed-button-disappears.md` |
| Display: Simple, Advanced | ok |
| Base endpoint and dataset fields, their copy buttons | `_sphinx_ai_assistant/choosing-a-profile-drops-typed-text.md` |
| Save simple profile | `_sphinx_ai_assistant/simple-save-deletes-the-routes.md`, `_sphinx_ai_assistant/endpoint-sheet-stops-following-after-closing.md` |
| Save routing | `_sphinx_ai_assistant/saved-routing-is-not-confirmed.md`, `_sphinx_ai_assistant/profile-cards-keep-old-values.md` |
| Test connection | ok |
| Check one endpoint | ok |
| Copy one endpoint | ok |
| Open one endpoint in a new tab | ok |
| Test AI Learn publication | `_sphinx_ai_assistant/publication-test-stays-for-another-profile.md` |
| Switches: streaming, remember, current page, page events | ok |
| Open contribution sheet | ok |
| Dataset links and Refresh | not tested: they lead to Hugging Face, which the local build cannot reach |
| Add custom profile, simple form | `_sphinx_ai_assistant/wrong-address-gives-an-empty-message.md`, `_sphinx_ai_assistant/double-press-adds-a-profile-twice.md`, `_sphinx_ai_assistant/profile-not-stored-is-not-said.md`, `_sphinx_ai_assistant/key-preview-is-not-the-key.md` |
| Add custom profile, advanced form and own key | ok |
| Share token field | not tested: the three sites do not allow tokens in the browser |
| Compare Profiles | ok |
| Copy JSON to clipboard | ok |
| Download JSON file | ok |
| Import profiles from JSON, Ctrl+Enter, Clear | `_sphinx_ai_assistant/import-replaces-a-profile-in-use.md`, `_sphinx_ai_assistant/import-does-not-say-what-was-refused.md` |
| Clear all custom profiles | `_sphinx_ai_assistant/endpoint-sheet-stops-following-after-closing.md` |
| conf.py helper and its three forms | `_sphinx_ai_assistant/conf-helper-shows-another-form.md` |

## Suggestions

- What only the owner of a site needs (publication test, dataset storage, token types, `conf.py` helper) goes into one
  closed part, "For site owners". A reader who looks for the switches passes it all today. Source: UI_DESIGN.md, rule 3
- One view of what a profile can do. The chips on the cards, the table of resolved endpoints and the comparison table say
  the same three times. Source: UI_DESIGN.md, rule 3
- The table under **Advanced**: words beside or instead of ⎘, ↗ and ⬤, and the parts of a route below each other, as #1432
  did for the list. On 2026-12-25 (`05fd59ec`) it was 768 px wide in 292 px, on a phone 704 in 322, and 18 letters of an
  address could be read. Source: UI_DESIGN.md, rule 2
- Larger targets: **Show URLs** is 20 px high, **Delete profile** 20 px wide, the switches 21 px high, measured on both
  window sizes. Source: UI_DESIGN.md, rule 6
- "Dataset write token type: Unknown" stands beside a green "Detected" (`_renderTokenRow`). Say "Not declared", as the row
  above does. Source: UI_DESIGN.md, "true" comes first
