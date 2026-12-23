from ..._paths import RUNTIME_ROOT
from pathlib import Path

ROOT = RUNTIME_ROOT
JS = (ROOT / "_static" / "ai-assistant.js").read_text(encoding="utf-8")
CSS = (ROOT / "_static" / "ai-assistant.css").read_text(encoding="utf-8")
INIT = (ROOT / "__init__.py").read_text(encoding="utf-8")
# What happens when somebody speaks runs in test_microphone.mjs.


def test_picker_is_radiogroup_with_real_radio_buttons():
    # Scope the ARIA-role contract to the microphone picker. Other independent
    # menus (for example Run 171's quick model chooser) may correctly use
    # menuitemradio without weakening the microphone source manager.
    build_start = JS.index("function _buildMicHoverPopup")
    refresh_start = JS.index("function _refreshMicDeviceList")
    refresh_end = JS.index("// ── Speech recognition", refresh_start)
    body = JS[build_start:refresh_start] + JS[refresh_start:refresh_end]
    assert "devList.setAttribute('role', 'radiogroup')" in body
    assert "document.createElement('button')" in body
    assert "item.setAttribute('role', 'radio')" in body
    assert "item.setAttribute('tabindex', dev.deviceId === effectiveId ? '0' : '-1')" in body
    assert "role', 'menuitemradio'" not in body


def test_popup_refresh_does_not_prompt_for_microphone():
    start = JS.index("function _refreshMicDeviceList")
    end = JS.index("// ── Speech recognition", start)
    body = JS[start:end]
    assert "_enumMicDevices" in body
    assert ".getUserMedia(" not in body
    assert "Opening/pinning the popup" in body


def test_permission_prompt_requires_explicit_allow_action():
    assert "ai-assistant-mic-perm-allow" in JS
    assert "Allow microphone and show available devices" in JS
    assert "navigator.mediaDevices.getUserMedia({ audio: true })" in JS


def test_space_shortcut_is_configurable_from_sphinx():
    assert '"panelMicSpaceShortcut": _cfg_bool(' in INIT
    assert '"ai_assistant_panel_mic_space_shortcut", True' in INIT
    assert 'app.add_config_value("ai_assistant_panel_mic_space_shortcut", True, "html")' in INIT


def test_keyboard_shortcut_sheet_documents_microphone_controls():
    assert "sectionTitle('Microphone')" in JS
    assert "shortcutRow('Hold to speak', ['Space']" in JS


def test_css_resets_radio_buttons_and_styles_capability():
    assert ".ai-assistant-mic-device-item {" in CSS
    assert "width: 100%;" in CSS
    assert "background: transparent;" in CSS
    assert '.ai-assistant-mic-device-item[aria-checked="true"] {' in CSS
    assert "box-shadow: inset 0 0 0 1px" in CSS
    assert ".ai-assistant-mic-device-capability" in CSS
    assert ".ai-assistant-mic-perm-allow" in CSS
