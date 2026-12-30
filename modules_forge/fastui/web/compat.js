/* The functions that event handlers and extension scripts call by name.
 *
 * They were written against the classic page. Each one here does the same job
 * on this page's values; none of them watches the page or polls.
 */
"use strict";

var opts = {};
var localization = {};
var titles = {};
var desiredCheckpointName = null, desiredVAEName = 0;
var txt2img_gallery, img2img_gallery;

const gradioApp = () => document;
window.args_to_array = Array.from;
window.gradio_config = {components: []};

// ---------------------------------------------------------------- callbacks

const callbacks = {update: [], after: [], loaded: [], tab: [], options: [], available: []};
const fire = (list, arg) => list.forEach(f => F.guard("script callback", () => f(arg)));
function onUiUpdate(f) {
    callbacks.update.push(f);
}
function onAfterUiUpdate(f) {
    callbacks.after.push(f);
}
let loaded = false;
function onUiLoaded(f) {
    if (loaded) setTimeout(f);          // a script that came later
    else callbacks.loaded.push(f);
}
function onUiTabChange(f) {
    callbacks.tab.push(f);
}
function onOptionsChanged(f) {
    callbacks.options.push(f);
}
function onOptionsAvailable(f) {
    if (Object.keys(opts).length) f();
    else callbacks.available.push(f);
}
let updateDue = false;
/** Scripts hear about new elements when something was built, once per batch. */
F.scriptsUpdate = function() {
    if (updateDue || !callbacks.update.length && !callbacks.after.length) return;
    updateDue = true;
    setTimeout(() => {
        updateDue = false;
        fire(callbacks.update, []);
        fire(callbacks.after);
    }, 60);
};
F.scriptsLoaded = () => {
    loaded = true;
    fire(callbacks.loaded);
};
F.setOptions = function(json) {
    let next;
    try {
        next = JSON.parse(json);
    } catch (e) {
        return;
    }
    const first = !Object.keys(opts).length;
    opts = window.opts = next;
    if (first) fire(callbacks.available);
    fire(callbacks.options);
    F.onOptions?.();
    // The Settings tab: put in what changed elsewhere, but not over an edit that is not applied yet.
    for (const c of F.C.values()) {
        const key = /^setting_(.+)/.exec(c.props.elem_id || "")?.[1];
        if (!key || !KEEP.has(c.type) || !Object.hasOwn(opts, key)) continue;
        if (same(c.value, c.initial) && !same(c.value, opts[key])) F.set(c.id, opts[key]);
        if (same(c.value, opts[key])) c.initial = c.value;
    }
};

// ---------------------------------------------------------------- small helpers

function randomId() {
    return "task(" + Math.random().toString(36).slice(2, 7) + Math.random().toString(36).slice(2, 7) + Math.random().toString(36).slice(2, 7) + ")";
}
function localGet(k, def) {
    return F.guard("read storage", () => localStorage.getItem(k)) ?? def;
}
function localSet(k, v) {
    F.guard("write storage", () => localStorage.setItem(k, v));
}
function localRemove(k) {
    F.guard("write storage", () => localStorage.removeItem(k));
}
function updateInput(t) {
    t.dispatchEvent(new Event("input", {bubbles: true}));
    if (t.type === "checkbox" || t.type === "radio") t.dispatchEvent(new Event("change", {bubbles: true}));
}
const onEditTimers = {};
function onEdit(id, el, ms, f) {
    const edited = () => {
        clearTimeout(onEditTimers[id]);
        onEditTimers[id] = setTimeout(f, ms);
    };
    el.addEventListener("input", edited);
    return edited;
}
window.forgeTimer = {setTimeout: (...a) => setTimeout(...a), clearTimeout: t => clearTimeout(t), setInterval: (...a) => setInterval(...a), clearInterval: t => clearInterval(t)};
window.forgeNotify = {
    info: m => F.toast(m, "info"), warn: (m, o) => F.toast(m, "warning", o), error: m => F.toast(m, "error"), success: m => F.toast(m, "info"), dismiss() {},
};
function requestGet(url, data, ok, bad) {
    F.api("/" + url.replace(/^\.?\//, "") + "?" + new URLSearchParams(data), {patience: 5000}).then(ok, bad || (() => {}));
}
const setupAllResizeHandles = () => EMPTY;
const inputAccordionChecked = () => {};         // the section's own header follows its value
const onReplacerLoaded = () => {};

// ---------------------------------------------------------------- tabs

const TABS = () => F.comp("tabs");
/** Open a top tab, and wait until the server has built what is in it. */
F.openTab = async function(name) {
    TABS().ui.select(name);
    await F.build(name);
};
const building = new Map();
/** Make sure a tab's controls and handlers exist, without showing it. */
F.build = function(name) {
    const id = F.byName.get(name);
    if (id == null) return Promise.resolve();
    if (!building.has(id)) {
        building.set(id, F.emit(id, "select", {index: 0, value: name}).then(oks => {
            if (oks.includes(false)) building.delete(id);       // the next visit tries again
        }));
    }
    return building.get(id);
};
F.forgetBuilt = () => building.clear();

function switch_to_txt2img() {
    F.openTab("tab_txt2img");
    return Array.from(arguments);
}
function switch_to_img2img_tab(n) {
    F.openTab("tab_img2img").then(() => F.comp("mode_img2img")?.ui?.select(n));
}
function switch_to_img2img() {
    switch_to_img2img_tab(0);
    return Array.from(arguments);
}
function switch_to_sketch() {
    switch_to_img2img_tab(1);
    return Array.from(arguments);
}
function switch_to_inpaint() {
    switch_to_img2img_tab(2);
    return Array.from(arguments);
}
function switch_to_inpaint_sketch() {
    switch_to_img2img_tab(3);
    return Array.from(arguments);
}
function switch_to_extras() {
    F.openTab("tab_extras");
    return Array.from(arguments);
}
const get_tab_index = name => Math.max(0, F.comp(name)?.ui?.index?.() ?? 0);
function create_tab_index_args(name, args) {
    const r = Array.from(args);
    r[0] = get_tab_index(name);
    return r;
}
function get_img2img_tab_index() {
    const r = Array.from(arguments);
    r.splice(-2);
    r[0] = get_tab_index("mode_img2img");
    return r;
}
const get_uiCurrentTab = () => document.querySelector("#tabs > .tab-wrapper button.selected");
const get_uiCurrentTabContent = () => TABS()?.ui?.tab?.panel ?? null;
F.currentTab = () => TABS()?.ui?.tab?.t.props.elem_id || "";

// ---------------------------------------------------------------- galleries

F.currentGallery = () => [...F.C.values()].find(c => c.type === "gallery" && c.el?.offsetParent && /_gallery$/.test(c.props.elem_id || ""));
const selected_gallery_index = () => F.currentGallery()?.sel ?? -1;
const selected_gallery_index_id = box => F.comp(box.replace(/_container$/, ""))?.sel ?? -1;
const all_gallery_buttons = () => [...F.currentGallery()?.el.querySelectorAll(".gcell") || EMPTY];
const selected_gallery_button = () => all_gallery_buttons().find(x => x.classList.contains("selected")) ?? null;
const gallery_container_buttons = box => document.querySelectorAll(`#${box} .gcell`);
function extract_image_from_gallery(g) {
    if (!g?.length) return [null];
    const i = selected_gallery_index();
    return [[g[i < 0 || i >= g.length ? 0 : i]]];
}
const attachGalleryListeners = name => document.getElementById(name + "_gallery");     // F.onGallery does it for all

// ---------------------------------------------------------------- prompts

function recalculate_prompts_txt2img() {
    F.countTokens("txt2img");
    return Array.from(arguments);
}
function recalculate_prompts_img2img() {
    F.countTokens("img2img");
    return Array.from(arguments);
}
const recalculate_prompts_inpaint = recalculate_prompts_img2img;
function update_txt2img_tokens(...a) {
    F.countTokens("txt2img");
    return a.length === 2 ? a[0] : a;
}
function update_img2img_tokens(...a) {
    F.countTokens("img2img");
    return a.length === 2 ? a[0] : a;
}
const confirm_clear_prompt = (p, n) => confirm("Delete prompt?") ? ["", ""] : [p, n];
const ask_for_style_name = (_, p, n) => [prompt("Style name:"), p, n];
function setRandomSeed(name) {
    F.setByName(name, -1, "script");
    return [];
}
function switchWidthHeight(tab) {
    const w = F.value(tab + "_width"), h = F.value(tab + "_height");
    F.setByName(tab + "_width", h, "script");
    F.setByName(tab + "_height", w, "script");
    return [];
}
function onCalcResolutionHires(enable, width, height, scale, x, y) {
    const old = opts.use_old_hires_fix_width_height;
    const dim = (name, on) => document.getElementById(name)?.classList.toggle("inactive", !!on);
    const row = document.getElementById("txt2img_hires_fix_row2");
    if (row) row.style.display = old ? "none" : "";
    dim("txt2img_hr_scale", old || x > 0 || y > 0);
    dim("txt2img_hr_resize_x", old || x == 0);
    dim("txt2img_hr_resize_y", old || y == 0);
    return [enable, width, height, scale, x, y];
}
function currentImg2imgSourceResolution(w, h, r) {
    for (const el of document.querySelectorAll("#mode_img2img .tabitem :is(img, canvas)")) {
        if (!el.offsetParent) continue;
        const cw = el.naturalWidth || el.width, ch = el.naturalHeight || el.height;
        if (cw > 1 && ch > 1) return [cw, ch, r];
    }
    return [0, 0, r];
}
function updateImg2imgResizeToTextAfterChangingImage() {
    setTimeout(() => F.click("img2img_update_resize_to"), 500);
    return [];
}

// ---------------------------------------------------------------- generating

function create_submit_args(args) {
    const r = Array.from(args);
    // the previous results are handed in after the inputs; they are not sent back
    if (Array.isArray(r[r.length - 4])) return r.slice(0, -4);
    if (Array.isArray(r[r.length - 3])) return r.slice(0, -3);
    return r;
}
function setSubmitButtonsVisibility(tab, interrupt, skip, interrupting) {
    F.busy(tab, interrupting ? "interrupting" : interrupt ? "busy" : "idle");
}
const showSubmitButtons = (tab, show) => F.busy(tab, show ? "idle" : "busy");
const showSubmitInterruptingPlaceholder = tab => F.busy(tab, "interrupting");
const currentTask = tab => F.taskOn(tab);       // the picture that Interrupt and Skip there are about
const showRestoreProgressButton = () => {};     // picking a run up again is automatic here
function submitFor(tab, args) {
    const id = randomId(), r = Array.from(args);
    showSubmitButtons(tab, false);
    requestProgress(id, tab + "_gallery_container", tab + "_gallery", () => showSubmitButtons(tab, true));
    r[0] = id;
    return r;
}
function submit() {
    return submitFor("txt2img", arguments);
}
function submit_img2img() {
    return submitFor("img2img", arguments);
}
function submit_extras() {
    return submitFor("extras", arguments);
}
function submit_txt2img_upscale() {
    const at = selected_gallery_index(), r = submitFor("txt2img", arguments);
    r[2] = at;
    return r;
}
const restoreProgressTxt2img = () => localGet("txt2img_task_id");
const restoreProgressImg2img = () => localGet("img2img_task_id");
function modelmerger() {
    const id = randomId(), r = Array.from(arguments);
    requestProgress(id, "modelmerger_results_panel", null, () => {});
    r[0] = id;
    return r;
}

// ---------------------------------------------------------------- checkpoints, popups, restart

function selectCheckpoint(name) {
    desiredCheckpointName = name;
    F.click("change_checkpoint");
}
function selectVAE(v) {
    desiredVAEName = v;
}
function closePopup() {
    const box = document.getElementById("popup");
    if (box.hidden) return;
    box.hidden = true;
    const inner = box.querySelector(".gpopup-inner"), el = inner.firstElementChild;
    if (el?.home) el.home.replaceWith(el);      // it goes back where the graph put it
    else inner.replaceChildren();
}
function popup(el) {
    closePopup();
    const box = document.getElementById("popup");
    if (el.isConnected) {
        el.home = document.createComment("popup");
        el.replaceWith(el.home);
    }
    box.querySelector(".gpopup-inner").replaceChildren(el);
    box.hidden = false;
}
const popupId = id => {
    const el = document.getElementById(id);
    if (el) popup(el);
};
function restart_reload() {
    F.save();
    F.banner("Forge is restarting\u2026");
    F.waitForRestart();
    return [];
}
function download_localization() {
    const text = {};
    for (const c of F.C.values()) if (c.props.label) text[c.props.label] = "";
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(text, null, 4)], {type: "application/json"}));
    a.download = "localization.json";
    a.click();
}

// ---------------------------------------------------------------- extensions tab

const boxes = sel => [...document.querySelectorAll("#extensions " + sel)];
const extensionNames = (kind, on) => boxes("input[type=checkbox]").filter(x => x.name.startsWith(kind) && x.checked === on).map(x => x.name.slice(kind.length));
function extensions_apply(_d, _u, all) {
    if (!boxes("input[type=checkbox]").length) throw Error("The extension list has not loaded yet.");
    const r = [JSON.stringify(extensionNames("enable_", false)), JSON.stringify(extensionNames("update_", true)), all];
    restart_reload();
    return r;
}
function extensions_check() {
    boxes(".extension_status").forEach(x => x.textContent = "Loading...");
    const id = randomId();
    requestProgress(id, "extensions_installed_html", null, () => {});
    return [id, JSON.stringify(extensionNames("enable_", false))];
}
function install_extension_from_index(button, url) {
    button.disabled = true;
    button.value = "Installing...";
    F.setByName("extension_to_install", url, "script");
    F.click("install_extension_button");
}
function config_state_confirm_restore(_, name, kind) {
    if (name === "Current") return [false, name, kind];
    const what = kind === "extensions" ? "all saved extension versions" : kind === "webui" ? "the webui version" : "the webui version and all saved extension versions";
    const yes = confirm(`Are you sure you want to restore from this state?\nThis will reset ${what}.`);
    if (yes) restart_reload();
    return [yes, name, kind];
}
function toggle_all_extensions(e) {
    boxes(".extension_toggle").forEach(x => x.checked = e.target.checked);
}
function toggle_extension() {
    document.querySelector("#extensions .all_extensions_toggle").checked = boxes(".extension_toggle").every(x => x.checked);
}

// ---------------------------------------------------------------- network cards (see networks.js)

const extraNetworksUnrelatedTabSelected = () => {};
const extraNetworksTabSelected = () => {};
const applyExtraNetworkFilter = () => {};
const extraNetworksRefreshSingleCard = page => F.reloadCards?.(page.replace(/ /g, "_"));
const clickLoraRefresh = () => F.filterCards?.();
