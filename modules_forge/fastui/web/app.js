/* The page itself: start-up, messages, header, prompts, viewer, presets, keys. */
"use strict";

const $ = id => document.getElementById(id);

// ---------------------------------------------------------------- messages

F.toast = function(text, level = "info", {id, timeout, buttons, onClose} = {}) {
    const box = $("toasts");
    const same = [...box.children].find(t => id ? t.dataset.id === id : t.dataset.text === text);
    if (id && !text) return same?.remove();
    if (id && same && !buttons) {           // the same note with newer words: no new entrance
        same.className = "toast " + level;
        same.dataset.text = text;
        same.querySelector(".words").innerHTML = F.markdown(text);
        same.stay(timeout);
        return same;
    }
    same?.remove();
    const t = F.make("div", "toast " + level);
    t.dataset.text = text;
    if (id) t.dataset.id = id;
    t.setAttribute("role", level === "error" ? "alert" : "status");
    const words = F.make("div", "words");
    words.innerHTML = F.markdown(text);
    t.append(words);
    for (const b of buttons || EMPTY) {
        const e = F.make("button", "gbtn sm" + (b.primary ? " primary" : ""), b.label);
        e.type = "button";
        e.addEventListener("click", () => {
            t.remove();
            b.onClick?.();
        });
        t.append(e);
    }
    const x = F.make("button", "x", "\u2715");
    x.type = "button";
    x.setAttribute("aria-label", "Dismiss");
    const leave = () => {
        t.classList.add("leaving");
        setTimeout(() => t.remove(), 200);
    };
    x.addEventListener("click", () => {
        leave();
        onClose?.();
    });
    t.append(x);
    box.prepend(t);                         // the newest is on top
    const old = [...box.children].slice(5).filter(e => !e.dataset.waits);        // a question stays until it is answered
    old.forEach(e => e.remove());
    let ends = 0;
    t.stay = ms => {
        clearTimeout(ends);
        ms ??= level === "error" ? 15000 : 6000;
        if (ms) ends = setTimeout(leave, ms);
    };
    t.stay(timeout);
    return t;
};
/** Something a run waits to be told: the first button says yes, the second (or closing it) no. */
F.question = function(id, text, [yes, no]) {
    const tell = answer => F.api("/fastui/answer", {body: {id, yes: answer}, patience: 60000})
        .then(r => r.ok || F.toast("That question is no longer open. Start again if you still want it.", "warning"))
        .catch(e => F.toast("Your answer did not arrive: " + e.message, "error"));
    const t = F.toast(text, "warning", {id, timeout: 0, onClose: () => tell(false), buttons: [
        {label: yes, primary: true, onClick: () => tell(true)},
        {label: no, onClick: () => tell(false)},
    ]});
    t.dataset.waits = "1";
    t.setAttribute("role", "alertdialog");
};
F.banner = function(text) {
    $("banner").hidden = !text;
    $("banner").textContent = text || "";
};

// ---------------------------------------------------------------- tooltips

let tipTimer = 0;
const tipFor = el => {
    const own = el.closest("[data-tip]");
    if (own) return own.dataset.tip;
    const b = el.closest("button, .lab, .radio span, option");
    const key = b?.textContent.trim();
    return key && Object.hasOwn(titles, key) ? titles[key] : "";
};
document.addEventListener("pointerover", e => {
    clearTimeout(tipTimer);
    const tip = $("tip");
    tip.hidden = true;
    if (e.pointerType === "touch" || !(e.target instanceof Element)) return;
    const text = tipFor(e.target);
    if (!text) return;
    tipTimer = setTimeout(() => {
        if (!e.target.isConnected) return;
        const r = (e.target.closest("[data-tip], button, .lab") || e.target).getBoundingClientRect();
        tip.textContent = text;
        tip.hidden = false;
        const w = tip.offsetWidth, h = tip.offsetHeight;
        tip.style.left = Math.max(6, Math.min(innerWidth - w - 6, r.left + r.width / 2 - w / 2)) + "px";
        tip.style.top = (r.top > h + 10 ? r.top - h - 6 : r.bottom + 6) + "px";
    }, 350);
});
document.addEventListener("pointerdown", () => {
    clearTimeout(tipTimer);
    $("tip").hidden = true;
}, true);

// ---------------------------------------------------------------- header

const gb = mb => (mb / 1024).toFixed(1) + " GB";
const setText = (id, text) => {
    const e = $(id);
    if (e && e.textContent !== text) e.textContent = text;
};
function headerSummary() {
    const bar = $("quicksettings");
    if (!bar) return;
    const parts = (F.value("forge_vae_te") || EMPTY).length;
    setText("fh_parts_sum", parts ? parts + " selected" : "Built into the model");
    const level = String(F.value("forge_boost_level") || "Off").split(":")[0];
    bar.classList.toggle("fh-boost-off", level === "Off");
    bar.dataset.mode = F.value("forge_ui_preset") || "";
    // sections that cannot work with this kind of model are not shown: see style.css
    document.documentElement.dataset.model = bar.dataset.mode === "flux" ? "flow" : "unet";
    const gpu = F.comp("forge_gpu_weights"), meter = bar.querySelector(".fh-meter");
    if (gpu && isShown(gpu) && gpu.props.maximum) {
        const used = Number(gpu.value), total = Number(gpu.props.maximum);
        setText("fh_mem_sum", `${gb(used)} model, ${gb(total - used)} free`);
        setText("fh_mem_split", `${gb(used)} for the model, ${gb(total - used)} for the image`);
        const low = $("fh_mem_low");
        if (low) low.hidden = total - used >= Math.min(512, total * 0.05);
        if (meter) meter.firstElementChild.style.width = 100 * used / total + "%";
    } else setText("fh_mem_sum", "Speed boost: " + level.toLowerCase());
    if (meter) meter.style.visibility = gpu && isShown(gpu) ? "" : "hidden";
}
async function recentRuns() {
    const body = $("fh_runs");
    if (!body?.offsetParent) return;
    const runs = await F.api("/internal/recent-runs", {patience: 0}).catch(() => null);
    if (!runs) return;
    body.replaceChildren(...runs.map(r => {
        const tr = F.make("tr");
        const kept = gb(r.kept) + (r.raised ? `, raised by ${Math.round(r.kept - r.setting)} MB` : ", your setting");
        for (const t of [r.size, kept, `${gb(r.peak)} of ${gb(r.total)}`]) tr.insertCell().textContent = t;
        return tr;
    }));
    if (!runs.length) body.insertRow().insertCell().textContent = "No images made since Forge started.";
}
const openPanel = () => document.querySelector("#quicksettings .fh-shown");
function closePanel(focus) {
    const w = openPanel();
    if (!w) return false;
    w.classList.remove("fh-shown");
    const b = w.querySelector(".fh-open");
    b?.setAttribute("aria-expanded", "false");
    if (focus) b?.focus();
    return true;
}
document.addEventListener("click", e => {
    const b = e.target.closest?.("#quicksettings .fh-open");
    if (b) {
        const w = b.closest(".fh-wrap"), was = w.classList.contains("fh-shown");
        closePanel();
        if (was) return;
        w.classList.add("fh-shown");
        b.setAttribute("aria-expanded", "true");
        const pop = w.querySelector(".fh-pop");
        pop.style.left = "";
        const over = pop.getBoundingClientRect().right - (document.documentElement.clientWidth - 12);
        if (over > 0) pop.style.left = -over + "px";
        recentRuns();
        return;
    }
    const tune = e.target.closest?.("#quicksettings .fh-tune-toggle");
    if (tune) tune.setAttribute("aria-expanded", String($("quicksettings").classList.toggle("fh-tuning")));
    if (e.target.closest?.("#request_notifications")) window.Notification?.requestPermission();
});
document.addEventListener("pointerdown", e => {
    const w = openPanel();
    if (w && !w.contains(e.target) && !e.target.closest(".dd-list")) closePanel();
});

// ---------------------------------------------------------------- reacting to values

const HEADER = new Set(["forge_vae_te", "forge_boost_level", "forge_gpu_weights", "forge_ui_preset"]);
F.onValue = function(c) {
    const name = c.props.elem_id;
    if (!name) return;
    if (HEADER.has(name)) headerSummary();
    if (name === "forge_ui_preset") F.filterCards();
    else if (name === "settings_json") F.setOptions(c.value);
    else if (name === "settings_search") searchSettings(c.value);
    else if (/^(txt|img)2img_(neg_)?prompt$/.test(name)) F.countTokens(name.slice(0, 7));
};

const tokenTimers = {};
F.countTokens = function(tab) {
    if (opts.disable_token_counters) return;
    clearTimeout(tokenTimers[tab]);
    tokenTimers[tab] = setTimeout(() => {
        F.click(tab + "_token_button");
        F.click(tab + "_negative_token_button");
    }, 700);
};

function searchSettings(text) {
    const s = F.comp("settings"), q = String(text || "").trim().toLowerCase();
    if (!s?.ui?.showAll) return;
    s.ui.showAll(!!q);
    for (const e of s.el.querySelectorAll(":scope > .tabitem > .column > *")) e.classList.toggle("no-match", !!q && !e.textContent.toLowerCase().includes(q));
}
document.addEventListener("click", e => e.target.closest?.("#settings_show_all_pages") && F.comp("settings")?.ui?.showAll(true));

/** Small arrangements the graph does not describe. */
F.onMounted = function() {
    for (const tab of ["txt2img", "img2img"]) {
        for (const [counter, box] of [["token_counter", "prompt"], ["negative_token_counter", "neg_prompt"]]) {
            const c = $(`${tab}_${counter}`), p = $(`${tab}_${box}`);
            if (c && p && c.parentNode !== p) p.append(c);
        }
    }
    for (const row of document.querySelectorAll(".resize-handle-row:not([data-split])")) splitRow(row);
    headerSummary();
    settingNotes();
    F.scriptsUpdate();
};
function splitRow(row) {
    const parts = [...row.children].filter(x => x instanceof HTMLElement);
    if (parts.length !== 2) return;
    const key = "fastui.split." + (parts[0].id || "row"), bar = F.make("div", "splitter");
    row.dataset.split = "";
    parts[0].after(bar);
    const set = p => row.style.setProperty("--left", p + "%");
    if (localGet(key)) set(localGet(key));
    bar.addEventListener("pointerdown", e => {
        e.preventDefault();
        bar.setPointerCapture(e.pointerId);
        const r = row.getBoundingClientRect();
        let p = null;
        bar.onpointermove = m => set(p = Math.round(1000 * Math.min(0.8, Math.max(0.2, (m.clientX - r.left) / r.width))) / 10);
        bar.onpointerup = () => {
            bar.onpointermove = null;
            if (p) localSet(key, p);
        };
    });
    bar.addEventListener("dblclick", () => {
        row.style.removeProperty("--left");
        localRemove(key);
    });
}

F.onTab = function(tabs, tab) {
    if (tabs.props.elem_id !== "tabs") return F.noteTab(tabs, tab);
    F.guard("note tab", () => sessionStorage.setItem(F.key("tab"), tab.props.elem_id));
    if (/downloader/i.test(tab.props.elem_id || "") && !F.lookedForModels) {
        F.lookedForModels = true;
        F.click("model_downloader_refresh_top");
    }
    fire(callbacks.tab);
};

// ---------------------------------------------------------------- the viewer

let view = null;            // {c, i}
F.onGallery = function(c) {
    const m = /^(txt2img|img2img|extras)_gallery$/.exec(c.props.elem_id || "");
    if (m && m[1] !== "extras") F.click(m[1] + "_generation_info_button");
};
F.lightbox = function(c, i) {
    if (opts.js_modal_lightbox === false) return;
    view = {c, i};
    const items = c.value || EMPTY, x = items[i];
    if (!x) return closeView();
    const file = x.image || x.video || x;
    $("modalImage").src = F.fileUrl(file);
    zoom.set(1);
    $("lightboxModal").querySelectorAll(".modalPrev, .modalNext").forEach(b => b.hidden = items.length < 2);
    $("modal_save").hidden = !/^(txt|img)2img_gallery$/.test(c.props.elem_id || "");
    openView();
};
/** The picture that is still being made; it is followed as it changes. */
F.viewPreview = function(c, src) {
    if (opts.js_modal_lightbox === false) return;
    view = {c, i: 0, live: true};
    $("modalImage").src = src;
    zoom.set(1);
    $("lightboxModal").querySelectorAll(".modalPrev, .modalNext, #modal_save").forEach(b => b.hidden = true);
    openView();
};
function openView() {
    const box = $("lightboxModal");
    markLive();
    if (!box.hidden) return;
    box.hidden = false;
    $("modalImage").classList.toggle("modalImageFullscreen", opts.js_modal_lightbox_initially_zoomed !== false);
    box.focus();
}
const markLive = () => $("modal_live").setAttribute("aria-pressed", String(!!(view?.live || opts.js_live_preview_in_modal_lightbox)));
const closeView = () => {
    $("lightboxModal").hidden = true;
    view = null;
};
// Scroll to zoom around the pointer, drag to move, double-click to fit again.
const zoom = {
    scale: 1, x: 0, y: 0,
    set(scale, x, y) {
        Object.assign(this, scale > 1 ? {scale, x, y} : {scale: 1, x: 0, y: 0});
        Object.assign($("modalImage").style, {transformOrigin: "0 0", transform: this.scale > 1 ? `translate(${this.x}px, ${this.y}px) scale(${this.scale})` : "", cursor: this.scale > 1 ? "grab" : ""});
    },
};
$("modalImage").addEventListener("wheel", e => {
    e.preventDefault();
    const r = $("modalImage").getBoundingClientRect(), next = Math.min(8, Math.max(1, zoom.scale * (e.deltaY < 0 ? 1.15 : 1 / 1.15))), k = next / zoom.scale;
    zoom.set(next, zoom.x - (e.clientX - r.left) * (k - 1), zoom.y - (e.clientY - r.top) * (k - 1));
}, {passive: false});
$("modalImage").addEventListener("pointerdown", e => {
    const img = $("modalImage"), {x, y} = zoom;
    zoom.moved = false;
    if (zoom.scale === 1 || e.button) return;
    e.preventDefault();
    img.setPointerCapture(e.pointerId);
    img.onpointermove = m => {
        zoom.moved ||= Math.abs(m.clientX - e.clientX) + Math.abs(m.clientY - e.clientY) > 3;
        zoom.set(zoom.scale, x + m.clientX - e.clientX, y + m.clientY - e.clientY);
    };
    img.onpointerup = img.onpointercancel = () => img.onpointermove = null;
});
$("modalImage").addEventListener("dblclick", () => zoom.set(1));
const turn = by => {
    const n = view?.c.value?.length;
    if (!n) return;
    const i = (view.i + by + n) % n;
    view.c.ui.select(i);
    F.lightbox(view.c, i);
};
const VIEW = {
    modal_close: closeView, modal_prev: () => turn(-1), modal_next: () => turn(1),
    modal_zoom: () => $("modalImage").classList.toggle("modalImageFullscreen"),
    modal_tile: () => {
        const on = $("lightboxModal").classList.toggle("tiled");
        $("lightboxModal").style.backgroundImage = on ? `url("${$("modalImage").src}")` : "";
    },
    modal_live: () => {
        const on = $("modal_live").getAttribute("aria-pressed") !== "true";
        view.live = false;
        opts.js_live_preview_in_modal_lightbox = on;
        markLive();
    },
    modal_save: () => F.click("save_" + view.c.props.elem_id.slice(0, 7)),
};
document.addEventListener("click", e => {
    const box = e.target.closest?.("#lightboxModal");
    if (!box) return;
    const act = e.target.closest("[data-view]")?.dataset.view;
    if (!act && e.target.id === "modalImage" && (zoom.moved || zoom.scale > 1)) return;
    (VIEW[act] || closeView)();
});
F.onPreview = src => {
    if (view && (view.live || opts.js_live_preview_in_modal_lightbox)) $("modalImage").src = src;
};
document.addEventListener("click", e => {
    if (e.target.closest?.(".gpopup-x")) closePopup();
});

// ---------------------------------------------------------------- keys

const promptTab = () => /^tab_(txt2img|img2img)$/.exec(F.currentTab())?.[1];
document.addEventListener("keydown", e => {
    if (view) {
        const act = {Escape: "modal_close", ArrowLeft: "modal_prev", ArrowRight: "modal_next", s: "modal_save", z: "modal_zoom", t: "modal_tile", l: "modal_live"}[e.key];
        if (act && !e.ctrlKey && !e.metaKey) {
            e.preventDefault();
            if (act !== "modal_save" || !$("modal_save").hidden) VIEW[act]();
        }
        return;
    }
    if (e.key === "Escape") {
        if (!$("popup").hidden) return closePopup();
        if (closePanel(true)) return;
        const tab = promptTab();
        if (tab && F.isRunning(tab) && !e.defaultPrevented) $(tab + "_interrupt")?.click();
        return;
    }
    const inPrompt = e.target.closest?.(".prompt") && /_prompt$/.test(e.target.closest(".prompt").id);
    if (e.key !== "Enter" || e.isComposing || !(e.ctrlKey || e.metaKey || e.altKey || e.shiftKey && inPrompt)) return;
    const tab = promptTab();
    if (!tab) return;
    e.preventDefault();
    e.stopPropagation();
    if (e.altKey) $(tab + "_skip")?.click();
    else if (F.isRunning(tab)) {
        F.runAgain = tab;
        $(tab + "_interrupt")?.click();
    } else F.generate(tab);
}, true);

// "1024x768" pasted into Width or Height fills both.
document.addEventListener("paste", e => {
    const m = /^\s*(\d{2,5})\s*[x\u00d7*,]\s*(\d{2,5})\s*$/i.exec(e.clipboardData?.getData("text") || "");
    const box = m && e.target.closest?.("#txt2img_width, #txt2img_height, #img2img_width, #img2img_height");
    if (!box) return;
    e.preventDefault();
    const tab = box.id.slice(0, 7);
    F.setByName(tab + "_width", +m[1], "script");
    F.setByName(tab + "_height", +m[2], "script");
});

// A picture dropped on a prompt fills in the settings it was made with.
document.addEventListener("dragover", e => {
    if (e.target.closest?.(".prompt") && e.dataTransfer.types.some(t => t === "Files" || t === "text/uri-list")) e.preventDefault();
});
document.addEventListener("drop", async e => {
    const box = e.target.closest?.(".prompt"), data = e.dataTransfer;
    const m = box && /^(txt2img|img2img)_/.exec(box.id);
    if (!m || !data.files.length && !data.getData("text/uri-list")) return;     // text goes into the prompt
    e.preventDefault();
    try {
        const [file] = await F.droppedFiles(data);
        if (!file || !/^image\//.test(file.type)) return;
        const [ref] = await F.upload([file]);
        F.setByName(m[1] + "_prompt_image", ref, "script");
    } catch (err) {
        F.toast(err.message, "error");
    }
});
// Missing a drop zone must not replace the page with the picture.
for (const t of ["dragover", "drop"]) addEventListener(t, e => e.dataTransfer?.types.includes("Files") && e.preventDefault());

// ---------------------------------------------------------------- presets and sessions

const snapshot = () => ({
    mode: F.value("forge_ui_preset"),
    values: Object.fromEntries([...F.waiting, ...F.changed].filter(([k]) => {
        const c = F.C.get(F.byKey.get(k));
        return !c || !F.isImage(c);
    })),
});
async function applySaved(saved, images) {
    const values = {...saved.values};
    if (saved.mode) values.forge_ui_preset = saved.mode;
    // what this one does not mention goes back to its default
    F.waiting.clear();
    for (const key of [...F.changed.keys()]) {
        const c = F.C.get(F.byKey.get(key));
        if (c && !(key in values) && !F.isImage(c) && key !== "forge_ui_preset") F.set(c.id, c.initial);
    }
    await F.restore(values, {images});
}
async function listPresets(pick) {
    const all = await F.api("/fastui/presets", {patience: 10000}).catch(() => null);
    if (!all) return;
    F.presets = all;
    const s = $("preset");
    s.replaceChildren(new Option("Presets\u2026", ""), ...Object.keys(all).sort((a, b) => a.localeCompare(b)).map(n => new Option(n, n)));
    if (F.oldProfiles?.length) {
        const g = F.make("optgroup");
        g.label = "From earlier versions";
        g.append(...F.oldProfiles.map(n => new Option(n, OLD + n)));
        s.append(g);
    }
    s.value = pick || "";
    if (s.selectedIndex < 0) s.value = "";          // it has been deleted, here or in another window
    $("preset_delete").disabled = !s.value;
}
const OLD = "classic:";
/** Profiles saved by versions 1.x know controls by their names. */
async function applyOldProfile(name) {
    try {
        const r = await F.api("/forge-ai/profiles/get?name=" + encodeURIComponent(name));
        if (!r.ok) throw new Error(r.error);
        const done = await window.fastui.apply(r.state.uiSnapshots || {}, r.state.uiActiveTab);
        if (done.unmatched.length) console.info("[fastui] not in this profile's reach:", done.unmatched);
        F.toast(`Loaded "${name}": ${done.applied} settings changed` + (done.failed ? `, ${done.failed} no longer exist.` : "."));
    } catch (e) {
        F.toast("The profile was not loaded: " + e.message, "error");
    }
}
function setupStrip(last) {
    const s = $("preset");
    s.addEventListener("change", async() => {
        const old = s.value.startsWith(OLD);
        $("preset_delete").disabled = !s.value;
        if (old) await applyOldProfile(s.value.slice(OLD.length));
        else if (s.value) {
            await applySaved(F.presets[s.value], false);
            F.toast(`Loaded "${s.value}".`);
        }
    });
    $("preset_save").addEventListener("click", async() => {
        const name = prompt("Save the current settings as:", s.value.replace(OLD, ""))?.trim();
        if (!name || F.presets?.[name] && name !== s.value && !confirm(`Replace the preset "${name}"?`)) return;
        try {
            await F.api("/fastui/presets/" + encodeURIComponent(name), {method: "PUT", body: snapshot()});
            await listPresets(name);
            F.toast(`Saved "${name}".`);
        } catch (e) {
            F.toast("The preset was not saved: " + e.message, "error");
        }
    });
    $("preset_delete").addEventListener("click", async() => {
        const old = s.value.startsWith(OLD), name = old ? s.value.slice(OLD.length) : s.value;
        if (!name || !confirm(`Delete the ${old ? "profile" : "preset"} "${name}"?\n\nThis cannot be undone.`)) return;
        try {
            if (old) {
                const r = await F.api("/forge-ai/profiles/delete", {method: "POST", body: {name}});
                if (!r.ok) throw new Error(r.error);
                F.oldProfiles = r.profiles;
            } else await F.api("/fastui/presets/" + encodeURIComponent(name), {method: "DELETE"});
            await listPresets();
            F.toast(`Deleted "${name}".`);
        } catch (e) {
            F.toast("It was not deleted: " + e.message, "error");
        }
    });
    const back = $("restore_last");
    const forget = $("forget_last");
    // Kept with the tab until it is used, so that a refresh does not take the offer away.
    const offer = on => {
        back.hidden = false;
        back.disabled = !on;
        back.title = on ? "" : "There is no earlier session to restore here.";
        forget.hidden = !on;
        F.guard("offer", () => on ? sessionStorage.setItem(F.key("offer"), JSON.stringify(last)) : sessionStorage.removeItem(F.key("offer")));
    };
    offer(Object.keys(last?.values || {}).length > 0);
    back.addEventListener("click", async() => {
        await applySaved(last, true);
        offer(false);
        F.toast("Your last session is back.");
    });
    forget.addEventListener("click", () => {
        if (!confirm("Forget the last session?\n\nNothing on screen changes.")) return;
        localRemove(F.key("last"));
        offer(false);
    });
    $("theme").addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
    if (F.main) F.guard("presets", listPresets);
}
function setTheme(t) {
    document.documentElement.dataset.theme = t;
    document.documentElement.classList.toggle("dark", t === "dark");
    document.body.classList.toggle("dark", t === "dark");
    localSet("fastui.theme", t);
}

// ---------------------------------------------------------------- start

const STAMP = "?" + document.documentElement.dataset.stamp;
const loadScript = src => new Promise(done => {
    const s = document.createElement("script");
    s.src = src;
    s.onload = done;
    setTimeout(done, 8000);     // one that hangs must not hold up the rest
    s.onerror = () => {
        console.error("[fastui] could not load", src);
        done();
    };
    document.head.append(s);
});

const extensionFile = n => "fastui/script/" + n.split("/").map(encodeURIComponent).join("/");
/** Extensions style their own controls. The page's own rules come after theirs. */
function addStyles() {
    for (const n of F.styles || EMPTY) {
        if (document.querySelector(`link[data-from="${CSS.escape(n)}"]`)) continue;
        const l = F.make("link");
        l.rel = "stylesheet";
        l.href = extensionFile(n);
        l.dataset.from = n;
        if (n === "user.css") document.head.append(l);
        else $("page_style").before(l);
    }
}

/** The assistant is a large script that few visits need: it comes when asked for. */
async function setupAssistant() {
    if (!F.assistant) return;
    const b = $("assistant");
    const open = async show => {
        b.disabled = true;
        await loadScript(extensionFile(F.assistant));
        await sleep(0);
        const own = $("fai-fab");
        b.hidden = !!own;
        b.disabled = false;
        if (!own) F.toast("The assistant could not be loaded.", "error");
        else if (show) own.click();
    };
    b.hidden = false;
    b.addEventListener("click", () => open(true));
    // questions that were still waiting when the page was reloaded
    if ((sessionStorage.getItem("fai_queue") || "[]") !== "[]") open(false);
    F.oldProfiles = (await F.api("/forge-ai/profiles", {patience: 10000})).profiles;
    await listPresets($("preset").value);
}

function draw() {
    const root = $("root");
    root.replaceChildren(...F.nodes.get(F.root).children.map(F.mount).filter(Boolean));
    F.mounted();
}

/** Load the graph and draw it, then put settings and the open tab back. */
F.rebuild = async function(values) {
    const tab = sessionStorage.getItem(F.key("tab"));
    await F.load();
    F.forgetBuilt();
    addStyles();
    F.readCanvases();
    F.setOptions(F.value("settings_json"));
    draw();
    await F.start();
    if (values) await F.restore(values);
    F.nowReady();
    headerSummary();
    if (tab && tab !== F.currentTab()) F.comp("tabs")?.ui?.select(tab);
};

F.waitForRestart = async function() {
    const old = F.version, until = Date.now() + 180000;
    while (Date.now() < until) {
        await sleep(1000);
        const tag = await fetch("./fastui/graph", {cache: "no-cache"}).then(r => r.ok ? r.headers.get("etag") : null, () => null);
        if (tag && tag !== `"${old}"`) return location.reload();
    }
    F.banner(null);
};

(async() => {
    const read = (store, key) => F.guard("read session", () => JSON.parse(store.getItem(key) || "null"));
    const session = read(sessionStorage, F.key("session")), last = read(localStorage, F.key("last"));
    setupStrip(session ? read(sessionStorage, F.key("offer")) : last);
    try {
        await F.rebuild(session?.values && {...session.values, ...(session.mode ? {forge_ui_preset: session.mode} : {})});
    } catch (e) {
        console.error("[fastui] start", e);
        $("root").replaceChildren(F.make("p", "broken", "The page could not start: " + e.message));
        return;
    }
    F.guard("translate", () => F.translate(F.words));
    document.documentElement.dataset.ready = "1";
    // a run may have asked something before this page was opened or reloaded
    F.api("/fastui/questions", {}).then(open => open.forEach(q => F.question(q.id, q.text, q.buttons)), () => {});
    for (const n of F.scripts || EMPTY) await loadScript(extensionFile(n));
    F.scriptsLoaded();
    F.scriptsUpdate();
    if (!F.main) return;
    F.guard("pick up run", F.pickUpRun);
    setupAssistant().catch(e => console.error("[fastui] assistant", e));
})();
