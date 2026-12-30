/* FastUI core: what the page knows, and how it talks to the server.
 *
 * Values live here, not in the page. A control's element is only built when it
 * is first shown, so a tab or section nobody opens costs nothing, and handlers
 * still see every value.
 *
 * Every request can be lost. Jobs carry an id chosen here, so sending one twice
 * runs it once, and a result can be collected after the connection comes back.
 */
"use strict";

const F = window.F = {
    C: new Map(),           // control id -> {id, type, props, value, initial, key, ui, el}
    H: new Map(),           // handler id -> handler
    nodes: new Map(),       // control id -> {id, children, parent}
    byName: new Map(),      // elem_id -> control id
    byKey: new Map(),       // key that survives a restart -> control id
    version: null,
    session: null,
    ready: false,
};

F.main = document.documentElement.dataset.page === "main";      // or a Space, or a page that an extension made
F.base = document.documentElement.dataset.base;                 // where the main page is, seen from this one
/** Name for something kept in the browser. Pages of one server share that store. */
F.key = name => (F.main ? "fastui." : "fastui@" + location.pathname + ".") + name;

const EMPTY = Object.freeze([]);
const sleep = ms => new Promise(r => setTimeout(r, ms));
/** Soon, but after what is going on now. A hidden tab holds timers back for up to a minute; this it lets through. */
const soon = f => {
    const {port1, port2} = new MessageChannel();
    port1.onmessage = () => {
        port1.close();
        f();
    };
    port2.postMessage(0);
};
const randomKey = () => Array.from(crypto.getRandomValues(new Uint8Array(12)), b => (b % 36).toString(36)).join("");
const same = (a, b) => a === b || (a && b && typeof a === "object" && typeof b === "object" && JSON.stringify(a) === JSON.stringify(b))
    || (a == null && b == null);

/** Run something that must not take the rest of the page down with it. */
F.guard = function(what, fn) {
    try {
        return fn();
    } catch (e) {
        console.error("[fastui] " + what, e);
        return undefined;
    }
};

// ---------------------------------------------------------------- server

class ServerError extends Error {
    constructor(status, message) {
        super(message);
        this.status = status;
    }
}

let failing = 0;
function connection(ok) {
    if (ok) {
        if (failing) F.banner?.(null);
        failing = 0;
    } else if (++failing === 2) {
        F.banner?.("Forge is not answering. Trying again\u2026");
    }
}

/** Like fetch, for what takes long to send: fetch cannot tell how far it is. */
const send = (url, {method, headers, body, signal}, progress) => new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    x.open(method, url);
    for (const [k, v] of Object.entries(headers)) x.setRequestHeader(k, v);
    x.upload.addEventListener("progress", e => progress(e.loaded, e.total));
    x.addEventListener("load", () => resolve({ok: x.status >= 200 && x.status < 300, status: x.status, statusText: x.statusText, text: async () => x.responseText}));
    for (const e of ["error", "abort"]) x.addEventListener(e, () => reject(new TypeError("upload " + e)));
    signal.addEventListener("abort", () => x.abort());
    x.send(body);
});

/** One request, repeated while the server cannot be reached. Everything sent
 *  this way is safe to repeat. `patience` is how long to keep trying. With
 *  `progress`, `timeout` and `patience` count from the last sign of life. */
F.api = async function(path, {method = "GET", body, form, patience = 60000, timeout = 45000, progress, cancel} = {}) {
    let started = Date.now();
    for (let wait = 400; ; wait = Math.min(wait * 2, 5000)) {
        const abort = new AbortController();
        let timer = setTimeout(() => abort.abort(), timeout);
        const stop = () => abort.abort();
        cancel?.addEventListener("abort", stop);
        const alive = progress && ((...at) => {
            clearTimeout(timer);
            timer = setTimeout(stop, timeout);
            started = Date.now();
            progress(...at);
        });
        try {
            const r = await (progress ? send : fetch)((path.startsWith("/fastui/") ? "." : F.base) + path, {
                method: form || body !== undefined ? (method === "GET" ? "POST" : method) : method,
                headers: {"X-FastUI": "1", ...(body !== undefined ? {"Content-Type": "application/json"} : {})},
                body: form || (body !== undefined ? JSON.stringify(body) : undefined),
                signal: abort.signal,
            }, alive);
            if (r.status === 502 || r.status === 503 || r.status === 504) throw new TypeError("gateway " + r.status);
            const text = await r.text();
            connection(true);
            if (!r.ok) {
                let detail = text;
                try {
                    detail = JSON.parse(text).detail || text;
                } catch (e) { /* not JSON */ }
                throw new ServerError(r.status, String(detail).slice(0, 300) || r.statusText);
            }
            return text ? JSON.parse(text) : null;
        } catch (e) {
            if (cancel?.aborted) throw Object.assign(new Error("Cancelled."), {cancelled: true});
            if (e instanceof ServerError || e instanceof SyntaxError) throw e;
            connection(false);
            if (Date.now() - started > patience) throw new ServerError(0, "Forge is not answering.");
        } finally {
            clearTimeout(timer);
            cancel?.removeEventListener("abort", stop);
        }
        await sleep(wait);
    }
};

/** Send files. `zone` is where to show how far it is, once it takes noticeable time. */
F.upload = async function(files, zone, {canCancel = true} = {}) {
    const form = new FormData(), cancel = new AbortController();
    for (const f of files) form.append("files", f, f.name || "image.png");
    const note = F.uploadNote?.(zone, files, canCancel && (() => cancel.abort()));
    try {
        const refs = await F.api("/fastui/upload", {method: "POST", form, timeout: 60000, cancel: cancel.signal, progress: (at, all) => note?.show(at, all)});
        refs.forEach((r, i) => F.keepLocal?.(r.path || r, files[i]));
        return refs;
    } finally {
        note?.done();
    }
};

// ---------------------------------------------------------------- the graph

// Generated names differ between restarts, so they cannot identify a control.
const UNSTABLE = /^(uuid_|input-accordion-\d)/;

function addComponent(c, scope) {
    const name = c.props.elem_id;
    const rec = {id: c.id, type: c.type, props: c.props, value: c.props.value ?? null, el: null, ui: null};
    delete c.props.value;
    rec.initial = rec.value;
    if (name && !F.byName.has(name)) F.byName.set(name, c.id);
    let key = name && !UNSTABLE.test(name) ? name : `${scope}/${c.type}/${c.props.label || ""}`;
    for (let n = 2, base = key; F.byKey.has(key) && F.byKey.get(key) !== c.id; n++) key = base + "#" + n;
    rec.key = key;
    F.byKey.set(key, c.id);
    F.C.set(c.id, rec);
    return rec;
}

/** Add part of the graph: all of it at start, or the inside of a tab later. */
F.addGraph = function(part) {
    const raw = new Map(part.components.map(c => [c.id, c]));
    const added = [];
    (function walk(node, parent, scope) {
        // A tab body arrives inside its container, which is on the page already.
        const known = F.nodes.get(node.id);
        const c = known ? null : raw.get(node.id);
        const n = {id: node.id, children: EMPTY, parent};
        if (known) raw.delete(node.id);
        if (c) {
            added.push(addComponent(c, scope));
            const name = c.props.elem_id;
            if (name && !UNSTABLE.test(name)) scope = name;
            else if (UNSTABLE.test(name || "") && c.props.label) scope += "/" + c.props.label;
            raw.delete(node.id);
        }
        const target = known || n;
        F.nodes.set(node.id, target);
        target.children = (node.children || EMPTY).map(ch => walk(ch, target, scope));
        return target;
    })(part.layout, null, "");
    for (const c of raw.values()) added.push(addComponent(c, ""));
    for (const h of part.handlers) addHandler(h);
    return added;
};

const listeners = new Map();        // "id:event" -> handlers
const followers = new Map();        // handler id -> handlers that run after it

const usedAsInput = new Set(), usedAsOutput = new Set();
/** Can a person change this control, or does it only show a result? */
F.editable = function(c) {
    if (typeof c.props.interactive === "boolean") return c.props.interactive;
    return usedAsInput.has(c.id) || !usedAsOutput.has(c.id) && (c.initial == null || c.initial === "" || c.initial === 0);
};

function addHandler(h) {
    if (F.H.has(h.id)) return;
    F.H.set(h.id, h);
    h.inputs = h.inputs || EMPTY;
    h.outputs = h.outputs || EMPTY;
    for (const id of h.inputs) usedAsInput.add(id);
    for (const id of h.outputs) usedAsOutput.add(id);
    for (const [id, event] of h.targets || EMPTY) {
        const k = id + ":" + event;
        if (!listeners.has(k)) listeners.set(k, []);
        listeners.get(k).push(h);
    }
    if (h.trigger_after != null) {
        if (!followers.has(h.trigger_after)) followers.set(h.trigger_after, []);
        followers.get(h.trigger_after).push(h);
    }
}

F.get = id => F.C.get(id)?.value ?? null;
F.id = name => F.byName.get(name);
F.comp = name => F.C.get(F.byName.get(name));
F.value = name => F.comp(name)?.value ?? null;
F.listens = (id, event) => listeners.has(id + ":" + event);

const watchers = new Map();
/** Call `f(before, by)` whenever this control's value changes, shown or not. */
F.watch = (id, f) => watchers.set(id, [...watchers.get(id) || EMPTY, f]);

/** Change a value. `by` is "user" when a person did it, which also raises `input`.
 *  Resolves when everything that reacts to the change has finished. */
F.set = function(id, value, by) {
    const c = F.C.get(id);
    if (!c || same(c.value, value)) return;
    const before = c.value;
    c.value = value;
    if (by !== "widget" && by !== "user") F.guard("show value", () => c.ui?.value?.(value));
    remember(c);
    F.onValue?.(c, by);
    if (typeof value === "object" || c.type === "html") F.scriptsUpdate();      // extensions look for new pictures
    for (const f of watchers.get(id) || EMPTY) F.guard("follow value", () => f(before, by));
    return Promise.all([by && F.emit(id, "input"), F.emit(id, "change")]);
};
F.setByName = (name, value, by) => F.set(F.byName.get(name), value, by);

/** Apply what a handler returned for one control: a value, or a partial update. */
F.apply = function(id, out) {
    const c = F.C.get(id);
    if (!c || c.type === "state") return;
    if (!(out && typeof out === "object" && out.__type__ === "update")) return F.set(id, out);
    const {__type__, value, ...props} = out;
    const changed = Object.keys(props).filter(k => !same(c.props[k], props[k]));
    for (const k of changed) c.props[k] = props[k];
    if ("value" in out) F.set(id, value ?? null);
    if (changed.length) F.guard("update control", () => F.refresh?.(c, changed));
};

// ---------------------------------------------------------------- running handlers

// Handlers were written for the classic page and are Python-generated in places.
window.True = true;
window.False = false;
window.None = null;

function browserHalf(h) {
    if (h.fn === undefined) {
        try {
            h.fn = (0, eval)("(" + h.js + "\n)");
        } catch (e) {
            console.error("[fastui] cannot read handler script", h.js, e);
            h.fn = null;
        }
    }
    return h.fn;
}

const running = new Map();          // handler id -> {job, again, ended, reacts}
const uploading = new Map();        // control id -> its upload
F.arrives = function(id, upload) {
    uploading.set(id, upload);
    const done = () => uploading.get(id) === upload && uploading.delete(id);
    upload.then(done, done);
    return upload;
};

/** What has to end before these values can be used: a picture on its way to one
 *  of them, or a handler that is still reading a picture to fill one in. */
function onItsWay(ids) {
    const waits = ids.map(id => uploading.get(id));
    for (const c of F.C.values()) if (c.type === "image") for (const event of ["change", "upload"])
        for (const h of listeners.get(c.id + ":" + event) || EMPTY)
            if (h.backend_fn && h.outputs.some(id => ids.includes(id))) waits.push(uploading.get(c.id), running.get(h.id)?.ended);
    return waits.filter(Boolean);
}
async function readFirst(h) {
    let waits = onItsWay(h.inputs);
    if (!waits.length) return;
    const told = setTimeout(() => F.toast?.("Reading your picture first, then this goes on by itself.", "info", {id: "reading"}), 300);
    try {
        const limit = Date.now() + 180000;
        while (waits.length && Date.now() < limit) {
            await Promise.race([Promise.allSettled(waits), sleep(limit - Date.now())]);
            await sleep(0);                 // what it brought is set now, and may start a handler of its own
            waits = onItsWay(h.inputs);
        }
    } finally {
        clearTimeout(told);
        document.querySelector('.toast[data-id="reading"]')?.remove();
    }
}

/** Generate uses the model, the mode and other settings that are kept by the server. One that
 *  was changed just before may still be on its way there, or be setting others in turn. */
async function changesFirst() {
    const under = () => [...running.values()].filter(r => r.reacts).map(r => r.ended);
    if (!under().length) return;
    const told = setTimeout(() => F.toast?.("Finishing your last change first, then this starts by itself.", "info", {id: "changing"}), 700);
    for (const end = Date.now() + 30000; under().length && Date.now() < end;) {
        await Promise.race([Promise.allSettled(under()), sleep(end - Date.now())]);
        await sleep(0);
    }
    clearTimeout(told);
    document.querySelector('.toast[data-id="changing"]')?.remove();
}

/** Raise an event. Resolves when every handler it started has finished. */
F.emit = function(id, event, eventData) {
    const hs = listeners.get(id + ":" + event);
    if (!hs || !F.ready) return Promise.resolve([true]);
    const keep = puttingBack;           // the later ones start when it is over
    const go = list => Promise.all(list.map(h => F.run(h, {trigger: id, event, eventData, keep})));
    // ControlNet units are saved by one handler and read by another, both
    // started by Generate: the quick ones have to be finished first.
    const first = hs.filter(h => h.first && h.backend_fn);
    return first.length && first.length < hs.length ? go(first).then(() => go(hs.filter(h => !first.includes(h)))) : go(hs);
};
F.click = name => F.emit(F.byName.get(name), "click");

// While saved or pasted values are put in: which controls they are for. Putting a model
// back looks like choosing it, and must not bring that model's usual settings along.
let puttingBack = null;

F.run = async function(h, ctx = {}) {
    ctx.keep ??= puttingBack;
    const latest = ctx.event !== "click" && ctx.event !== "submit";
    let state = running.get(h.id);
    if (state && !ctx.force) {
        // A slider dragged twice needs the newest value once, not a queue of
        // every value in between. A button pressed twice needs nothing more.
        if (latest) state.again = ctx;
        return;
    }
    let end;
    ctx.reacts ??= /^(change|input|release)$/.test(ctx.event);
    running.set(h.id, state = {job: null, again: null, ended: new Promise(r => end = r), reacts: ctx.reacts});
    let ok = false;
    try {
        if (!latest) await readFirst(h);
        if (/_generate$/.test(F.C.get(ctx.trigger)?.props.elem_id)) await changesFirst();
        ok = await F.runOnce(h, ctx, state);
    } catch (e) {
        if (e instanceof ServerError && e.status === 409) {
            await F.reconnect(ctx);
            return;
        }
        console.error("[fastui] handler", h.id, e);
        F.toast?.(e.message || String(e), "error");
        F.onRunFailed?.(h, e);
    } finally {
        if (running.get(h.id) === state) running.delete(h.id);
        end();
    }
    for (const next of followers.get(h.id) || EMPTY) {
        if (next.trigger_only_on_success && !ok || next.trigger_only_on_failure && ok) continue;
        await F.run(next, {event: "then", keep: ctx.keep, reacts: ctx.reacts});
    }
    if (state.again) return F.run(h, state.again);
    return ok;
};

F.runOnce = async function(h, ctx, state) {
    const before = h.inputs.map(F.get);
    let data = before;
    if (h.js) {
        const fn = browserHalf(h);
        if (!fn) return false;
        const boxes = [...document.querySelectorAll(".generate-box")].map(b => [b.id.replace(/_generate_box$/, ""), b.dataset.state]);
        let out;
        try {
            out = await fn(...data, ...h.outputs.map(F.get));
        } catch (e) {
            // it may have turned Generate into Interrupt, and nothing is going to run
            for (const [tab, state] of boxes) if (state !== "busy" && document.getElementById(tab + "_generate_box")?.dataset.state === "busy") F.busy(tab, state || "idle");
            throw e;
        }
        if (!h.backend_fn) {
            if (out === undefined || !h.outputs.length) return true;
            if (h.outputs.length === 1 && !Array.isArray(out)) out = [out];
            h.outputs.forEach((id, i) => i in out && F.apply(id, out[i]));
            return true;
        }
        if (out !== undefined && h.inputs.length) {
            // "return arguments" is common, and is not an array
            out = Object.prototype.toString.call(out) === "[object Arguments]" || Array.isArray(out) ? Array.from(out) : [out];
            data = data.map((v, i) => i < out.length ? out[i] ?? null : v);
        }
    } else if (!h.backend_fn) {
        return true;
    }
    if (ctx.stopIf?.()) return false;
    const job = {
        job: "fastui-" + randomKey(), handler: h.id, data, trigger: ctx.trigger, event_data: ctx.eventData,
        cancel: (h.cancels || EMPTY).map(id => running.get(id)?.job).filter(Boolean),
    };
    state.job = job.job;
    const watch = F.onRunStarted?.(h, job, data);
    try {
        const c = F.C.get(ctx.trigger), sent = F.api("/fastui/run", {body: {version: F.version, session: F.session, runs: [job]}});
        // A run has its own progress bar; other work shows on what was pressed or chosen.
        const shows = !watch && /^(button|downloadbutton|dropdown|radio|checkbox)$/.test(c?.type) && !/_generate$/.test(c.props.elem_id);
        const all = sent.then(([first]) => F.follow(first, h, null, (id, v) => {
            if (ctx.keep?.has(id)) return true;
            // Something newer arrived meanwhile. Keep it if this only hands back what was sent,
            // or was worked out from the old value because some other control changed.
            const i = h.inputs.indexOf(id);
            return i >= 0 && !same(F.get(id), before[i]) && (same(v, data[i]) || ctx.event === "change" && ctx.trigger !== id);
        }));
        return await (shows ? F.working(c, all) : all);
    } finally {
        F.guard("run finished", () => watch?.());
    }
};

/** Collect a job's results as they come, however long it takes. `skip` names
 *  outputs to leave alone, `outdated` tells whether a value must not be shown. */
F.follow = async function(r, h, skip, outdated) {
    let seen = 0, shown = 0, changed = [];
    for (;;) {
        for (const log of r.logs) {
            if (log.n <= shown) continue;
            if (log.buttons) F.question?.(log.note, log.text, log.buttons);
            else F.toast?.(log.text, log.level, log.note ? {id: log.note, timeout: 45000} : EMPTY);
        }
        shown = Math.max(shown, ...r.logs.map(log => log.n));
        if (r.error !== undefined) {
            F.toast?.(r.error, "error");
            return false;
        }
        if (r.data && (r.version > seen)) {
            if (r.render && !h.rendered) {
                h.rendered = true;
                F.guard("build tab", () => F.addPart(r.render));
            }
            if (h.together) puttingBack = new Set(h.outputs.filter((id, i) => r.data[i]?.__type__ !== "update" || "value" in r.data[i]));
            h.outputs.forEach((id, i) => skip?.(id) || F.guard("apply result", () => {
                let out = r.data[i];
                if (out?.__type__ === "update" && "value" in out) {
                    const {value, ...rest} = out;
                    if (outdated?.(id, value)) out = rest;
                } else if (outdated?.(id, out)) return;
                F.apply(id, out);
            }));
            if (h.together) puttingBack = null;
            changed = r.changed_states || EMPTY;
        }
        if (r.done) break;
        seen = r.version;
        try {
            // a run can outlast any outage, so never give up on it here
            r = await F.api(`/fastui/job/${r.job}?since=${seen}&heard=${shown}`, {patience: Infinity});
        } catch (e) {
            if (e.status === 404) throw new ServerError(409, "The server restarted during this run.");
            throw e;
        }
    }
    await Promise.all(changed.map(id => F.emit(id, "change")));
    return true;
};

// ---------------------------------------------------------------- remembering

// What was changed from the defaults, kept in the browser as it happens. Used
// after a reload or a server restart, and for "Restore last session".
const KEEP = new Set(["textbox", "number", "slider", "checkbox", "radio", "dropdown", "checkboxgroup", "colorpicker", "image"]);
F.changed = new Map();              // key -> value
F.waiting = new Map();              // key -> value for controls that do not exist yet

F.keeps = function(c) {
    if (!KEEP.has(c.type) || c.props.interactive === false) return false;
    const cls = c.props.elem_classes || EMPTY;
    if (cls.includes("webui-hidden-mounted") && !cls.some(x => x.startsWith("logical_image_")) && !/-checkbox$/.test(c.props.elem_id || "")) return false;
    return !/^(setting_|settings_json|generation_info|extension)/.test(c.key);
};

let saveTimer = 0;
function remember(c) {
    if (!F.ready || !F.keeps(c)) return;
    // Once changed it stays noted, even when it is back at its default: after a
    // change of mode or model the next page may start with another default.
    if (!same(c.value, c.initial) || F.changed.has(c.key)) F.changed.set(c.key, c.value);
    if (!saveTimer) saveTimer = setTimeout(F.save, 400);
}

F.save = function() {
    clearTimeout(saveTimer);
    saveTimer = 0;
    const values = Object.fromEntries([...F.waiting, ...F.changed]);
    const text = JSON.stringify({time: Date.now(), mode: F.value("forge_ui_preset"), values});
    F.guard("save session", () => {
        sessionStorage.setItem(F.key("session"), text);
        // a page where nothing was changed yet must not replace the last session
        if (Object.keys(values).length) localStorage.setItem(F.key("last"), text);
    });
};
addEventListener("pagehide", () => saveTimer && F.save());

/** Wait for handlers that are running, and for those that they set off. */
async function settled(ms) {
    for (const end = Date.now() + ms; running.size && Date.now() < end;)
        await Promise.race([Promise.allSettled([...running.values()].map(r => r.ended)), sleep(end - Date.now())]);
}

/** Put saved values back. Controls in tabs that are not built yet get theirs when they are. */
F.restore = async function(saved, {images = true} = {}) {
    const values = new Map(Object.entries(saved || {}));
    const mode = values.get("forge_ui_preset");
    if (mode && F.value("forge_ui_preset") !== mode) {
        // Changing mode resets many defaults, so it has to finish first.
        const id = F.byName.get("forge_ui_preset");
        const c = F.C.get(id);
        c.value = mode;
        c.ui?.value?.(mode);
        F.changed.set(c.key, mode);
        await F.emit(id, "change");
        await settled(10000);           // it chose a model as well, which sets things in turn
    }
    values.delete("forge_ui_preset");
    const back = [];
    for (const [key, value] of values) {
        const id = F.byKey.get(key), c = F.C.get(id);
        if (!c) F.waiting.set(key, value);
        else if (F.keeps(c) && (images || !isImage(c))) back.push([id, putBack(value)]);
    }
    puttingBack = new Set(back.map(b => b[0]));
    try {
        for (const [id, value] of back) F.set(id, value);
    } finally {
        puttingBack = null;
    }
};
/** A canvas sends its picture as a file name, but can only show one that has an address. */
const putBack = v => typeof v === "string" ? v.replace(/^forge-file:/, "gradio_api/file=") : v;
const isImage = c => c.type === "image" || (c.props.elem_classes || EMPTY).some(x => x.startsWith("logical_image_"));
F.isImage = isImage;

/** Add a tab body that the server has just built, and draw it. */
F.addPart = function(part) {
    const added = F.addGraph(part);
    const container = F.C.get(part.container ?? part.layout.id);
    F.guard("draw tab", () => F.refresh(container, ["children"]));
    for (const c of added) {
        if (!F.waiting.has(c.key)) continue;
        const v = F.waiting.get(c.key);
        F.waiting.delete(c.key);
        if (F.keeps(c)) F.set(c.id, putBack(v));
    }
    F.onPart?.(added);
};

F.openTabs = {};                    // tabs control -> label of its open tab
F.guard("read open tabs", () => F.openTabs = JSON.parse(sessionStorage.getItem(F.key("tabs"))) || {});
F.noteTab = function(c, tab) {
    F.openTabs[c.key] = tab.props.label;
    F.guard("note tab", () => sessionStorage.setItem(F.key("tabs"), JSON.stringify(F.openTabs)));
};
const whenReady = [];
F.whenReady = f => whenReady.push(f);
/** What had to wait until the page is drawn and its handlers can run. */
F.nowReady = function() {
    while (F.ready && whenReady.length) F.guard("when ready", whenReady.shift());
};

// ---------------------------------------------------------------- start and restart

F.load = async function() {
    const graph = await F.api("/fastui/graph", {patience: Infinity, timeout: 10000});
    for (const m of [F.C, F.H, F.nodes, F.byName, F.byKey, listeners, followers, running, F.changed, watchers, usedAsInput, usedAsOutput]) m.clear();
    F.ready = false;
    F.version = graph.version;
    if (!F.main && graph.title) F.title = document.title = graph.title;
    F.session = randomKey();
    F.scripts = graph.scripts;
    F.assistant = graph.assistant;
    F.styles = graph.styles;
    F.words = graph.words;
    F.root = graph.layout.id;
    F.addGraph(graph);
};

/** Run everything the server does for a freshly opened page, in one request.
 *  Slow ones finish later: they must not keep the page from being used, nor
 *  undo what was typed in the meantime. */
F.start = async function() {
    F.ready = true;
    const hs = [...F.H.values()].filter(h => h.backend_fn && (h.targets || EMPTY).some(t => t[1] === "load"));
    const runs = hs.map(h => ({job: "fastui-" + randomKey(), handler: h.id, data: h.inputs.map(F.get)}));
    const results = await F.api("/fastui/run", {body: {version: F.version, session: F.session, runs, wait: 2}, timeout: 10000});
    const follow = (r, h, skip) => F.follow(r, h, skip).catch(e => console.error("[fastui] start", h.id, e));
    // From here on, "changed" means changed by the person.
    const asDefault = c => {
        c.initial = c.value;
        F.changed.delete(c.key);
    };
    const late = [];
    await Promise.all(results.map((r, i) => r.done || r.version ? follow(r, hs[i]) : late.push([r, hs[i]])));
    // The page is drawn as it was when the server started. If the mode or the model
    // changed since, that was put right just now, and it sets steps, CFG and more.
    await settled(4000);
    for (const c of F.C.values()) asDefault(c);
    for (const [r, h] of late) {
        const touched = id => F.changed.has(F.C.get(id)?.key);
        const mine = new Set();
        follow(r, h, id => touched(id) && mine.add(id)).then(() => h.outputs.forEach(id => mine.has(id) || F.C.has(id) && asDefault(F.C.get(id))));
    }
};

let reconnecting = null;
/** The server restarted. Rebuild against it, keep every setting, and repeat the
 *  click that found out. The server refused that click, so this is its first run. */
F.reconnect = function(ctx) {
    reconnecting ??= (async() => {
        const key = ctx?.trigger != null ? F.C.get(ctx.trigger)?.key : null;
        const values = Object.fromEntries([...F.waiting, ...F.changed]);
        F.waiting.clear();
        await F.rebuild(values);
        F.toast?.("Forge was restarted. Reconnected with your settings.", "info");
        const again = F.byKey.get(key);
        if (again != null && ctx.event === "click") F.emit(again, "click");
    })().finally(() => {
        reconnecting = null;
    });
    return reconnecting;
};
