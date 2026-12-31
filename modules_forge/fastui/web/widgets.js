/* FastUI controls: one builder per control type.
 *
 * A builder gets the control and returns its element. It may set c.ui.value(v)
 * to show a new value and c.ui.props(names) to take a changed property in
 * place (returning true); without the latter the control is built again.
 */
"use strict";

const make = F.make = function(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
};
const svg = (d, size = 16) => {
    const t = make("template");
    t.innerHTML = `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;
    return t.content.firstChild;
};
const CHEVRON = '<path d="M6 9l6 6 6-6"/>';
const PICTURE = '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/>';

const B = {};           // type -> builder

// ---------------------------------------------------------------- mounting

const isShown = c => c.props.visible !== false && c.props.visible !== "hidden";
const afterMount = [];

/** Build the element for a control, or a marker comment while it is hidden. */
F.mount = function(node) {
    const c = F.C.get(node.id);
    if (!c) {
        const f = document.createDocumentFragment();
        f.append(...mountAll(node.children));
        return f;
    }
    if (c.type === "state") return null;
    if (!isShown(c)) return c.el = document.createComment(c.key);
    c.ui = {};
    let el;
    try {
        el = (F.special?.(c) || B[c.type] || B.unknown)(c, node);
    } catch (e) {
        console.error("[fastui] cannot draw", c.key, e);
        el = make("div", "broken", `"${c.props.label || c.props.elem_id || c.type}" could not be shown.`);
        c.ui = {};
    }
    if (c.props.elem_id) el.id = c.props.elem_id;
    for (const k of c.props.elem_classes || EMPTY) el.classList.add(...k.split(/\s+/).filter(Boolean));
    if (c.props.webui_tooltip) el.dataset.tip = c.props.webui_tooltip;
    c.el = el;
    return el;
};
const mountAll = nodes => nodes.map(F.mount).filter(Boolean);

/** Called once new elements are in the page. */
F.mounted = function() {
    while (afterMount.length) F.guard("after mount", afterMount.shift());
    F.nowReady();
    F.onMounted?.();
};

F.refresh = function(c, changed) {
    if (c?.type === "tabitem") return void c.ui?.props?.(changed);
    if (!c?.el) return;             // inside something nobody has opened yet
    const node = F.nodes.get(c.id);
    const isMarker = c.el.nodeType === Node.COMMENT_NODE;
    if (isShown(c) !== !isMarker || (!isMarker && !(changed.length === 1 && changed[0] === "visible") && !c.ui?.props?.(changed))) {
        const old = c.el;
        old.replaceWith(F.mount(node));
        F.mounted();
    }
};

/** Fill `el` with the node's children the first time it is needed. */
function lazyFill(el, nodes) {
    let filled = false;
    return () => {
        if (filled) return;
        filled = true;
        el.append(...mountAll(nodes()));
        if (el.isConnected) F.mounted();
    };
}

// ---------------------------------------------------------------- layout

function box(cls) {
    return (c, node) => {
        const el = make("div", cls);
        const p = c.props;
        if (p.scale != null) el.style.flexGrow = p.scale;
        if (p.min_width && p.min_width !== 320) el.style.minWidth = `min(${p.min_width}px, 100%)`;
        if (p.variant && p.variant !== "default") el.classList.add(p.variant);
        el.append(...mountAll(node.children));
        c.ui.props = ch => {
            if (!ch.includes("children")) return false;
            el.replaceChildren(...mountAll(node.children));
            F.mounted();
            return true;
        };
        return el;
    };
}
B.row = box("row");
B.column = box("column");
B.form = box("form");
B.group = box("group");

B.accordion = function(c, node) {
    const id = c.props.elem_id, sw = id && F.comp(id + "-checkbox");
    const el = make("div", "acc" + (sw ? " input-accordion" : ""));
    const head = make("button", "label-wrap"), body = make("div", "body");
    head.type = "button";
    const label = make("span", "lab", c.props.label || "");
    const note = make("span", "note", c.props.note || "");
    head.append(label, note);
    const extra = sw && node.children.find(n => F.C.get(n.id)?.props.elem_id === id + "-extra");
    const fill = lazyFill(body, () => node.children.filter(n => n !== extra));
    // ControlNet units can be opened without being switched on; Hires. fix and
    // the like are on when open.
    let linked = sw && !(sw.props.elem_classes || EMPTY).includes("input-accordion-unlinked");
    let box = null;
    const open = on => {
        el.classList.toggle("open", on);
        head.classList.toggle("open", on);
        head.setAttribute("aria-expanded", String(on));
        c.props.open = on;
        if (on) fill();
    };
    if (sw) {
        box = make("input", "input-accordion-checkbox");
        box.type = "checkbox";
        box.checked = !!sw.value;
        box.setAttribute("aria-label", c.props.label);
        box.addEventListener("click", e => e.stopPropagation());
        box.addEventListener("change", () => {
            F.set(sw.id, box.checked, "user");
            if (linked) open(box.checked);
            el.classList.toggle("on", box.checked);
        });
        label.before(box);
        sw.ui = {value(v) {
            box.checked = !!v;
            el.classList.toggle("on", !!v);
            if (linked) open(!!v);
        }};
        el.classList.toggle("on", !!sw.value);
    }
    if (extra) head.append(F.mount(extra));
    if (!sw && (c.props.elem_classes || EMPTY).includes("controlnet")) F.guard("mark units", () => F.markUnits(c, node, label));
    if (c.thumbs) head.append(c.thumbs);
    head.append(svg(CHEVRON));
    head.addEventListener("click", () => {
        const on = !el.classList.contains("open");
        if (linked) {
            box.checked = on;
            box.dispatchEvent(new Event("change"));
        } else open(on);
    });
    // Look inside without switching the feature on.
    el.expandOnly = () => {
        linked = false;
        open(true);
    };
    el.append(head, body);
    open(linked ? !!sw.value : !!c.props.open);
    c.ui.props = ch => {
        if (ch.some(k => k !== "open" && k !== "label" && k !== "note")) return false;
        note.textContent = c.props.note || "";
        label.textContent = c.props.label || "";
        if (ch.includes("open")) open(!!c.props.open);
        return true;
    };
    return el;
};

const below = node => node.children.flatMap(n => [F.C.get(n.id), ...below(n)]);
/** ControlNet's header says how many units are on, and each unit's says what it does. */
F.markUnits = function(c, node, label) {
    const units = below(node).filter(x => x?.type === "accordion" && F.comp(x.props.elem_id + "-checkbox"))
        .map(x => ({sw: F.comp(x.props.elem_id + "-checkbox"), parts: below(F.nodes.get(x.id)), x}));
    if (!units.length) return;
    const badge = make("span", "badge");
    label.after(badge);
    const count = () => {
        const n = units.filter(u => u.sw.value).length;
        badge.textContent = n ? n + (n === 1 ? " unit" : " units") : "";
    };
    count();
    for (const {sw, parts, x} of units) {
        F.watch(sw.id, count);
        const kind = parts.find(p => /_type_filter_radio$/.test(p?.props.elem_id || ""));
        if (kind) {
            // beside the name, which stays what the assistant and saved profiles call it
            const show = () => {
                x.props.note = kind.value && kind.value !== "All" ? kind.value : "";
                x.ui?.props?.(["note"]);
            };
            show();
            F.watch(kind.id, show);
        }
        // Someone who gives a unit a picture wants to use it.
        const picture = parts.find(p => (p?.props.elem_classes || EMPTY).includes("logical_image_background"));
        if (!picture) continue;
        F.watch(picture.id, (before, by) => by && !before && picture.value && F.set(sw.id, true));
        // A closed unit shows the picture it uses, and what is painted on it.
        const drawn = parts.find(p => (p?.props.elem_classes || EMPTY).includes("logical_image_foreground"));
        const thumbs = make("span", "thumbs");
        x.thumbs = thumbs;
        const draw = () => thumbs.replaceChildren(...(picture.value && window.opts?.controlnet_input_thumbnail !== false ? [picture, drawn] : []).filter(p => p?.value).map(p => {
            const img = make("img");
            img.alt = "";
            img.src = putBack(p.value);
            return img;
        }));
        draw();
        F.watch(picture.id, draw);
        if (drawn) F.watch(drawn.id, draw);
    }
};

B.tabs = function(c, node) {
    const el = make("div", "tabs"), bar = make("div", "tab-wrapper"), rest = [];
    bar.setAttribute("role", "tablist");
    const tabs = [];
    for (const n of node.children) {
        const t = F.C.get(n.id);
        if (t?.type === "tabitem") tabs.push({t, n});
        else rest.push(n);
    }
    el.append(bar);
    const select = (tab, quiet) => {
        if (tab === c.ui.tab || !tab) return;
        c.ui.tab = tab;
        for (const o of tabs) {
            const on = o === tab;
            o.button.classList.toggle("selected", on);
            o.button.setAttribute("aria-selected", String(on));
            if (o.panel) o.panel.hidden = !on;
        }
        if (!tab.panel) {
            const ui = tab.t.ui;
            tab.panel = F.mount(tab.n);
            tab.t.ui = ui;
            el.append(tab.panel);
            if (el.isConnected) F.mounted();
        }
        c.props.selected = tab.t.props.id;
        if (quiet) return;
        const data = {index: tabs.indexOf(tab), value: tab.t.props.label};
        // The inside of a top tab is built by the server on the first visit.
        if (c.props.elem_id === "tabs") {
            const panel = tab.panel, note = make("div", "tab-loading", "Loading\u2026");
            const timer = setTimeout(() => panel.querySelector("input,textarea,select") || panel.append(note), 200);
            F.build(tab.t.props.elem_id).finally(() => {
                clearTimeout(timer);
                note.remove();
            });
        }
        else F.emit(tab.t.id, "select", data);
        F.emit(c.id, "select", data);
        F.emit(c.id, "change", data);
        F.onTab?.(c, tab.t);
    };
    for (const tab of tabs) {
        const b = tab.button = make("button", "", tab.t.props.label);
        b.type = "button";
        b.setAttribute("role", "tab");
        if (tab.t.props.elem_id) b.setAttribute("aria-controls", tab.t.props.elem_id);
        b.hidden = !isShown(tab.t);
        b.addEventListener("click", () => select(tab));
        tab.t.ui = {props() {
            b.hidden = !isShown(tab.t);
            b.textContent = tab.t.props.label;
            return true;
        }};
        bar.append(b);
    }
    c.ui.select = which => select(tabs.find(x => x.t.props.elem_id === which || x.t.props.id === which || x.t.props.label === which) || tabs[which]);
    c.ui.index = () => tabs.indexOf(c.ui.tab);
    c.ui.bar = bar;
    c.ui.showAll = on => {
        for (const tab of tabs) {
            if (on && !tab.panel && isShown(tab.t)) {
                const ui = tab.t.ui;
                el.append(tab.panel = F.mount(tab.n));
                tab.t.ui = ui;
            }
            if (tab.panel) tab.panel.hidden = !on && tab !== c.ui.tab;
        }
        F.mounted();
    };
    c.ui.props = ch => {
        if (ch.includes("selected")) c.ui.select(c.props.selected);
        return !ch.includes("children");
    };
    el.append(...mountAll(rest));
    const wanted = c.props.selected;
    select(tabs.find(x => wanted != null && x.t.props.id === wanted) || tabs.find(x => isShown(x.t)), true);
    // Which tab was open before a reload: "Generate" uses it to pick the picture to work on.
    const kept = tabs.find(x => x.t.props.label === F.openTabs[c.key]);
    if (kept && c.props.elem_id !== "tabs") F.whenReady(() => isShown(kept.t) && select(kept));
    return el;
};
B.tabitem = function(c, node) {
    const el = make("div", "tabitem");
    el.setAttribute("role", "tabpanel");
    el.append(...mountAll(node.children));
    return el;
};

// ---------------------------------------------------------------- pieces shared by the fields

function field(c, cls, {label = true} = {}) {
    const el = make("div", "ctl " + cls);
    const p = c.props;
    if (p.scale != null) el.style.flexGrow = p.scale;
    if (p.min_width && p.min_width !== 160) el.style.minWidth = `min(${p.min_width}px, 100%)`;
    if (label && p.label && p.show_label !== false) {
        const l = make("div", "lab", p.label);
        el.append(l);
        el.lab = l;
    }
    if (p.info) {
        const i = make("div", "info");
        i.innerHTML = clean(p.info);
        el.info = i;
        el.append(i);
    }
    return el;
}
const nameFor = (c, input) => c.props.label && input.setAttribute("aria-label", c.props.label);

/** Text from outside, made safe to show as HTML. */
function clean(html) {
    const doc = new DOMParser().parseFromString(String(html), "text/html");
    for (const n of doc.querySelectorAll("script,iframe,object,embed,form,meta,link,base,style")) n.remove();
    for (const n of doc.body.querySelectorAll("*")) {
        for (const a of [...n.attributes]) {
            if (/^on/i.test(a.name) || /^\s*(javascript|vbscript|data:text)/i.test(a.value)) n.removeAttribute(a.name);
        }
        if (n.tagName === "A") {
            n.target = "_blank";
            n.rel = "noopener noreferrer";
        }
    }
    return doc.body.innerHTML;
}

/** The part of Markdown that labels and help texts use. */
function markdown(text) {
    const code = [];
    const hold = s => `\u0000${code.push(s) - 1}\u0000`;
    const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
    const inline = s => s
        .replace(/`([^`]+)`/g, (m, x) => hold(`<code>${esc(x)}</code>`))
        .replace(/!\[([^\]]*)\]\(([^)\s]+)[^)]*\)/g, '<img alt="$1" src="$2">')
        .replace(/\[([^\]]+)\]\(([^)\s]+)[^)]*\)/g, '<a href="$2">$1</a>')
        .replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/__(.+?)__/g, "<b>$1</b>")
        .replace(/(^|[^\w*])\*([^*\s][^*]*)\*/g, "$1<i>$2</i>").replace(/(^|\W)_([^_\s][^_]*)_(?=\W|$)/g, "$1<i>$2</i>")
        .replace(/(^|[\s(])(https?:\/\/[^\s<)]+)/g, '$1<a href="$2">$2</a>');
    const out = [];
    let list = null, para = [];
    const flush = () => {
        if (para.length) out.push(`<p>${inline(para.join("\n")).replace(/ {2}\n/g, "<br>")}</p>`);
        para = [];
        if (list) out.push(`</${list}>`);
        list = null;
    };
    const src = String(text ?? "").replace(/```\w*\n([\s\S]*?)```/g, (m, x) => `\n\n${hold(`<pre><code>${esc(x)}</code></pre>`)}\n\n`);
    const lines = src.split("\n");
    for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        let m;
        if (!line.trim()) flush();
        else if ((m = /^\s{0,3}(#{1,6})\s+(.*)/.exec(line))) {
            flush();
            out.push(`<h${m[1].length}>${inline(m[2])}</h${m[1].length}>`);
        } else if (/^\s{0,3}([-*_])(\s*\1){2,}\s*$/.test(line)) {
            flush();
            out.push("<hr>");
        } else if ((m = /^\s*(?:([-*+])|\d+[.)])\s+(.*)/.exec(line))) {
            const kind = m[1] ? "ul" : "ol";
            if (list !== kind) {
                flush();
                out.push(`<${kind}>`);
                list = kind;
            }
            out.push(`<li>${inline(m[2])}</li>`);
        } else if (/^\s*\|.*\|\s*$/.test(line) && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1] || "")) {
            flush();
            const cells = l => l.trim().slice(1, -1).split("|").map(x => inline(x.trim()));
            let t = `<table><tr>${cells(line).map(x => `<th>${x}</th>`).join("")}</tr>`;
            for (i += 2; i < lines.length && /^\s*\|/.test(lines[i]); i++) t += `<tr>${cells(lines[i]).map(x => `<td>${x}</td>`).join("")}</tr>`;
            i--;
            out.push(t + "</table>");
        } else para.push(line);
    }
    flush();
    return out.join("").replace(/\u0000(\d+)\u0000/g, (m, n) => code[n]);
}
F.markdown = t => clean(markdown(t));

// ---------------------------------------------------------------- text, numbers, switches

B.textbox = function(c) {
    const p = c.props, el = field(c, "textbox"), secret = p.type === "password";
    const t = make(secret ? "input" : "textarea");
    if (secret) {
        t.type = "password";
        t.autocomplete = "off";
    } else {
        t.rows = p.lines || 1;
        t.style.setProperty("--max-lines", Math.max(p.max_lines || 20, p.lines || 1));
        t.spellcheck = false;
    }
    if (p.placeholder) t.placeholder = p.placeholder;
    nameFor(c, t);
    t.readOnly = !F.editable(c);
    t.value = c.value ?? "";
    t.addEventListener("input", () => F.set(c.id, t.value, "user"));
    t.addEventListener("keydown", e => {
        if (e.key === "Enter" && !e.isComposing && !e.ctrlKey && !e.metaKey && !e.altKey && ((p.lines || 1) === 1) !== e.shiftKey) {
            if ((p.lines || 1) === 1 || F.listens(c.id, "submit")) {
                e.preventDefault();
                F.emit(c.id, "submit");
            }
        }
    });
    t.addEventListener("blur", () => F.emit(c.id, "blur"));
    c.ui.value = v => {
        if (t.value !== (v ?? "")) t.value = v ?? "";
    };
    c.ui.input = t;
    c.ui.props = ch => {
        if (ch.some(k => !["interactive", "placeholder"].includes(k))) return false;
        t.readOnly = !F.editable(c);
        t.placeholder = p.placeholder || "";
        el.classList.toggle("off", p.interactive === false);
        return true;
    };
    el.append(t);
    return el;
};

const round = (v, step) => {
    const digits = (String(step).split(".")[1] || "").length;
    return +v.toFixed(Math.max(digits, 0));
};

B.number = function(c) {
    const p = c.props, el = field(c, "number"), n = make("input");
    n.type = "number";
    n.step = p.precision === 0 ? 1 : "any";
    if (p.minimum != null) n.min = p.minimum;
    if (p.maximum != null) n.max = p.maximum;
    n.disabled = !F.editable(c);
    n.value = c.value ?? "";
    nameFor(c, n);
    n.addEventListener("input", () => F.set(c.id, n.value === "" ? null : +n.value, "user"));
    n.addEventListener("keydown", e => e.key === "Enter" && F.emit(c.id, "submit"));
    n.addEventListener("blur", () => F.emit(c.id, "blur"));
    c.ui.value = v => n.value = v ?? "";
    el.append(n);
    return el;
};

/** The arrows beside a number: one step for a press, and on and on while it is held. */
function arrows(n, put, done) {
    const el = make("span", "arrows");
    for (const [cls, way, label] of [["up", "stepUp", "One step up"], ["down", "stepDown", "One step down"]]) {
        const b = make("button", cls);
        b.type = "button";
        b.tabIndex = -1;            // the number itself takes the arrow keys
        b.disabled = n.disabled;
        b.setAttribute("aria-label", label);
        let timer = 0, held = false;
        const step = () => {
            const before = n.value;
            if (n.step === "any") n.value = Math.min(n.max, Math.max(n.min, +n.value + (way === "stepUp" ? 1 : -1)));
            else n[way]();
            if (n.value !== before) put(+n.value);
        };
        const again = () => {
            if (!b.isConnected) return stop();
            step();
            timer = setTimeout(again, 60);
        };
        const stop = () => {
            clearTimeout(timer);
            if (held) done();
            held = false;
        };
        b.addEventListener("pointerdown", e => {
            if (e.button || held) return;
            e.preventDefault();
            b.setPointerCapture(e.pointerId);
            held = true;
            step();
            timer = setTimeout(again, 400);
        });
        for (const over of ["pointerup", "pointercancel", "lostpointercapture"]) b.addEventListener(over, stop);
        b.addEventListener("contextmenu", e => e.preventDefault());         // a long press on a touch screen
        b.addEventListener("click", e => {
            if (e.detail) return;   // a real press was handled above; this one is from a script or a screen reader
            step();
            done();
        });
        el.append(b);
    }
    return el;
}

B.slider = function(c) {
    const p = c.props, el = field(c, "slider", {label: false});
    const top = make("div", "numrow"), wrap = make("div", "numwrap"), n = make("input"), r = make("input"), reset = make("button", "reset", "\u21ba");
    n.type = "number";
    r.type = "range";
    for (const i of [n, r]) {
        i.min = p.minimum;
        i.max = p.maximum;
        i.disabled = !F.editable(c);
        nameFor(c, i);
    }
    r.step = p.step || "any";
    n.step = p.step || "any";
    reset.type = "button";
    reset.dataset.tip = "Reset to default";
    reset.tabIndex = -1;
    const show = v => {
        r.value = v ?? p.minimum;
        r.style.setProperty("--p", 100 * (r.value - p.minimum) / ((p.maximum - p.minimum) || 1) + "%");
    };
    const put = v => {
        show(v);
        F.set(c.id, v, "user");
    };
    const done = () => F.emit(c.id, "release", c.value);
    r.addEventListener("input", () => {
        n.value = r.value;
        put(+r.value);
    });
    r.addEventListener("change", done);
    n.addEventListener("input", () => n.value !== "" && Number.isFinite(+n.value) && put(+n.value));
    n.addEventListener("change", () => {
        let v = n.value === "" ? c.initial ?? p.minimum : Math.min(p.maximum, Math.max(p.minimum, +n.value));
        if (p.precision === 0) v = Math.round(v);
        n.value = v;
        put(v);
        done();
    });
    reset.addEventListener("click", () => {
        n.value = c.initial;
        put(c.initial);
        done();
    });
    if (p.label && p.show_label !== false) top.append(make("span", "lab", p.label));
    wrap.append(n, arrows(n, put, done), reset);
    top.append(wrap);
    const line = make("div", "mm");
    line.append(make("small", "", p.minimum), r, make("small", "", p.maximum));
    el.prepend(top);
    el.append(line);
    c.ui.value = v => {
        n.value = v == null ? "" : round(+v, p.step ? Math.min(p.step, 0.001) : 0.001);
        show(v);
    };
    c.ui.value(c.value);
    return el;
};

B.checkbox = function(c) {
    if (F.byName.has((c.props.elem_id || "").replace(/-checkbox$/, "")) && /-checkbox$/.test(c.props.elem_id || "")) {
        // The switch of a section: that section's header shows it.
        const el = make("span", "switch-of-section");
        el.hidden = true;
        return el;
    }
    const el = make("label", "checkrow"), i = make("input");
    i.type = "checkbox";
    i.checked = !!c.value;
    i.disabled = !F.editable(c);
    i.addEventListener("change", () => {
        F.set(c.id, i.checked, "user");
        F.emit(c.id, "select", {index: 0, value: c.props.label, selected: i.checked});
    });
    const text = make("span", "lab", c.props.label || "");
    el.append(i, text);
    if (c.props.info) {
        const info = make("span", "info");
        info.innerHTML = clean(c.props.info);
        text.append(info);
    }
    if (c.props.scale != null) el.style.flexGrow = c.props.scale;
    if (c.props.min_width) el.style.minWidth = `min(${c.props.min_width}px, 100%)`;
    c.ui.value = v => i.checked = !!v;
    return el;
};

function choiceList(kind) {
    return c => {
        const el = field(c, kind === "radio" ? "radio-ctl" : "checks"), list = make("div", "radios wrap");
        el.setAttribute("role", kind === "radio" ? "radiogroup" : "group");
        const draw = () => {
            const on = v => kind === "radio" ? same(c.value, v) : (c.value || EMPTY).some(x => same(x, v));
            list.replaceChildren(...(c.props.choices || EMPTY).map(([text, v], index) => {
                const l = make("label", "radio" + (on(v) ? " selected" : "")), i = make("input");
                i.type = kind;
                i.name = "r" + c.id;
                i.value = v;
                i.checked = on(v);
                i.disabled = !F.editable(c);
                i.addEventListener("change", () => {
                    if (kind === "radio") F.set(c.id, v, "user");
                    else F.set(c.id, (c.props.choices || EMPTY).map(x => x[1]).filter(x => x === v ? i.checked : on(x)), "user");
                    mark();
                    F.emit(c.id, "select", {index, value: v, selected: i.checked});
                });
                l.append(i, make("span", "", text));
                return l;
            }));
        };
        const mark = () => {
            for (const l of list.children) l.classList.toggle("selected", l.firstChild.checked);
        };
        draw();
        el.append(list);
        c.ui.value = draw;
        c.ui.props = ch => {
            if (ch.some(k => k !== "choices" && k !== "interactive")) return false;
            draw();
            return true;
        };
        return el;
    };
}
B.radio = choiceList("radio");
B.checkboxgroup = choiceList("checkbox");

B.colorpicker = function(c) {
    const el = field(c, "color"), i = make("input");
    i.type = "color";
    i.value = c.value || "#000000";
    nameFor(c, i);
    i.addEventListener("input", () => F.set(c.id, i.value, "user"));
    c.ui.value = v => i.value = v || "#000000";
    el.append(i);
    return el;
};

// ---------------------------------------------------------------- dropdown

// One list for the whole page: only one can be open, and most never are.
const Menu = {
    el: null, owner: null, at: -1,
    open(owner, anchor) {
        if (!this.el) {
            this.el = make("div", "dd-list options");
            this.el.setAttribute("role", "listbox");
            this.el.addEventListener("pointerdown", e => {
                e.preventDefault();         // keep the focus in the field
                const b = e.target.closest("button");
                if (b) this.owner?.pick(+b.dataset.i);
            });
            document.body.append(this.el);
        }
        this.owner = owner;
        this.anchor = anchor;
        this.el.hidden = false;
        this.draw();
        this.place();
    },
    place() {
        const r = this.anchor.getBoundingClientRect(), below = innerHeight - r.bottom - 8, above = r.top - 8;
        const down = below > 260 || below >= above;
        Object.assign(this.el.style, {
            left: r.left + "px", width: r.width + "px", maxHeight: Math.min(430, down ? below : above) + "px",
            top: down ? r.bottom + 2 + "px" : "", bottom: down ? "" : innerHeight - r.top + 2 + "px",
        });
    },
    draw() {
        const {items, isOn} = this.owner.list();
        this.at = items.findIndex(x => isOn(x[1]));
        const SHOW = 400;
        this.el.replaceChildren(...items.slice(0, SHOW).map((x, i) => {
            const b = make("button", (isOn(x[1]) ? "sel" : "") + (i === this.at ? " at" : ""), x[0]);
            b.type = "button";
            b.dataset.i = i;
            b.dataset.value = x[1];
            b.setAttribute("role", "option");
            b.tabIndex = -1;
            return b;
        }));
        if (items.length > SHOW) this.el.append(make("div", "more", `${items.length - SHOW} more. Type to narrow the list.`));
        if (!items.length) this.el.append(make("div", "more", "Nothing matches."));
        this.el.children[this.at]?.scrollIntoView({block: "nearest"});
    },
    move(by) {
        const bs = this.el.querySelectorAll("button");
        if (!bs.length) return;
        bs[this.at]?.classList.remove("at");
        this.at = (this.at + by + bs.length) % bs.length;
        bs[this.at].classList.add("at");
        bs[this.at].scrollIntoView({block: "nearest"});
    },
    close(owner) {
        if (!this.owner || owner && owner !== this.owner) return;
        this.owner = null;
        this.el.hidden = true;
    },
};
F.Menu = Menu;
addEventListener("resize", () => Menu.close());
document.addEventListener("scroll", e => Menu.owner && !Menu.el.contains(e.target) && Menu.place(), {capture: true, passive: true});

B.dropdown = function(c) {
    const p = c.props, multi = !!p.multiselect, el = field(c, "dropdown" + (multi ? " multi" : "")), wrap = make("div", "dd-btn wrap"), i = make("input", "dd-in");
    const off = !F.editable(c);
    i.type = "text";
    i.autocomplete = "off";
    i.spellcheck = false;
    i.disabled = off;
    i.setAttribute("role", "combobox");
    i.setAttribute("aria-expanded", "false");
    nameFor(c, i);
    const choices = () => c.props.choices || EMPTY;
    const text = v => choices().find(x => same(x[1], v))?.[0] ?? (v == null ? "" : String(v));
    const picked = () => multi ? (Array.isArray(c.value) ? c.value : c.value ? [c.value] : EMPTY) : EMPTY;
    let typed = false, open = false;

    const show = () => {
        if (multi) {
            wrap.querySelectorAll(".token").forEach(t => t.remove());
            i.before(...picked().map(v => {
                const chip = make("span", "chip token", text(v)), x = make("button", "", "\u2715");
                x.type = "button";
                x.setAttribute("aria-label", "Remove " + text(v));
                x.addEventListener("click", e => {
                    e.stopPropagation();
                    F.set(c.id, picked().filter(o => !same(o, v)), "user");
                    show();
                });
                if (!off) chip.append(x);
                return chip;
            }));
            if (!open) i.value = "";
            i.placeholder = picked().length ? "" : p.placeholder || "";
        } else if (!open || !typed) {
            i.value = text(c.value);
            i.title = i.value.length > 28 ? i.value : "";
        }
    };
    const owner = {
        list() {
            const q = typed ? i.value.trim().toLowerCase() : "";
            const items = q ? choices().filter(x => String(x[0]).toLowerCase().includes(q)) : choices();
            return this.last = {items, isOn: v => multi ? picked().some(o => same(o, v)) : same(c.value, v)};
        },
        pick(n) {
            const v = this.last.items[n]?.[1];
            if (v === undefined) return;
            typed = false;
            if (multi) {
                const have = picked().some(o => same(o, v));
                F.set(c.id, have ? picked().filter(o => !same(o, v)) : [...picked(), v], "user");
                i.value = "";
                show();
                Menu.draw();
                Menu.place();
            } else {
                F.set(c.id, v, "user");
                shut();
                show();
            }
            F.emit(c.id, "select", {index: choices().findIndex(x => same(x[1], v)), value: v, selected: true});
        },
    };
    const start = () => {
        if (open || off) return;
        open = true;
        typed = false;
        wrap.classList.add("open");
        i.setAttribute("aria-expanded", "true");
        if (!multi) i.select();
        Menu.open(owner, wrap);
        F.emit(c.id, "focus");
    };
    const shut = () => {
        if (!open) return;
        open = false;
        wrap.classList.remove("open");
        i.setAttribute("aria-expanded", "false");
        Menu.close(owner);
    };
    wrap.addEventListener("pointerdown", e => {
        if (off || e.target.closest(".token")) return;
        if (open && e.target !== i) {
            e.preventDefault();
            return shut();
        }
        // The click that opens the list selects the text, so typing replaces it.
        // Left to itself the browser would put the caret there afterwards.
        if (e.target !== i || !open) e.preventDefault();
        i.focus();
        start();
    });
    i.addEventListener("focus", () => i.matches(":focus-visible") && !open && i.select());
    i.addEventListener("input", () => {
        if (!open) start();
        typed = true;
        Menu.draw();
    });
    i.addEventListener("keydown", e => {
        if (e.key === "ArrowDown" || e.key === "ArrowUp") {
            e.preventDefault();
            if (!open) start();
            else Menu.move(e.key === "ArrowDown" ? 1 : -1);
        } else if (e.key === "Enter") {
            e.preventDefault();
            if (!open) return start();
            const custom = p.allow_custom_value && typed && i.value.trim();
            if (custom && !choices().some(x => String(x[0]) === i.value.trim())) commit();
            else owner.pick(Math.max(Menu.at, 0));
        } else if (e.key === "Escape" && open) {
            e.stopPropagation();
            shut();
            typed = false;
            show();
        } else if (e.key === "Backspace" && multi && !i.value && picked().length) {
            F.set(c.id, picked().slice(0, -1), "user");
            show();
            if (open) Menu.draw();
        }
    });
    const commit = () => {
        const v = i.value.trim();
        if (typed && p.allow_custom_value && (v || !multi)) F.set(c.id, multi ? [...picked(), v] : v, "user");
        typed = false;
        if (!multi) shut();
        show();
    };
    i.addEventListener("blur", () => {
        shut();
        commit();
        i.value = multi ? "" : text(c.value);
        F.emit(c.id, "blur");
    });
    wrap.append(i, svg(CHEVRON));
    el.append(wrap);
    show();
    c.ui.value = show;
    c.ui.props = ch => {
        if (ch.some(k => k !== "choices")) return false;
        show();
        if (open) Menu.draw();
        return true;
    };
    return el;
};

// ---------------------------------------------------------------- buttons and text

/** A control whose work takes noticeable time says that it is working. */
F.working = async function(c, work) {
    let shown = false;
    const timer = setTimeout(() => {
        shown = true;
        c.workers = (c.workers || 0) + 1;
        c.el.classList?.add("working");
    }, 300);
    try {
        return await work;
    } finally {
        clearTimeout(timer);
        if (shown && !--c.workers) c.el.classList?.remove("working");
    }
};

B.button = B.uploadbutton = B.downloadbutton = function(c) {
    const p = c.props, tool = p.variant === "tool" || (p.elem_classes || EMPTY).includes("tool");
    const b = make("button", tool ? "tbtn" : "gbtn" + (p.variant === "primary" ? " primary" : p.variant === "stop" ? " stop" : ""), c.value ?? "");
    b.type = "button";
    b.disabled = p.interactive === false;
    if (p.min_width) b.style.minWidth = p.min_width + "px";
    if (p.scale != null) b.style.flexGrow = p.scale;
    if (c.type === "uploadbutton") {
        const i = fileField(p, async fs => {
            const refs = (await F.upload(fs)).map(asFile);
            F.set(c.id, p.file_count === "multiple" ? refs : refs[0], "user");
            F.emit(c.id, "upload");
        });
        b.append(i);
        b.addEventListener("click", () => i.click());
    } else b.addEventListener("click", async() => {
        // "Send to img2img" is wired up by the tab it sends to, so that tab has
        // to exist before the click means anything.
        const to = /(?:^|_send_to_)(img2img|inpaint|extras)(?:_tab)?$/.exec(p.elem_id || "")?.[1];
        if (to) await F.working(c, F.build(to === "extras" ? "tab_extras" : "tab_img2img"));
        F.emit(c.id, "click");
    });
    c.ui.value = v => c.type !== "uploadbutton" && (b.textContent = v ?? "");
    c.ui.props = ch => {
        if (ch.some(k => k !== "interactive")) return false;
        b.disabled = p.interactive === false;
        return true;
    };
    return b;
};

const canvasSetup = new Map();          // canvas id -> constructor arguments
/** Canvases are created by a script at page load. Read what it would create and
 *  do it when that canvas is actually shown. */
F.readCanvases = function() {
    canvasSetup.clear();
    const seen = [];
    const Fake = function(...args) {
        seen.push(args);
    };
    for (const h of F.H.values()) {
        if (!h.js || !/new ForgeCanvas\(/.test(h.js)) continue;
        F.guard("read canvas", () => new Function("ForgeCanvas", h.js.slice(h.js.indexOf("{") + 1, h.js.lastIndexOf("}")))(Fake));
        h.js = null;
    }
    for (const a of seen) canvasSetup.set(a[0], a);
};

B.html = function(c) {
    const el = make("div", "html");
    const show = v => {
        el.innerHTML = v ?? "";
        const about = el.querySelector("div.error[data-field]")?.dataset.field;
        if (about) F.guard("point out", () => F.pointOut(about));
        const box = el.querySelector(".forge-container");
        const lazy = el.querySelector(".forge-lazy-canvas[data-forge-init]");
        if (!box) return;
        const args = lazy ? JSON.parse(lazy.dataset.forgeInit) : canvasSetup.get(box.id.replace("container_", ""));
        if (args) afterMount.push(() => F.canvas(args));
    };
    show(c.value);
    c.ui.value = show;
    c.ui.props = ch => !ch.includes("visible");
    return el;
};
B.markdown = function(c) {
    const el = make("div", "md");
    const show = v => el.innerHTML = F.markdown(v);
    show(c.value);
    c.ui.value = show;
    return el;
};
B.json = B.code = B.unknown = function(c) {
    const el = field(c, "data"), pre = make("pre");
    const show = v => pre.textContent = v == null ? "" : typeof v === "string" ? v : JSON.stringify(v, null, 2);
    show(c.value);
    c.ui.value = show;
    el.append(pre);
    return el;
};
B.label = function(c) {
    const el = field(c, "label-out"), out = make("div");
    const show = v => {
        out.replaceChildren();
        if (v?.label != null) out.append(make("b", "", v.label));
        for (const x of v?.confidences || EMPTY) out.append(make("div", "", `${x.label}: ${Math.round(100 * x.confidence)}%`));
    };
    show(c.value);
    c.ui.value = show;
    el.append(out);
    return el;
};
B.highlightedtext = function(c) {
    const el = field(c, "tags"), out = make("div");
    const show = v => out.replaceChildren(...(v || EMPTY).map((t, index) => {
        const b = make("button", "htag", t.token);
        b.type = "button";
        if (t.class_or_confidence != null) b.append(make("b", "", t.class_or_confidence));
        b.addEventListener("click", () => {
            b.classList.toggle("sel");
            F.emit(c.id, "select", {index, value: [t.token, t.class_or_confidence]});
        });
        return b;
    }));
    show(c.value);
    c.ui.value = show;
    el.append(out);
    return el;
};
B.dataset = function(c) {
    const el = field(c, "examples"), list = make("div", "example-list");
    list.append(...(c.props.samples || EMPTY).map((s, index) => {
        const picture = s.find(x => /^image\//.test(x?.mime_type));
        const b = make("button", "gbtn sm", s.filter(x => x !== picture && x != null).map(x => x.orig_name || x).join(", ") || (picture ? "" : "(empty)"));
        if (picture) {
            const img = make("img");
            img.src = F.fileUrl(picture);
            img.loading = "lazy";
            b.prepend(img);
        }
        b.type = "button";
        b.addEventListener("click", () => {
            c.value = index;
            F.emit(c.id, "click");
            F.emit(c.id, "select", {index, value: s});
        });
        return b;
    }));
    el.append(list);
    return el;
};
B.dataframe = function(c) {
    const el = field(c, "table"), t = make("table");
    const show = v => {
        t.replaceChildren();
        const head = t.createTHead().insertRow();
        for (const h of v?.headers || EMPTY) head.append(make("th", "", h));
        const body = t.createTBody();
        for (const r of v?.data || EMPTY) {
            const tr = body.insertRow();
            for (const x of r) tr.insertCell().textContent = x ?? "";
        }
    };
    show(c.value);
    c.ui.value = show;
    el.append(t);
    return el;
};

// ---------------------------------------------------------------- files and pictures

const asFile = f => typeof f === "string" ? {path: f, meta: {_type: "gradio.FileData"}} : f;
F.fileUrl = function(f) {
    if (!f) return "";
    if (typeof f === "string") return f;
    return (f.url || "gradio_api/file=" + f.path).replace(/^\/(?!\/)/, "").replace(/[?#%]/g, m => f.url?.startsWith("http") ? m : encodeURIComponent(m));
};

// What was chosen here is shown from here: over a slow connection, getting the
// same picture back from the server takes as long as sending it did.
const localUrls = new WeakMap(), localPaths = new Map();
const localUrl = file => localUrls.get(file) || localUrls.set(file, URL.createObjectURL(file)).get(file);
F.keepLocal = function(path, file) {
    if (!/^(image|video)\//.test(file.type)) return;
    localPaths.set(path, file);
    if (localPaths.size <= 12) return;
    const [oldest, old] = localPaths.entries().next().value;
    localPaths.delete(oldest);
    if (localUrls.has(old) && ![...localPaths.values()].includes(old)) {
        URL.revokeObjectURL(localUrls.get(old));
        localUrls.delete(old);
    }
};
const shownUrl = v => {
    const file = localPaths.get(typeof v === "string" ? v : v?.path);
    return file ? localUrl(file) : F.fileUrl(v);
};

/** What the page already has of a file on the server, or else its address. */
F.nearest = function(url) {
    const path = url.split("file=")[1]?.split("?")[0];
    if (!path) return url;
    for (const [p, file] of localPaths) if (p.replace(/\\/g, "/") === path) return localUrl(file);
    const shown = [...document.images].find(i => i.complete && i.naturalWidth && decodeURIComponent(i.src.split("file=")[1]?.split("?")[0] || "") === path);
    return shown ? shown.src : url;
};

/** A picture shows as much of itself as has arrived. Until then its box says that
 *  it is loading, over the last live preview if there was one. */
F.arriving = function(img, box, preview) {
    if (!/file=/.test(img.src) || img.complete && img.naturalWidth) return;
    const note = make("div", "arriving-note", "Loading picture\u2026"), under = preview ? make("img", "arriving-under") : null;
    if (under) {
        under.alt = "";
        under.src = preview;
        box.prepend(under);
    }
    const timer = setTimeout(() => box.append(note), 250);
    const done = () => {
        clearTimeout(timer);
        note.remove();
        under?.remove();
    };
    img.addEventListener("load", done, {once: true});
    img.addEventListener("error", done, {once: true});
};

/** "Uploading 43%", over the place the file goes to. */
F.uploadNote = function(zone, files, cancel) {
    const size = n => n >= 1e6 ? (n / 1e6).toFixed(1) + " MB" : Math.ceil(n / 1e3) + " KB";
    const note = make("div", "sending"), text = make("span"), bar = make("progress");
    note.setAttribute("role", "status");
    bar.max = 1;
    note.append(text, bar);
    if (cancel) {
        const b = make("button", "gbtn sm", "Cancel");
        b.type = "button";
        b.addEventListener("click", e => {
            e.stopPropagation();
            cancel();
        });
        note.append(b);
    }
    const what = files.length > 1 ? files.length + " files" : "";
    const show = (at, all) => {
        bar.value = all ? at / all : 0;
        text.textContent = at < all || !all ? `Uploading ${what} ${Math.floor(bar.value * 100)}%${all ? " of " + size(all) : ""}`.replace("  ", " ") : "Uploaded. One moment\u2026";
    };
    show(0, files.reduce((n, f) => n + f.size, 0));
    const timer = setTimeout(() => {            // nothing flashes by on a fast connection
        if (zone) zone.note = note;
        else note.classList.add("floating");
        (zone || document.body).append(note);
    }, 250);
    return {show, done() {
        clearTimeout(timer);
        if (zone?.note === note) zone.note = null;
        note.remove();
    }};
};

/** A file field, kept in the page: extensions put files into it themselves. */
function fileField({file_count, file_types}, then) {
    const i = make("input");
    i.type = "file";
    i.hidden = true;
    i.multiple = file_count === "multiple" || file_count === "directory";
    if (file_types) i.accept = file_types.map(t => t.startsWith(".") ? t : t + "/*").join(",");
    i.addEventListener("click", e => e.stopPropagation());
    i.addEventListener("change", () => {
        const files = [...i.files];
        i.value = "";                       // so that the same file can be chosen again
        if (files.length) F.guard("pick", () => then(files));
    });
    return i;
}

/** Make an element take files by click, drop and paste. */
function dropZone(el, opts, take) {
    const run = async files => {
        files = opts.pictures ? files.filter(f => /^(image|video)\//.test(f.type)) : files;
        if (!files.length) return;
        el.classList.add("busy");
        const work = take(opts.file_count === "multiple" ? files : files.slice(0, 1));
        // Generate waits for these, or it would run with the picture before this one
        const entry = {promise: work.catch(() => {})}, waiting = window._forgeCanvasPending ||= new Set();
        waiting.add(entry);
        try {
            await work;
        } catch (e) {
            if (!e.cancelled) F.toast?.("Upload failed: " + e.message, "error");
        } finally {
            waiting.delete(entry);
            el.classList.remove("busy");
        }
    };
    const input = el.input = fileField(opts, run);
    el.append(input);
    el.addEventListener("click", e => e.target.closest("button,a,img,video,canvas,.paint-bar") || input.click());
    el.addEventListener("dragover", e => {
        e.preventDefault();
        el.classList.add("drag");
    });
    el.addEventListener("dragleave", () => el.classList.remove("drag"));
    el.addEventListener("drop", async e => {
        e.preventDefault();
        e.stopPropagation();
        el.classList.remove("drag");
        run(await F.droppedFiles(e.dataTransfer, opts.pictures));
    });
    el.takeFiles = run;
    el.classList.add("takes-files");
}

/** What was dropped, also when it is a picture dragged from a page rather than a file. */
F.droppedFiles = async function(data, pictures = true) {
    const files = [...data.files], url = !files.length && pictures && data.getData("text/uri-list").split("\n")[0].trim();
    if (!url) return files;
    try {
        const r = await fetch(url), blob = await r.blob();
        if (!r.ok) throw new Error(r.statusText);
        return [new File([blob], decodeURIComponent(url.split("/").pop()) || "image.png", {type: blob.type})];
    } catch (e) {
        F.toast("That site does not let its picture be taken. Save it first, then drop the file.", "warning");
        return [];
    }
};

/** Clear a zone, but keep its file field and how far an upload is. */
const empty = zone => zone.replaceChildren(...[zone.input, zone.note].filter(Boolean));
const dataFile = canvas => {
    const url = canvas.toDataURL("image/png");
    return {path: url, url, orig_name: "canvas.png", meta: {_type: "gradio.FileData"}};
};

/** A brush over a picture. What is painted travels with the picture's value,
 *  so a handler always gets what was on screen when it was started. */
function paint(c, img, pic, zone) {
    const p = c.props, canvas = make("canvas"), ctx = canvas.getContext("2d"), strokes = [], bar = make("div", "paint-bar");
    const color = p.brush_color || [p.brush?.default_color, p.brush?.colors?.[0]].find(x => x && x !== "auto" && typeof x === "string") || "#ffffff";
    let base = null, erase = false;
    pic.classList.add("paint");
    const size = make("input"), num = make("input"), numwrap = make("div", "numwrap");
    size.type = "range";
    num.type = "number";
    c.brush ??= p.brush?.default_size > 0 ? p.brush.default_size : 40;
    for (const i of [size, num]) {
        i.min = 1;
        i.max = 200;
        i.step = 1;
        i.value = c.brush;
        i.setAttribute("aria-label", "Brush size");
    }
    const brush = (v, typing) => {
        size.value = c.brush = Math.min(200, Math.max(1, Math.round(v) || 1));
        if (!typing) num.value = c.brush;       // a number half typed is left alone
    };
    size.addEventListener("input", () => brush(+size.value));
    num.addEventListener("input", () => brush(+num.value, true));
    num.addEventListener("change", () => brush(+num.value));
    numwrap.append(num, arrows(num, brush, () => {}));
    const draw = s => {
        ctx.globalCompositeOperation = s.erase ? "destination-out" : "source-over";
        ctx.strokeStyle = ctx.fillStyle = color;
        ctx.lineWidth = s.width;
        ctx.lineCap = ctx.lineJoin = "round";
        ctx.beginPath();
        ctx.moveTo(...s.points[0]);
        for (const q of s.points) ctx.lineTo(...q);
        ctx.stroke();
    };
    const redraw = () => {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.globalCompositeOperation = "source-over";
        if (base) ctx.drawImage(base, 0, 0, canvas.width, canvas.height);
        strokes.forEach(draw);
    };
    const keep = () => {
        const v = typeof c.value === "string" ? {path: c.value, url: c.value} : {...c.value};
        delete v.mask;
        if (base || strokes.length) v.mask = dataFile(canvas);
        F.set(c.id, v, "user");
    };
    const start = () => {
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        const mask = c.value?.mask;
        if (!mask) return;
        const m = new Image();
        m.onload = () => {
            base = m;
            redraw();
        };
        m.src = F.fileUrl(mask);
    };
    img.complete && img.naturalWidth ? start() : img.addEventListener("load", start, {once: true});
    canvas.addEventListener("contextmenu", e => e.preventDefault());
    canvas.addEventListener("pointerdown", e => {
        if (e.button === 1 || !canvas.width) return;
        e.preventDefault();
        canvas.setPointerCapture(e.pointerId);
        const r = canvas.getBoundingClientRect(), k = canvas.width / r.width;
        const at = m => [(m.clientX - r.left) * k, (m.clientY - r.top) * canvas.height / r.height];
        const s = {erase: erase || e.button === 2, width: c.brush * k, points: [at(e)]};       // the right button erases
        strokes.push(s);
        draw(s);
        canvas.onpointermove = m => {
            for (const q of m.getCoalescedEvents?.() || [m]) s.points.push(at(q));
            draw(s);
        };
        canvas.onpointerup = canvas.onpointercancel = () => {
            canvas.onpointermove = canvas.onpointerup = canvas.onpointercancel = null;
            keep();
        };
    });
    const button = (text, tip, act) => {
        const b = make("button", "gbtn sm", text);
        b.type = "button";
        b.dataset.tip = tip;
        b.addEventListener("click", () => act(b));
        bar.append(b);
    };
    bar.append(make("span", "", "Brush"), size, numwrap);
    button("Erase", "Erase instead of paint. The right mouse button always erases.", b => b.classList.toggle("primary", erase = !erase));
    button("Undo", "Take back the last stroke", () => {
        if (!strokes.pop()) return;
        redraw();
        keep();
    });
    button("Clear", "Remove everything painted", () => {
        strokes.length = 0;
        base = null;
        redraw();
        keep();
    });
    pic.append(canvas);
    zone.append(bar);
}

B.image = B.imageeditor = function(c) {
    const p = c.props, el = field(c, "image"), zone = make("div", "upz");
    const edit = F.editable(c);
    if (typeof p.height === "number") el.style.setProperty("--max-h", p.height + "px");
    const paints = edit && (c.type === "imageeditor" || p.tool === "sketch");
    const show = (v, sending) => {
        empty(zone);
        el.classList.toggle("filled", !!v);
        if (!v) {
            zone.append(svg(PICTURE, 22), make("span", "", edit ? "Drop an image here, paste one, or click to choose" : ""));
            if (paints && c.type === "imageeditor") {
                const b = make("button", "gbtn sm", "Start with an empty canvas");
                b.type = "button";
                b.addEventListener("click", () => {
                    const n = make("canvas");
                    [n.width, n.height] = p.crop_size?.[0] > 0 ? p.crop_size : p.canvas_size || [1024, 1024];
                    F.set(c.id, dataFile(n), "user");
                    show(c.value);
                });
                zone.append(b);
            }
            return;
        }
        const img = make("img"), pic = make("div", "pic");
        img.src = sending ? localUrl(v) : shownUrl(v);
        img.alt = p.label || "";
        pic.append(img);
        zone.append(pic);
        if (sending) return;
        F.arriving(img, zone);
        if (paints) paint(c, img, pic, zone);
        if (edit) {
            const x = make("button", "clr", "\u2715");
            x.type = "button";
            x.title = "Remove Image";
            x.setAttribute("aria-label", "Remove Image");
            x.addEventListener("click", () => {
                F.set(c.id, null, "user");
                show(null);
                F.emit(c.id, "clear");
            });
            zone.append(x);
        }
    };
    if (edit) dropZone(zone, {pictures: true, file_types: ["image"]}, async files => {
        show(files[0], true);
        try {
            const [ref] = await F.arrives(c.id, F.upload(files, zone));
            F.set(c.id, asFile(ref), "user");
        } finally {
            show(c.value);
        }
        F.emit(c.id, "upload");
    });
    show(c.value);
    c.ui.value = show;
    el.append(zone);
    return el;
};

B.video = function(c) {
    const el = field(c, "image"), zone = make("div", "upz"), edit = F.editable(c);
    const show = v => {
        empty(zone);
        const f = v?.video || v;
        if (!f) return zone.append(make("span", "", edit ? "Drop a video here, or click to choose" : ""));
        const m = make("video");
        m.controls = true;
        m.src = shownUrl(f);
        zone.append(m);
    };
    if (edit) dropZone(zone, {pictures: true, file_types: ["video"]}, async files => {
        const [ref] = await F.arrives(c.id, F.upload(files, zone));
        F.set(c.id, asFile(ref), "user");
        show(c.value);
        F.emit(c.id, "upload");
    });
    show(c.value);
    c.ui.value = show;
    el.append(zone);
    return el;
};

const size = n => n == null ? "" : n < 1024 ? n + " B" : n < 1048576 ? (n / 1024).toFixed(0) + " KB" : (n / 1048576).toFixed(1) + " MB";
B.file = B.files = function(c) {
    const p = c.props, el = field(c, "file"), many = p.file_count === "multiple" || p.file_count === "directory", edit = F.editable(c);
    const list = make("div", "file-list"), zone = make("div", "upz small");
    const files = () => c.value ? [].concat(c.value) : [];
    const show = () => {
        list.replaceChildren(...files().map(f => {
            const row = make("div", "file-row"), a = make("a", "", f.orig_name || String(f.path || f).split(/[\\/]/).pop());
            a.href = F.fileUrl(f);
            a.download = a.textContent;
            row.append(a, make("small", "", size(f.size)));
            if (edit) {
                const x = make("button", "", "\u2715");
                x.type = "button";
                x.setAttribute("aria-label", "Remove " + a.textContent);
                x.addEventListener("click", () => {
                    const left = files().filter(o => o !== f);
                    F.set(c.id, left.length ? (many ? left : left[0]) : null, "user");
                    show();
                });
                row.append(x);
            }
            return row;
        }));
    };
    if (edit) {
        zone.append(make("span", "", many ? "Drop files here, or click to choose" : "Drop a file here, or click to choose"));
        dropZone(zone, p, async fs => {
            const refs = (await F.arrives(c.id, F.upload(fs, zone))).map(asFile);
            F.set(c.id, many ? [...files(), ...refs] : refs[0], "user");
            show();
            F.emit(c.id, "upload");
        });
        el.append(zone);
    }
    show();
    el.append(list);
    c.ui.value = show;
    return el;
};

/** A gallery shows its pictures as a grid; one is selected, and that is the
 *  one the buttons below it act on. */
B.gallery = function(c) {
    const p = c.props, el = field(c, "gallery-ctl"), g = make("div", "gallery"), grid = make("div", "ggrid"), edit = p.interactive !== false && (p.interactive || F.editable(c) && !usedAsOutput.has(c.id));
    c.sel = -1;
    const items = () => c.value || EMPTY;
    const select = (n, tell = true) => {
        c.sel = n;
        [...grid.children].forEach((x, i) => {
            x.classList.toggle("selected", i === n);
            x.classList.toggle("sel", i === n);
        });
        if (tell && items()[n]) F.emit(c.id, "select", {index: n, value: items()[n]});
        if (tell) F.onGallery?.(c);
    };
    const show = () => {
        const list = items();
        g.classList.toggle("ran", !!list.length);
        grid.style.setProperty("--cols", list.length <= 1 ? 1 : Math.min(list.length <= 4 ? 2 : 4, list.length));
        grid.replaceChildren(...list.map((x, i) => {
            const cell = make("div", "gcell thumbnail-item thumbnail-small"), file = x.image || x.video || x;
            const m = make(x.video ? "video" : "img");
            m.src = F.fileUrl(file);
            if (x.video) m.controls = true;
            else m.decoding = "async";
            cell.append(m);
            if (!x.video) F.arriving(m, cell, list.length === 1 && c.lastPreview);
            if (x.caption) cell.append(make("div", "cap", x.caption));
            const big = make("button", "gexp", "\u2922");
            big.type = "button";
            big.title = "Full size";
            big.addEventListener("click", e => {
                e.stopPropagation();
                select(i);
                F.lightbox?.(c, i);
            });
            cell.append(big);
            cell.tabIndex = 0;
            cell.addEventListener("click", () => c.sel === i ? F.lightbox?.(c, i) : select(i));
            cell.addEventListener("auxclick", e => e.button === 1 && !x.video && open(m.src, "_blank", "noopener"));
            cell.addEventListener("mousedown", e => e.button === 1 && e.preventDefault());
            cell.addEventListener("keydown", e => {
                const by = {ArrowLeft: -1, ArrowRight: 1}[e.key], next = by && grid.children[i + by];
                if (e.key === "Enter" && e.target === cell) cell.click();
                if (!next) return;
                e.preventDefault();
                select(i + by);
                next.focus();
            });
            return cell;
        }));
        c.lastPreview = null;
        select(list.length ? 0 : -1, false);
    };
    const empty = make("div", "gempty");
    empty.append(svg(PICTURE, 20));
    g.append(empty, grid);
    if (edit) dropZone(g, {pictures: true, file_count: "multiple", file_types: ["image"]}, async files => {
        const refs = await F.arrives(c.id, F.upload(files, g));
        F.set(c.id, [...items(), ...refs.map(r => ({image: asFile(r), caption: null}))], "user");
        show();
        F.emit(c.id, "upload");
    });
    show();
    c.ui.value = show;
    c.ui.select = select;
    c.ui.box = g;
    el.append(g);
    return el;
};

document.addEventListener("paste", e => {
    const files = [...e.clipboardData?.files || EMPTY];
    if (!files.length || e.target.closest?.(".forge-container")) return;
    if (document.querySelector(".forge-container:hover")) return;
    // the zone under the mouse, else the only one on screen, else the first that is still empty
    const zones = [...document.querySelectorAll(".takes-files")].filter(z => z.offsetParent);
    const zone = zones.find(z => z.matches(":hover")) || (zones.length === 1 ? zones[0] : zones.find(z => !z.closest(".filled") && z.matches(".upz")));
    if (!zone) return;
    e.preventDefault();
    zone.takeFiles(files);
});
