/* LoRA, checkpoint and embedding cards. Loaded when their tab is first opened,
 * shared between txt2img and img2img. */
"use strict";

const cardData = new Map();         // page name -> promise of its cards
const cardLists = new Set();        // what is on screen, to redraw

const fetchCards = (page, refresh) => {
    const p = F.api("/fastui/networks?" + new URLSearchParams({page, ...(refresh ? {refresh: "true"} : {})}), {timeout: 120000});
    cardData.set(page, p);
    p.catch(() => cardData.get(page) === p && cardData.delete(page));
    return p;
};

F.special = c => /_cards_html$/.test(c.props.elem_id || "") ? cardPage : null;

const SORTS = [["default", "Default order"], ["name", "Name"], ["date_created", "Date added"], ["date_modified", "Date changed"]];

function cardPage(c) {
    const [, tab, page] = /^([^_]+)_(.+)_cards_html$/.exec(c.props.elem_id);
    const el = F.make("div", "cards-page"), bar = F.make("div", "cards-bar"), dirs = F.make("div", "cards-dirs"), list = F.make("div", "cards");
    const search = F.make("input"), sort = F.make("select"), way = F.make("button", "tbtn sm", "\u2191"), again = F.make("button", "tbtn sm", "\u21bb"), tree = F.make("button", "tbtn sm", "\ud83d\udcc1");
    search.type = "search";
    search.placeholder = "Search";
    search.setAttribute("aria-label", "Search cards");
    sort.setAttribute("aria-label", "Sort by");
    sort.append(...SORTS.map(([v, t]) => new Option(t, v)));
    way.type = again.type = tree.type = "button";
    way.dataset.tip = "Reverse the order";
    again.dataset.tip = "Look for new files";
    tree.dataset.tip = "Show or hide the folders";
    const showDirs = on => {
        dirs.hidden = !on;
        tree.setAttribute("aria-pressed", String(on));
    };
    showDirs(localGet("fastui.folders") ? localGet("fastui.folders") === "1" : opts.extra_networks_tree_view_default_enabled !== false);
    tree.addEventListener("click", () => {
        showDirs(dirs.hidden);
        localSet("fastui.folders", dirs.hidden ? "0" : "1");
    });
    const saved = JSON.parse(localGet("fastui.sort." + page) || "[]");
    sort.value = saved[0] || opts.extra_networks_card_order_field?.toLowerCase().replace(" ", "_") || "default";
    if (!sort.value) sort.value = "default";
    let down = saved[1] ?? opts.extra_networks_card_order === "Descending", dir = "", data = null;

    const setWay = () => way.textContent = down ? "\u2193" : "\u2191";
    setWay();
    const order = () => {
        const k = sort.value;
        const cards = [...data.cards].sort((a, b) => {
            const x = a.sort[k] ?? a.name, y = b.sort[k] ?? b.name;
            return typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y), undefined, {numeric: true});
        });
        if (down) cards.reverse();
        list.replaceChildren(...cards.map(x => own.get(x)));
    };
    const filter = () => {
        if (!data) return;
        const words = search.value.toLowerCase().split(/\s+/).filter(Boolean);
        const mode = ["sd", "xl", "flux"].includes(F.value("forge_ui_preset")) && !opts.lora_filter_disabled ? F.value("forge_ui_preset") : null;
        const VERSIONS = {sd: ["SdVersion.SD1", "SdVersion.SD2"], xl: ["SdVersion.SDXL"], flux: ["SdVersion.Flux"]};
        let shown = 0;
        for (const x of data.cards) {
            let ok = words.every(w => x.text.includes(w)) && (!dir || x.folder === dir || x.folder.startsWith(dir + "/"));
            if (ok && mode && !dir && !/(^|[\s/])(sd|xl|flux)\//.test(search.value.toLowerCase().replace(/\\/g, "/"))) {
                if (x.version && x.version !== "SdVersion.Unknown" && !VERSIONS[mode].includes(x.version)) ok = false;
                const m = /(?:^|[\s/])(sd|xl|flux)\//.exec(x.text);
                if (m && m[1] !== mode) ok = false;
            }
            if (x.search_only && search.value.trim().length < 4) ok = false;
            own.get(x).hidden = !ok;
            shown += ok;
        }
        none.hidden = shown > 0;
        none.textContent = data.cards.length ? "No cards match." : "Nothing here yet. Put files in the model folder, then press \u21bb.";
    };
    const none = F.make("p", "dim");
    none.hidden = true;
    const own = new Map();              // card data -> its element on this page

    const draw = d => {
        data = d;
        own.clear();
        const folders = new Set();
        for (const x of d.cards) {
            const path = String(x.file || "").replace(/\\/g, "/").replace(/^\//, "");
            const parts = path.split("/");
            x.folder = parts.slice(0, -1).join("/");
            x.text ??= `${x.search} ${x.name} ${x.description}`.toLowerCase().replace(/\\/g, "/");
            for (let i = 1; i < parts.length; i++) folders.add(parts.slice(0, i).join("/"));
            own.set(x, card(x));
        }
        if (opts.extra_networks_show_hidden_directories === false) for (const f of folders) if (/(^|\/)\./.test(f)) folders.delete(f);
        dirs.replaceChildren(...(folders.size ? ["", ...[...folders].sort()] : []).map(f => {
            const b = F.make("button", "gbtn sm" + (f === dir ? " primary" : ""), f || "All");
            b.type = "button";
            b.addEventListener("click", () => {
                dir = f;
                for (const o of dirs.children) o.classList.toggle("primary", o === b);
                filter();
            });
            return b;
        }));
        order();
        filter();
    };
    const card = x => {
        const b = F.make("div", "card");
        b.dataset.name = x.name;
        b.tabIndex = 0;
        b.setAttribute("role", "button");
        if (x.preview) {
            const img = F.make("img", "preview");
            img.loading = "lazy";
            img.decoding = "async";
            img.alt = "";
            img.src = x.preview;
            b.append(img);
        }
        const tools = F.make("div", "card-tools");
        const tool = (text, tip, act) => {
            const t = F.make("button", "", text);
            t.type = "button";
            t.dataset.tip = tip;
            t.addEventListener("click", e => {
                e.stopPropagation();
                act();
            });
            tools.append(t);
        };
        tool("\u2398", "Copy file path", () => navigator.clipboard.writeText(x.path).then(() => F.toast("Copied.", "info")));
        if (x.has_metadata) tool("\u2139", "Show the file's own metadata", () => showMetadata(page, x.name));
        tool("\u270e", "Edit description and notes", () => editMetadata(tab, page, x.name));
        const text = F.make("div", "card-text");
        text.append(F.make("b", "", x.name));
        if (x.description) {
            const small = F.make("small");
            if (opts.extra_networks_card_description_is_html) small.innerHTML = clean(x.description);
            else small.textContent = x.description;
            text.append(small);
        }
        b.append(tools, text);
        const use = () => F.guard("use card", () => useCard(tab, x, data.negative));
        b.addEventListener("click", use);
        b.addEventListener("keydown", e => e.key === "Enter" && e.target === b && use());
        return b;
    };

    const load = refresh => {
        again.disabled = true;
        if (!data) list.replaceChildren(F.make("p", "dim", "Loading\u2026"));
        return (!refresh && cardData.get(page) || fetchCards(page, refresh)).then(draw, e => {
            list.replaceChildren(F.make("p", "dim", "Could not load the cards: " + e.message));
        }).finally(() => again.disabled = false);
    };
    const entry = {page, el, filter, load};
    cardLists.add(entry);
    search.addEventListener("input", filter);
    const store = () => localSet("fastui.sort." + page, JSON.stringify([sort.value, down]));
    sort.addEventListener("change", () => {
        store();
        if (data) order();
    });
    way.addEventListener("click", () => {
        down = !down;
        setWay();
        store();
        if (data) order();
    });
    again.addEventListener("click", () => {
        fetchCards(page, true);
        for (const l of cardLists) if (l.page === page) l.load();
    });
    bar.append(search, sort, way, tree, again);
    el.append(bar, ...(page === "lora" ? [replaceBar(tab, () => data?.cards)] : []), dirs, list, none);
    load();
    return el;
}

F.filterCards = () => {
    for (const l of cardLists) l.el.isConnected ? l.filter() : cardLists.delete(l);
};
F.reloadCards = page => {
    cardData.delete(page);
    for (const l of cardLists) if (l.page === page) l.load();
};

// ---------------------------------------------------------------- replacing words in the prompt

/** Replace whole words in a prompt; returns the new text and how many there were. Inside
 *  <lora:...> only a complete name counts, and only when a LoRA of the new name exists:
 *  a keyword is often part of the name of its LoRA. */
F.replaceWords = function(text, find, put, isNetwork) {
    const edge = "[\\p{L}\\p{N}_-]", words = new RegExp(`(?<!${edge})${escapeRe(find).replace(/\s+/g, "\\s+")}(?!${edge})`, "giu");
    let count = 0;
    const next = text.replace(/<([^:<>]+):([^:<>]+)([^<>]*)>|[^<]+|</g, (part, kind, name, rest) => {
        if (!name) return part.replace(words, () => (count++, put));
        if (name.toLowerCase() !== find.toLowerCase() || !isNetwork(put)) return part;
        count++;
        return `<${kind}:${put}${rest}>`;
    });
    return {next, count};
};

function replaceBar(tab, cards) {
    const prompt = tab + "_prompt", bar = F.make("div", "cards-bar words-bar");
    const field = label => {
        const i = F.make("input");
        i.type = "text";
        i.placeholder = label;
        i.setAttribute("aria-label", label);
        i.setAttribute("list", `${tab}_used_words`);
        i.spellcheck = false;
        return i;
    };
    const button = (text, tip) => {
        const b = F.make("button", "gbtn sm", text);
        b.type = "button";
        b.dataset.tip = tip;
        return b;
    };
    const find = field("Word in the prompt"), put = field("Replace with");
    const flip = button("\u21c4", "Swap the two words"), go = button("Replace", "Replace it everywhere in the prompt (whole words only)"), undo = button("Undo", "Put the prompt back as it was");
    const said = F.make("span", "dim"), used = F.make("datalist");
    said.setAttribute("role", "status");
    used.id = `${tab}_used_words`;
    const recent = () => F.guard("used words", () => JSON.parse(localGet("fastui.words") || "[]")) || [];
    const offer = () => used.replaceChildren(...recent().map(w => new Option(w)));
    const isNetwork = name => !!cards()?.some(x => x.name.toLowerCase() === name.toLowerCase());
    const result = () => F.replaceWords(F.value(prompt) || "", find.value.trim(), put.value.trim(), isNetwork);
    let before = null, after = null;
    const show = () => {
        const n = find.value.trim() ? result().count : 0;
        go.disabled = !n;
        go.textContent = n && !put.value.trim() ? "Remove" : "Replace";
        undo.hidden = before === null || F.value(prompt) !== after;     // not over what was typed since
        said.textContent = !find.value.trim() ? "" : n ? `${n} in the prompt` : "Not in the prompt";
    };
    const run = () => {
        if (!find.value.trim()) return;
        const {next, count} = result(), words = [put.value.trim(), find.value.trim()].filter(Boolean);
        if (!count) return show();
        before = F.value(prompt);
        after = next;
        F.setByName(prompt, next, "script");
        localSet("fastui.words", JSON.stringify([...new Set([...words, ...recent()])].slice(0, 30)));
        show();
        said.textContent = `${count} ${put.value.trim() ? "replaced" : "removed"}`;
    };
    go.addEventListener("click", run);
    undo.addEventListener("click", () => {
        F.setByName(prompt, before, "script");
        before = null;
        show();
    });
    flip.addEventListener("click", () => {
        [find.value, put.value] = [put.value, find.value];
        show();
    });
    for (const i of [find, put]) {
        i.addEventListener("focus", () => {
            offer();
            show();
        });
        i.addEventListener("input", show);
        i.addEventListener("keydown", e => {
            if (e.key !== "Enter" || e.ctrlKey || e.altKey || e.metaKey) return;
            e.preventDefault();
            run();
        });
    }
    F.watch(F.byName.get(prompt), show);
    bar.append(find, flip, put, go, undo, said, used);
    show();
    return bar;
}

// ---------------------------------------------------------------- using a card

const lastPrompt = {};              // tab -> prompt box used last
document.addEventListener("focusin", e => {
    const box = e.target.closest?.(".prompt");
    const m = box && /^(txt2img|img2img)_(neg_)?prompt$/.exec(box.id);
    if (m) lastPrompt[m[1]] = box.id;
});

const jsText = expr => expr ? F.guard("card text", () => new Function("opts", "return " + expr)(opts)) || "" : "";
const escapeRe = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** Add a network to a prompt, or take it out if it is already there. */
function togglePrompt(name, text) {
    const now = F.value(name) || "", sep = opts.extra_networks_add_text_separator ?? " ";
    const net = /<([^:>]+:[^:>]+):[^>]*>/.exec(text);
    let next;
    if (net) {
        const extra = text.slice(net.index + net[0].length);
        next = now.replace(new RegExp(`(?:${escapeRe(sep)})?<${escapeRe(net[1])}:[^>]*>(?:${escapeRe(extra)})?`, "g"), "");
    } else next = now.replace(new RegExp(`(?:${escapeRe(sep)})?${escapeRe(text)}`, "g"), "");
    F.setByName(name, next !== now ? next : now + sep + text, "script");
}
function useCard(tab, x, allowNegative) {
    if (x.onclick) return new Function(x.onclick)();
    const text = jsText(x.prompt), negative = jsText(x.negative);
    if (negative) {
        togglePrompt(tab + "_prompt", text);
        togglePrompt(tab + "_neg_prompt", negative);
    } else togglePrompt(allowNegative && lastPrompt[tab] || tab + "_prompt", text);
}

function editMetadata(tab, page, name) {
    const id = `${tab}_${page}_edit_user_metadata`;
    F.setByName(id + "_name", name, "script");
    F.click(id + "_button");
    popupId(id);
}
async function showMetadata(page, name) {
    let r;
    try {
        r = await F.api("/sd_extra_networks/metadata?" + new URLSearchParams({page: page === "textual_inversion" ? "textual inversion" : page, item: name}), {patience: 5000});
    } catch (e) {
        return F.toast(e.message, "error");
    }
    const table = F.make("table", "popup-table");
    const rows = (o, depth) => {
        for (let [k, v] of Object.entries(o)) {
            if (typeof v === "string" && /^[[{]/.test(v)) v = F.guard("parse", () => JSON.parse(v)) ?? v;
            const tr = table.insertRow(), key = tr.insertCell();
            key.textContent = k;
            key.style.paddingLeft = 0.5 + depth + "em";
            const cell = tr.insertCell();
            if (v && typeof v === "object" && Object.keys(v).length && depth < 4) rows(v, depth + 1);
            else cell.textContent = typeof v === "object" ? JSON.stringify(v) : String(v);
        }
    };
    const parsed = F.guard("parse", () => JSON.parse(r.metadata));
    if (!parsed) return F.toast("This file has no readable metadata.", "warning");
    rows(parsed, 0);
    popup(table);
}
