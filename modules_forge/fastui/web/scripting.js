/* Controls by the names people see, for the assistant and for profiles saved on
 * the classic page. Both know a control as "Hires. fix > Denoising strength".
 */
"use strict";
(() => {
    const KINDS = ["slider", "number", "text", "color", "dropdown", "checkbox", "tab", "radio"];
    // Live decorations are not part of a name: "ControlNet Unit 1[Depth]", "ControlNet Integrated1 unit".
    const plain = s => String(s || "").split("\n")[0].replace(/\[[^\]]*\]/g, "").replace(/\d+\s*units?$/i, "").replace(/\s+/g, " ").trim();
    const loose = s => plain(String(s).split("\u25bc")[0].toLowerCase()).replace(/\d+\s*units?/g, "").replace(/\s+/g, " ").trim();
    const nodeOf = name => F.nodes.get(F.byName.get(name));
    const topTabs = () => (nodeOf("tabs")?.children || []).map(n => F.C.get(n.id)).filter(c => c?.type === "tabitem" && isShown(c));

    const put = async(c, v) => {
        await F.set(c.id, v, "script");
        if (c.type === "dropdown") await F.emit(c.id, "select", {index: (c.props.choices || []).findIndex(x => same(x[1], v)), value: v, selected: true});
    };
    const textOf = (c, v) => String((c.props.choices || []).find(x => same(x[1], v))?.[0] ?? v ?? "");
    const choose = (c, want) => {
        const all = c.props.choices || [], w = String(want).trim().toLowerCase(), t = x => String(x[0]).trim().toLowerCase();
        const hit = all.find(x => t(x) === w) || w && (all.find(x => t(x).includes(w)) || all.find(x => t(x) && w.includes(t(x))));
        if (hit) return hit[1];
        if (c.props.allow_custom_value) return want;
        const some = all.slice(0, 12).map(x => x[0]).join(" | ");
        throw new Error(`no option matching "${want}"` + (some ? ` \u2014 options: ${some}` : " (the list is empty; it may need its refresh button)"));
    };
    const amount = (c, v) => {
        const n = parseFloat(v), {minimum: lo, maximum: hi} = c.props;
        if (!isFinite(n)) throw new Error(`"${v}" is not a number`);
        return Math.min(hi ?? n, Math.max(lo ?? n, n));
    };
    const truth = v => v === true || String(v).toLowerCase() === "true";

    /** Every control in a tab (default: the open one), as {kind, label, get, set, ...}. */
    function controls(root, {all = false} = {}) {
        const found = [];
        const add = (kind, c, label, at, more) => {
            label = plain(label);
            if (!label) return;
            const acc = plain(at.acc), tab = at.tab?.inside ? plain(at.tab.name) : "";
            const prefix = tab && acc && tab.split(" ")[0] === acc.split(" ")[0] ? tab : tab ? (acc ? acc + " > " : "") + tab : acc;
            if (prefix && !label.startsWith(prefix)) label = prefix + " > " + label;
            if (!prefix && label === "Dropdown") return;       // names nothing
            found.push({kind, label, el: c.el, comp: c, hidden: !c.el?.offsetParent, ...more});
        };
        (function walk(n, at) {
            const c = F.C.get(n.id), p = c?.props || {}, cls = p.elem_classes || [];
            if (c && !all && !isShown(c)) return;
            if (cls.some(x => x.startsWith("logical_image_"))) return;      // pictures, not settings
            const name = p.label || p.placeholder || "";
            switch (c?.type) {
            case "accordion": {
                at = {...at, acc: p.label};
                const sw = p.elem_id && F.comp(p.elem_id + "-checkbox");
                if (sw) add("checkbox", {...sw, el: c.el}, p.label, at, {get: () => String(!!F.get(sw.id)), set: v => put(sw, truth(v))});
                break;
            }
            case "tabitem":
                at = {...at, tab: {name: p.label, inside: !!at.acc}};
                break;
            case "tabs": {
                const items = n.children.map(x => F.C.get(x.id)).filter(t => t?.type === "tabitem" && isShown(t));
                if (!p.elem_id || p.elem_id === "tabs" || /_extra_tabs$/.test(p.elem_id) || items.length < 2) break;
                const options = items.map(t => t.props.label);
                add("tab", c, p.elem_id.replace(/^(img2img|txt2img)_/, "").replace(/_/g, " "), at, {
                    options,
                    get: () => c.ui?.tab?.t.props.label ?? items.find(t => t.props.id === p.selected)?.props.label ?? options[0],
                    set: async v => {
                        const w = String(v).trim().toLowerCase();
                        const hit = items.find(t => t.props.label.toLowerCase() === w) || items.find(t => t.props.label.toLowerCase().includes(w));
                        if (!hit) throw new Error(`no tab named "${v}"`);
                        if (c.ui?.select) c.ui.select(hit.props.id ?? hit.props.label);
                        else p.selected = hit.props.id;
                    },
                });
                break;
            }
            case "slider":
                add("slider", c, name, at, {min: p.minimum, max: p.maximum, step: p.step, get: () => String(F.get(c.id) ?? ""), set: v => put(c, amount(c, v))});
                break;
            case "number":
                add("number", c, name, at, {get: () => String(F.get(c.id) ?? ""), set: v => put(c, amount(c, v))});
                break;
            case "textbox":
                if (p.interactive !== false && !cls.includes("webui-hidden-mounted")) add("text", c, name, at, {get: () => String(F.get(c.id) ?? ""), set: v => put(c, String(v))});
                break;
            case "colorpicker":
                add("color", c, name, at, {get: () => String(F.get(c.id) ?? ""), set: v => put(c, String(v))});
                break;
            case "checkbox":
                if (!/-checkbox$/.test(p.elem_id || "")) add("checkbox", c, name, at, {get: () => String(!!F.get(c.id)), set: v => put(c, truth(v))});
                break;
            case "checkboxgroup":
                for (const [text, v] of p.choices || []) {
                    const has = () => (F.get(c.id) || []).some(x => same(x, v));
                    add("checkbox", c, text, at, {get: () => String(has()), set: on => truth(on) === has() ? null : put(c, truth(on) ? [...F.get(c.id) || [], v] : F.get(c.id).filter(x => !same(x, v)))});
                }
                break;
            case "radio":
                add("radio", c, name, at, {options: (p.choices || []).map(x => String(x[0])), get: () => textOf(c, F.get(c.id)), set: v => put(c, choose(c, v))});
                break;
            case "dropdown":
                add("dropdown", c, name || "Dropdown", at, {
                    get: () => p.multiselect ? (F.get(c.id) || []).map(v => textOf(c, v)).join(" || ") : textOf(c, F.get(c.id)),
                    set: v => put(c, p.multiselect ? String(v).split(" || ").map(s => s.trim()).filter(Boolean).map(s => choose(c, s)) : choose(c, v)),
                });
                break;
            }
            for (const ch of n.children) walk(ch, at);
        })(nodeOf(root || F.currentTab()) || {id: null, children: []}, {});
        // the order the classic page numbers repeated names in
        found.sort((a, b) => KINDS.indexOf(a.kind) - KINDS.indexOf(b.kind));
        const seen = new Map();
        found.forEach((c, i) => {
            const n = (seen.get(c.label) || 0) + 1;
            seen.set(c.label, n);
            if (n > 1) c.label += " #" + n;
            c.id = i;
        });
        return found;
    }

    /** Open a tab by the name on it, and one inside it. Returns what went wrong, if anything. */
    async function openTab(name, inner) {
        const pick = (list, want) => list.find(t => t.props.label.toLowerCase() === want.toLowerCase()) || list.find(t => t.props.label.toLowerCase().includes(want.toLowerCase()));
        if (name) {
            const t = pick(topTabs(), String(name));
            if (!t) return `no top-level tab named "${name}" (tabs: ${topTabs().map(x => x.props.label).join(", ")})`;
            await F.openTab(t.props.elem_id);
        }
        if (inner) {
            const groups = [...F.C.values()].filter(c => c.type === "tabs" && c.props.elem_id !== "tabs" && c.el?.offsetParent);
            const names = [];
            for (const g of groups) {
                const items = F.nodes.get(g.id).children.map(n => F.C.get(n.id)).filter(t => t?.type === "tabitem" && isShown(t));
                const t = pick(items, String(inner));
                if (t) return g.ui.select(t.props.id ?? t.props.label), null;
                names.push(...items.map(x => x.props.label));
            }
            return `no sub-tab named "${inner}" here (sub-tabs: ${names.join(", ")})`;
        }
        return null;
    }

    /** Put back a profile the classic page saved: {tab name: {label: value}}. */
    async function apply(snaps, activeTab) {
        const out = {applied: 0, failed: 0, repaired: 0, unmatched: []}, wrote = [];
        const bar = {...snaps.__quicksettings};
        const parts = [["__quicksettings", bar]];
        for (const [tab, values] of Object.entries(snaps)) {
            if (tab === "__quicksettings") continue;
            const mine = {...values};
            for (const k of Object.keys(mine)) {
                // the speed boost used to be on each tab and is in the top bar now
                if (k.startsWith("First Block Cache")) {
                    const last = k.replace(/\s#\d+$/, "").split(" > ").pop();
                    bar[last.startsWith("First Block Cache") ? "First Block Cache" : last] ??= mine[k];
                    delete mine[k];
                } else if (k === "__subtab" || /^(fore|back)ground(\s*#\d+)?$/i.test(k) || /^forge-file:/i.test(String(mine[k]))) delete mine[k];
            }
            parts.push([tab, mine]);
        }
        const order = {checkbox: 0, tab: 0, radio: 1, dropdown: 2};
        const find = (list, label) => list.find(c => c.label === label) || list.find(c => loose(c.label) === loose(label))
            || / > enable$/i.test(label) && list.find(c => c.label === label.replace(/ > enable$/i, ""));      // a ControlNet unit's switch is its header now
        for (const [tab, values] of parts) {
            const top = tab === "__quicksettings" ? "quicksettings" : topTabs().find(t => t.props.label.toLowerCase() === tab.toLowerCase())?.props.elem_id;
            const pending = new Map(Object.entries(values));
            if (top && top !== "quicksettings") await F.build(top);
            // Setting one control can rename or add others (a ControlNet unit
            // does), so whatever was not found is looked for again.
            for (let pass = 0; top && pass < 4 && pending.size; pass++) {
                const list = controls(top, {all: true});
                const found = [...pending].map(([label, v]) => [label, v, find(list, label)]).filter(x => x[2]);
                if (!found.length) break;
                // the mode rewrites many other values, so it goes in first
                const rank = c => c.comp.props.elem_id === "forge_ui_preset" ? -1 : order[c.kind] ?? 3;
                found.sort((a, b) => rank(a[2]) - rank(b[2]));
                for (const [label, v, c] of found) {
                    pending.delete(label);
                    if (c.get() === String(v)) continue;
                    try {
                        await c.set(v);
                        out.applied++;
                        wrote.push([c, v]);
                    } catch (e) {
                        out.failed++;
                        out.unmatched.push(`${tab}: ${label} (${e.message})`);
                    }
                }
            }
            for (const label of pending.keys()) {
                out.failed++;
                out.unmatched.push(`${tab}: ${label} (not found)`);
            }
        }
        // a late answer to one change may have overwritten another
        for (const [c, v] of wrote) {
            if (c.get() === String(v) || +c.get() === +v) continue;
            await F.guard("put back", () => c.set(v));
            out.repaired++;
        }
        if (activeTab) await openTab(activeTab);
        return out;
    }

    window.fastui = {controls, openTab, apply};
})();
