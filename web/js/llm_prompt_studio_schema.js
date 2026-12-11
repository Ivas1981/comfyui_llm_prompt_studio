// Pure widget-schema migration helpers for LLM Prompt Studio nodes.
// Kept dependency-free so the logic can be tested with plain Node.

export const LLM_SCHEMA_VERSION = 2;

// Seed-like widgets have an extra "control_after_generate" value immediately after the
// widget value in widgets_values (e.g. seed, "randomize").
export function isSeedWidget(widget) {
    if (!widget || !widget.name) return false;
    if (widget.control_after_generate === false) return false;
    return widget.name === "seed"
        || widget.name === "noise_seed"
        || /_seed$/.test(widget.name);
}

function widgetName(input) {
    if (!input) return "";
    if (input.widget && input.widget.name) return input.widget.name;
    return input.name || "";
}

// Return a widgets_values array in the *current* widget order, or null when the saved
// order already matches. Old workflows store values positionally; adding/removing a widget
// shifts every later value, so this maps by input name and consumes the seed control value.
export function migrateWidgetsByName(node, data) {
    const vals = data && data.widgets_values;
    const savedInputs = data && Array.isArray(data.inputs) ? data.inputs : [];
    if (!Array.isArray(vals) || !savedInputs.length || !node || !node.widgets) {
        return null;
    }

    const current = node.widgets.filter((w) => w && w.type !== "button");
    const savedNames = savedInputs
        .filter((inp) => inp && inp.widget)
        .map(widgetName)
        .filter(Boolean);
    if (!savedNames.length) return null;

    const currentNames = current.map((w) => w.name);
    if (savedNames.length === currentNames.length
            && savedNames.every((name, i) => name === currentNames[i])) {
        return null;
    }

    const byName = new Map();
    let vi = 0;
    for (const inp of savedInputs) {
        if (!inp || !inp.widget) continue;
        if (vi >= vals.length) break;
        const name = widgetName(inp);
        if (!name) continue;
        const value = vals[vi++];
        const widget = current.find((w) => w.name === name);
        // A seed-like widget consumes one extra control value. Use the name even for a
        // widget removed from the current schema so the following values stay aligned.
        const seedLike = widget ? isSeedWidget(widget) : /(^|_)seed$/.test(name);
        let control;
        if (seedLike && vi < vals.length) {
            control = vals[vi++];
        }
        if (widget) byName.set(name, { value, control });
    }

    const out = [];
    for (const w of current) {
        const saved = byName.get(w.name);
        if (saved) {
            out.push(saved.value);
            if (isSeedWidget(w)) {
                out.push(saved.control !== undefined ? saved.control : "fixed");
            }
        } else {
            out.push(w.value);
            if (isSeedWidget(w)) out.push("fixed");
        }
    }
    return out;
}
