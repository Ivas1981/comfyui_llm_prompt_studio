import assert from "node:assert/strict";
import { migrateWidgetsByName, isSeedWidget } from "../../web/js/llm_prompt_studio_schema.js";

function node(widgets) {
    return { widgets };
}

// Same order: no migration.
{
    const n = node([{ name: "a" }, { name: "b" }]);
    const data = {
        widgets_values: [1, 2],
        inputs: [{ widget: { name: "a" } }, { widget: { name: "b" } }],
    };
    assert.equal(migrateWidgetsByName(n, data), null);
}

// Removed widget before a seed: values must stay aligned, and the seed control value must
// travel with the seed rather than being assigned to the next widget.
{
    const n = node([{ name: "a" }, { name: "seed" }, { name: "b" }]);
    const data = {
        widgets_values: ["removed", "aval", 42, "randomize", "bval"],
        inputs: [
            { widget: { name: "old_bool" } },
            { widget: { name: "a" } },
            { widget: { name: "seed" } },
            { widget: { name: "b" } },
        ],
    };
    assert.deepEqual(migrateWidgetsByName(n, data),
                     ["aval", 42, "randomize", "bval"]);
}

// New widget absent from the saved workflow gets its current default (and a seed control
// value if it is seed-like).
{
    const n = node([{ name: "a" }, { name: "new_seed", value: 7 }, { name: "b" }]);
    const data = {
        widgets_values: ["aval", "bval"],
        inputs: [{ widget: { name: "a" } }, { widget: { name: "b" } }],
    };
    assert.deepEqual(migrateWidgetsByName(n, data), ["aval", 7, "fixed", "bval"]);
}

// Seed detection must not mistake unrelated widgets for seeds.
assert.equal(isSeedWidget({ name: "seed" }), true);
assert.equal(isSeedWidget({ name: "hires_seed" }), true);
assert.equal(isSeedWidget({ name: "seeds" }), false);
assert.equal(isSeedWidget({ name: "seed", control_after_generate: false }), false);

console.log("widget schema tests passed");
