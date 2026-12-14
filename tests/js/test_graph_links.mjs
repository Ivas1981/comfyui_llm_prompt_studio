import assert from "node:assert/strict";
import { linkOriginId } from "../../web/js/llm_prompt_studio_graph.js";

// Classic LiteGraph array links store [link_id, origin_id, origin_slot, ...].
assert.equal(linkOriginId([42, 7, 0, 99, 1, "STRING"]), 7);

// Newer/object links expose origin_id; origin id 0 is valid.
assert.equal(linkOriginId({ id: 42, origin_id: 0, origin_slot: 2 }), 0);
assert.equal(linkOriginId({ id: 42, originId: 9 }), 9);

// Missing links and malformed values must not fall back to the link id.
assert.equal(linkOriginId(null), null);
assert.equal(linkOriginId(undefined), null);
assert.equal(linkOriginId([]), null);
assert.equal(linkOriginId({ id: 42 }), null);

console.log("graph link tests passed");
