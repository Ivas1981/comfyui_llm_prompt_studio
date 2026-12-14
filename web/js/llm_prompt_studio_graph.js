// Graph helpers kept free of ComfyUI imports so they can be unit-tested with Node.
//
// LiteGraph stores a link either as an array ([id, origin_id, origin_slot, ...]) or,
// in newer builds, as an object ({id, origin_id, ...}). The array's element 0 is the
// link id, not the source node id; using it makes auto-loop select the wrong node.

export function linkOriginId(link) {
    if (link == null) return null;
    if (Array.isArray(link)) {
        const id = link[1];
        return id == null ? null : id;
    }
    if (typeof link === "object") {
        const id = link.origin_id ?? link.originId;
        return id == null ? null : id;
    }
    return null;
}
