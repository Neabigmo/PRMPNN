"""Validate source assignment when combining evaluation shards."""


def merge_source_ids(parts: list[dict]) -> list[str]:
    if not parts:
        raise ValueError("no evaluation shards to merge")
    first = parts[0]["shard"]
    source_ids = first["source_ids"]
    count = first["count"]
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("duplicate complex IDs in evaluation source")
    seen = set()
    for part in parts:
        shard = part["shard"]
        index = shard["index"]
        if shard["source_ids"] != source_ids or shard["count"] != count:
            raise ValueError("inconsistent evaluation source or shard count")
        if index in seen or not 0 <= index < count:
            raise ValueError(f"duplicate or invalid shard index: {index}")
        seen.add(index)
    if seen != set(range(count)):
        raise ValueError(f"missing evaluation shards: {sorted(set(range(count)) - seen)}")
    return source_ids
