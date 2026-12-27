# Upstream Quail Thin `ExternalKVPlugin` Patch (~100 LoC)

Just as LMCache contributed a thin `KVConnectorBase_V1` hook upstream to vLLM while keeping all storage, compression, and blending logic out-of-tree, `0001-feat-executor-add-ExternalKVPlugin-hook.patch` adds a minimal **100-line `ExternalKVPlugin` protocol** to `fsdatalab/quail` (`origin/main`):

- `quail/backends/quail/executor/external_kv_plugin.py` (protocol + `QUAIL_EXTERNAL_KV_PLUGIN` / `entry_points(group="quail.kv_plugins")` loader)
- `quail/backends/quail/executor/stage_executor.py` (+22 lines calling `plan_anchors`, `try_execute`, `restore_anchor`, `on_anchor_prefilled`, `close`)

## Verification against upstream `fsdatalab/quail`

```bash
git -C /mydata/quail-upstream apply --check \
  /mydata/lore/integrations/quail_upstream_pr/0001-feat-executor-add-ExternalKVPlugin-hook.patch
```

Once applied to Quail, installing `lore-kv` automatically registers `lore = "lore.quail.plugin:LOREQuailPlugin"` under `[project.entry-points."quail.kv_plugins"]` (or set `QUAIL_EXTERNAL_KV_PLUGIN="lore.quail:LOREQuailPlugin"` explicitly). Note that `lore-kv` itself has **zero runtime dependency on Quail** regardless of whether upstream merges this PR.
