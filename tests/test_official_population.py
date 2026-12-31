import pytest

from lore.vllm.official_lmcache import cache_generation, check_cold_population


def test_cold_store_refuses_partial_population_and_external_hits(monkeypatch):
    prefix = "lmcache_mp_l2_"
    written = prefix + 'store_completed_objects_chunks_total{l2_name="s3"}'
    met = {prefix + "prefetch_lookup_objects_chunks_total": 1295,
           prefix + "store_submitted_objects_chunks_total": 1295,
           written: 1295}
    monkeypatch.setenv("LORE_LMCACHE_EXPECTED_COLD_CHUNKS", "1295")
    monkeypatch.delenv("LORE_LMCACHE_GENERATION", raising=False)
    with pytest.raises(ValueError, match="requires"):
        cache_generation()
    monkeypatch.setenv("LORE_LMCACHE_GENERATION", "run-1")
    assert cache_generation() == "run-1"
    assert check_cold_population(met, 1295)
    met[written] = 421
    assert not check_cold_population(met, 1295)
    met[prefix + "store_submitted_objects_chunks_total"] = 421
    met[prefix + "prefetch_load_submitted_objects_chunks_total"] = 874
    with pytest.raises(RuntimeError, match="874"):
        check_cold_population(met, 1295)


def test_salt_cannot_add_a_path_or_an_extra_tag(monkeypatch):
    for value in ("../old", "A@B", "a b"):
        monkeypatch.setenv("LORE_LMCACHE_GENERATION", value)
        with pytest.raises(ValueError):
            cache_generation()
