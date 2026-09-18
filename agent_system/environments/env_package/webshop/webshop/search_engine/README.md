# WebShop search engine

Training and evaluation search the product catalog with Lucene **in-process**, one
searcher per Ray env worker — there is no separate search service to start.

This directory intentionally ships no index. Place (or symlink) the prebuilt
Lucene index here as `indexes_1k/`:

```
$WEBSHOP_SEARCH_ENGINE/indexes_1k/
```

`WEBSHOP_SEARCH_ENGINE` is exported by `scripts/gtl_env.sh` and defaults to
`$GTL_ROOT/data/webshop/search_engine`; point it at another directory to switch
index builds. See the WebShop section of the top-level README for how to obtain
the catalog and index.

**The Lucene/pyserini version must match the version the index was built with**,
otherwise the searcher opens it and silently returns nothing. `run_indexing.sh`
and `convert_product_file_format.py` here rebuild an index from the raw catalog.
