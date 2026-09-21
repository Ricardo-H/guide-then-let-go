# WebShop search engine

Training and evaluation search the product catalog with Lucene **in-process**, one
searcher per Ray env worker — there is no separate search service to start.

This directory intentionally ships no index. Build one from the downloaded
catalog with the WebShop interpreter:

```
source scripts/gtl_env.sh
./conda-envs/webshop/bin/python scripts/gtl/build_webshop_index.py
```

That writes `indexes_1k/` here and verifies the finished index actually returns
hits:

```
$WEBSHOP_SEARCH_ENGINE/indexes_1k/
```

`WEBSHOP_SEARCH_ENGINE` is exported by `scripts/gtl_env.sh` and defaults to
`$GTL_ROOT/data/webshop/search_engine`; point it at another directory to switch
index builds. See the WebShop section of the top-level README for how to obtain
the catalog.

**Build the index with the same pyserini you run with.** A Lucene index written
by a different version opens without error and then returns nothing, so every
search comes back empty and the reward is a clean zero — which looks exactly
like a method that does not work. Building locally is what rules that out.

`convert_product_file_format.py` and `run_indexing.sh` are upstream WebShop's
own index-build scripts, vendored unmodified. They expect a checkout-local
`data/` directory and an older `load_products` signature, so they do not run
against this repository's layout — use the script above instead.
