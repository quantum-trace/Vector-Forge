"""Bounded adaptive replenishment of external image candidates."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from external_sources.search import _canonical_image_url
from external_sources.normalization import normalize_image_result


def prefetch_provider_page(provider, query, page_size=6):
    """Fetch the first provider page without running AI inference."""

    if hasattr(provider, "search_page"):
        return provider.search_page(
            query,
            limit=page_size,
            continuation=None,
        )

    return {
        "results": provider.search(
            query,
            limit=page_size,
            page=1,
        ),
        "continuation": None,
    }


def replenish_external_results(
    query,
    providers,
    rank_batch,
    target=8,
    page_size=20,
    max_rounds=3,
    max_candidates=90,
    prefetched_pages=None,
    query_variants=None,
):
    query = str(query or "").strip()
    target = max(0, int(target))
    page_size = min(20, max(1, int(page_size)))
    max_rounds = max(0, int(max_rounds))
    max_candidates = max(0, int(max_candidates))

    queries = list(dict.fromkeys(
        q.strip()
        for q in [query, *(query_variants or [])]
        if isinstance(q, str) and q.strip()
    ))[:4]

    query_index = 0
    query_rounds = 0
    accepted = []
    seen_urls = set()
    seen_assets = set()
    provider_errors = {}
    states = []

    for provider in providers:
        states.append({
            "provider": provider,
            "page": 1,
            "continuation": None,
            "active": True,
        })

    processed = 0
    rounds = 0
    provider_requests = 0
    successful_provider_requests = 0

    if query and target > 0:

        for round_number in range(
            max_rounds * max(1, len(queries))
        ):

            if len(accepted) >= target:
                break

            if processed >= max_candidates:
                break

            if (
                query_rounds >= max_rounds
                or not any(s["active"] for s in states)
            ):
                query_index += 1

                if query_index >= len(queries):
                    break

                query = queries[query_index]
                query_rounds = 0

                for state in states:
                    state["page"] = 1
                    state["continuation"] = None
                    state["active"] = True

                print(
                    "EXTERNAL QUERY RECOVERY:",
                    query,
                    flush=True,
                )

            rounds += 1
            query_rounds += 1
            page_results = []

            def fetch_provider_page(state):

                provider = state["provider"]

                if (
                    round_number == 0
                    and prefetched_pages
                    and provider.name in prefetched_pages
                ):
                    response = prefetched_pages[
                        provider.name
                    ].result()

                    items = response["results"]

                    if hasattr(provider, "search_page"):
                        token = response.get("continuation")
                        state["continuation"] = token
                        state["active"] = bool(token)
                    else:
                        state["page"] = 2
                        state["active"] = bool(items)

                    return items

                if hasattr(provider, "search_page"):

                    previous_token = state["continuation"]

                    response = provider.search_page(
                        query,
                        limit=page_size,
                        continuation=previous_token,
                    )

                    token = response.get("continuation")

                    state["continuation"] = token
                    state["active"] = bool(token) and (
                        token != previous_token
                    )

                    return response["results"]

                items = provider.search(
                    query,
                    limit=page_size,
                    page=state["page"],
                )

                state["page"] += 1

                if not items:
                    state["active"] = False

                return items

            active_states = [
                state for state in states
                if state["active"]
            ]

            network_started = perf_counter()

            with ThreadPoolExecutor(
                max_workers=min(3, len(active_states))
            ) as executor:

                futures = [
                    (
                        state,
                        executor.submit(fetch_provider_page, state),
                    )
                    for state in active_states
                ]

                provider_requests += len(futures)

                for state, future in futures:

                    name = state["provider"].name

                    try:
                        items = future.result()

                        normalized = []

                        for item in items:

                            item = normalize_image_result(name, item)

                            url = item.get("image_url", "")

                            if not url:
                                continue

                            canonical = _canonical_image_url(url)

                            asset = item.get("provider_asset_id")

                            asset_key = (
                                (name, str(asset)) if asset else None
                            )

                            if canonical in seen_urls:
                                continue

                            if asset_key and asset_key in seen_assets:
                                continue

                            seen_urls.add(canonical)

                            if asset_key:
                                seen_assets.add(asset_key)

                            normalized.append(item)

                        page_results.append(normalized)
                        successful_provider_requests += 1

                    except Exception as exc:

                        provider_errors[name] = str(exc)
                        state["active"] = False

            print(
                "PROVIDER NETWORK TIME:",
                round(perf_counter() - network_started, 3),
                "seconds",
                flush=True,
            )

            # Fair round-robin merge.
            batch = []
            position = 0
            remaining_budget = max_candidates - processed

            while len(batch) < remaining_budget:

                found = False

                for items in page_results:

                    if position >= len(items):
                        continue

                    found = True
                    batch.append(items[position])

                    if len(batch) >= remaining_budget:
                        break

                if not found:
                    break

                position += 1

            if not batch:
                continue

            processed += len(batch)

            remaining = target - len(accepted)

            verified = rank_batch(batch, remaining)

            if not isinstance(verified, list):
                raise ValueError(
                    "Ranking callback must return a list."
                )

            accepted.extend(verified[:remaining])

            print(
                "EXTERNAL REPLENISHMENT:",
                {
                    "round": rounds,
                    "new_candidates": len(batch),
                    "processed": processed,
                    "accepted": len(accepted),
                    "target": target,
                },
                flush=True,
            )

    return {
        "results": accepted[:target],
        "provider_errors": provider_errors,
        "search_status": (
            "failed"
            if successful_provider_requests == 0
            else "partial"
            if provider_errors
            else "completed"
        ),
        "replenishment": {
            "rounds": rounds,
            "provider_requests": provider_requests,
            "successful_provider_requests": successful_provider_requests,
            "processed_candidates": processed,
            "requested_results": target,
            "returned_results": len(accepted),
            "target_reached": len(accepted) >= target,
            "candidate_budget": max_candidates,
        },
    }
