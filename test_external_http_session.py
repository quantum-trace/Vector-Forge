import threading

from concurrent.futures import ThreadPoolExecutor

from external_http_session import get_http_session

barrier = threading.Barrier(4)


def worker(index):

    first = get_http_session()
    second = get_http_session()

    assert first is second

    barrier.wait()

    return first


with ThreadPoolExecutor(max_workers=4) as executor:

    sessions = list(
        executor.map(worker, range(4))
    )

assert len({id(s) for s in sessions}) == 4

for session in sessions:

    adapter = session.get_adapter("https://")

    assert adapter.max_retries.total == 0

    session.close()

print("PASS: Same-thread session reuse")
print("PASS: Separate sessions for all four workers")
print("PASS: No additional automatic retries")
print("ALL HTTP SESSION TESTS PASSED")
