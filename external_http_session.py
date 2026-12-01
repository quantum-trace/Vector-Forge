import threading
import requests

from requests.adapters import HTTPAdapter

_thread_local = threading.local()


def get_http_session():

    session = getattr(
        _thread_local,
        "session",
        None,
    )

    if session is None:

        session = requests.Session()

        adapter = HTTPAdapter(
            pool_connections=8,
            pool_maxsize=4,
            max_retries=0,
            pool_block=True,
        )

        session.mount("https://", adapter)
        session.mount("http://", adapter)

        _thread_local.session = session

    return session


def reusable_get(url, **kwargs):

    session = get_http_session()

    # Preserve the original stateless cookie behaviour.
    session.cookies.clear()

    try:
        return session.get(url, **kwargs)
    finally:
        session.cookies.clear()
