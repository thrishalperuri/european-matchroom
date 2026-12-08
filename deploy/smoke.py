"""Build-time check using the production Gunicorn command and an actual HTTP request."""
import json
import os
from subprocess import Popen
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen


def main():
    port=os.environ.get("PORT","8000")
    server=Popen(["gunicorn","--config","gunicorn.conf.py","app:app"])
    try:
        deadline=monotonic()+60
        while monotonic()<deadline and server.poll() is None:
            try:
                with urlopen(f"http://127.0.0.1:{port}/api/table",timeout=3) as response:
                    table=json.load(response)
            except URLError:
                sleep(0.25)
                continue
            if len(table["clubs"])!=36 or table["metadata"]["source"]!="Offline Snapshot":
                raise RuntimeError("Unexpected bootstrap standings")
            return
        raise RuntimeError("Gunicorn did not serve the bootstrap snapshot")
    finally:
        if server.poll() is None:
            server.terminate()
        server.wait(timeout=30)


if __name__=="__main__":
    main()
