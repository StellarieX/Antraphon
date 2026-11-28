"""Regression checks for local companion authentication."""

from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from phone_bridge import PhoneBridgeHandler


class PhonePairingTests(unittest.TestCase):
    def test_pairing_controls_status_access(self) -> None:
        with TemporaryDirectory() as directory:
            class LocalHandler(PhoneBridgeHandler):
                runs_dir = Path(directory)
                pairing_token = "local-test-pairing"

            with ThreadingHTTPServer(("127.0.0.1", 0), LocalHandler) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                client = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                try:
                    for headers, expected in (
                        ({}, 401),
                        ({"Authorization": "Bearer local-test-pairing"}, 200),
                    ):
                        client.request("GET", "/api/status", headers=headers)
                        response = client.getresponse()
                        self.assertEqual(response.status, expected)
                        self.assertEqual(response.getheader("Cache-Control"), "no-store")
                        response.read()
                finally:
                    client.close()
                    server.shutdown()
                    thread.join()
