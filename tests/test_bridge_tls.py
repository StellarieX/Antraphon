"""Check certificate reuse and renewal without an external OpenSSL command."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from antraphon.bridge_tls import ensure_self_signed_cert


class BridgeTlsTests(unittest.TestCase):
    def test_certificate_rotates_for_renewal_and_host_change(self) -> None:
        with TemporaryDirectory() as directory:
            cert_dir = Path(directory)
            cert, _ = ensure_self_signed_cert(cert_dir, "127.0.0.1")
            initial = cert.read_bytes()
            ensure_self_signed_cert(cert_dir, "127.0.0.1")
            self.assertEqual(cert.read_bytes(), initial)
            with patch("antraphon.bridge_tls.datetime", wraps=datetime) as clock:
                clock.now.return_value = datetime.now(timezone.utc) + timedelta(days=30)
                ensure_self_signed_cert(cert_dir, "127.0.0.1")
            self.assertNotEqual(cert.read_bytes(), initial)
            before_host_change = cert.read_bytes()
            ensure_self_signed_cert(cert_dir, "127.0.0.2")
            self.assertNotEqual(cert.read_bytes(), before_host_change)
