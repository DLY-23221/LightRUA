import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class ResumeTest(unittest.TestCase):
    def test_only_append_verified_range_and_keep_partial(self):
        import fetch_lotis as fetch

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "part"
            path.write_bytes(b"ab")
            response = io.BytesIO(b"cd")
            response.status = 206
            response.headers = {"Content-Range": "bytes 2-5/6"}
            with patch.object(fetch, "urlopen", return_value=response) as request:
                with self.assertRaises(OSError):
                    fetch.transfer(path, 0, 6, 6)
                self.assertEqual(
                    request.call_args.args[0].get_header("Range"), "bytes=2-5"
                )
            self.assertEqual(path.read_bytes(), b"abcd")
            response = io.BytesIO(b"abcde")
            response.status = 200
            with patch.object(fetch, "urlopen", return_value=response):
                with self.assertRaises(OSError):
                    fetch.transfer(path, 0, 6, 6)
            self.assertEqual(path.read_bytes(), b"abcd")
            response = io.BytesIO(b"ef")
            response.status = 206
            response.headers = {"Content-Range": "bytes 4-5/6"}
            with patch.object(fetch, "urlopen", return_value=response):
                fetch.transfer(path, 0, 6, 6)
            self.assertEqual(path.read_bytes(), b"abcdef")
