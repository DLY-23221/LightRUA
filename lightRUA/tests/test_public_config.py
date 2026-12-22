import os
import unittest
from unittest.mock import patch

import provider


class PublicConfig(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_cloud_is_optional_and_never_reads_user_files(self):
        self.assertEqual(provider._host(), "dashscope.aliyuncs.com")
        with self.assertRaises(provider.ProviderError):
            provider._key()

    @patch.dict(os.environ, {"DASHSCOPE_WORKSPACE": "example.org"})
    def test_workspace_cannot_redirect_authentication(self):
        with self.assertRaises(provider.ProviderError):
            provider._host()
