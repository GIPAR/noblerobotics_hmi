"""Exercise picker readiness and exact owned-ID deletion without a live account."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import advisor_cleanup as cleanup


class CleanupTests(unittest.TestCase):
    def test_waits_for_ready_picker_before_pasting_exact_owned_id(self):
        cid = '9cde731f-295b-4aa2-8028-ddc745da70db'
        ready = False
        chunks = iter([
            b'? for shortcuts', b'Conversations\r\nLoading conversations...',
            b'Type to search conversations...', ('\u2514 ' + cid).encode(),
            b'Delete? (y/n)', b'No matching conversations.',
        ])
        def read(*_):
            nonlocal ready
            data = next(chunks)
            if b'Type to search' in data:
                ready = True
            return data
        writes = []
        def write(_, data):
            if cid.encode() in data:
                self.assertTrue(ready, 'UUID must not be sent while the picker is loading')
            writes.append(data)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'owned-sessions.jsonl').write_text(json.dumps({'id': cid}) + '\n')
            with patch.object(cleanup.pty, 'openpty', return_value=(10, 11)), \
                 patch.object(cleanup.fcntl, 'ioctl'), \
                 patch.object(cleanup.subprocess, 'Popen', return_value=Mock(pid=123)), \
                 patch.object(cleanup.select, 'select', return_value=([10], [], [])), \
                 patch.object(cleanup.os, 'read', side_effect=read), \
                 patch.object(cleanup.os, 'write', side_effect=write), \
                 patch.object(cleanup.os, 'close'), patch.object(cleanup.os, 'killpg'):
                self.assertTrue(cleanup.delete_owned(root, 'agy', cid))
        self.assertEqual(writes, [b'/resume\r', b'\x1b[200~' + cid.encode() + b'\x1b[201~', b'\x1bOS', b'y'])

    def test_unowned_id_never_opens_picker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'owned-sessions.jsonl').write_text('')
            with patch.object(cleanup.subprocess, 'Popen') as popen:
                self.assertFalse(cleanup.delete_owned(root, 'agy', '11111111-1111-4111-8111-111111111111'))
                popen.assert_not_called()
