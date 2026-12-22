import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from ExperimentDy.train_memoryarena_vgae import EnvironmentClient, parse_args


class ReconnectTests(unittest.TestCase):
    def test_lost_response_reuses_request_id(self):
        client = EnvironmentClient('http://localhost', reconnect_attempts=1)
        client.instance = 'server1'
        client.idempotent = True
        response = Mock(status_code=200)
        response.json.return_value = {'done': True}
        client.session.post = Mock(side_effect=[requests.Timeout(), response])
        with patch('time.sleep'):
            self.assertEqual(client.call('/step', action='buy'), {'done': True})
        first, second = client.session.post.call_args_list
        self.assertEqual(first.kwargs['headers'], second.kwargs['headers'])

    def test_legacy_server_does_not_retry_actions(self):
        client = EnvironmentClient('http://localhost')
        client.session.post = Mock(side_effect=requests.Timeout())
        with self.assertRaises(requests.Timeout):
            client.call('/step')
        self.assertEqual(client.session.post.call_count, 1)

    def test_resume_preserves_existing_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'model.pth'
            trace = Path(directory) / 'train.jsonl'
            checkpoint.touch()
            trace.write_text('previous data')
            args = parse_args(['--resume', '--save-model', str(checkpoint), '--output', str(trace)])
            self.assertEqual(args.load_model, checkpoint)
            self.assertNotEqual(args.output, trace)
            self.assertEqual(trace.read_text(), 'previous data')
